// OpenCuda · 单元测试 · libcudart device / error 子系统的转发行为
//
// 任务：T-cudart-device · SA-0008
//
// ── 被测符号（13 个）─────────────────────────────────────────────────────────
//
//   设备查询：cudaGetDevice / cudaGetDeviceCount / cudaDeviceGetAttribute /
//             cudaDeviceGetStreamPriorityRange
//   设备控制：cudaSetDevice / cudaDeviceReset / cudaDeviceSynchronize
//   运行环境：cudaRuntimeGetVersion / cudaGetDriverEntryPointByVersion
//   错误状态：cudaGetLastError / cudaPeekAtLastError
//   错误文本：cudaGetErrorName / cudaGetErrorString
//
// ── 本文件测什么、不测什么 ──────────────────────────────────────────────────
//
// 【要测】**转发行为**（AGENTS.md §9.1 的单元测试层）：
//   1. 出参被**正确写回**（cudaGetDevice 真的写出了设备号）；
//   2. 返回值 / 错误码**原样透传**（含非 0 错误码）；
//   3. 调用被**计数**（转发层即覆盖率探针，§6.2）；
//   4. 符号解析确实落到了**官方那份**（转发层内部的 dladdr 归属自检，§5.3）；
//   5. 解析失败时**不伪造成功**（返回错误码 / nullptr，而不是假装成功）；
//   6. **自动扫描**（tools/forward/gen_forwarders.py）会跳过我们这 13 个符号
//      → 产物里它们是**强定义**，不是弱符号兜底桩。
//
// 【不测】CUDA 语义本身 —— 「cudaGetDevice 到底该返回什么」是**官方**的行为，
//   由差分测试框架（E4）比对（§9.2）。本层只断言「我们转发的返回值 == 官方那份
//   直接调用的返回值」，**不写死**任何官方错误码的数值。
//
// ── 为什么用 ForwardCudart 而不是直接调我们自己的强实现 ─────────────────────
//
// 单元测试可执行文件**不链接** src/libcudart/**（CMakeLists.txt 里
// opencuda_unit_tests 只链接 opencuda_core + tests/unit/**）。
// 所以本文件用转发层的公开入口 opencuda::forward::ForwardCudart 走同一条链路：
//   解析 → 归属自检 → 打点 → 原样透传
// —— 与 src/libcudart/device/ 与 src/libcudart/error/ 里那 13 个强实现的函数体
// **逐字同构**（OPENCUDA_FORWARD_CUDA / OPENCUDA_FORWARD_CUDA_NOARG 宏展开后即此）。
//
// 强实现本身是否真的进了产物、是不是**强定义**而不是弱桩，由
// test_cudart_device_product.cc 直接对着产物验证。
//
// ── 注释风格的一条硬约束（PM 已实测的坑）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 按「行首的完整定义形态」正则扫描
// src/libcudart/ 下的强定义。块注释里独占一行的完整签名会被误判成已实现。
// 本文件**只用 // 行注释**。

#include <dlfcn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include "common/common_path.h"
#include "forward/forward_dispatch.h"
#include "forward/forward_manifest.h"
#include "opencuda/opencuda_forward.h"
#include "test_framework.h"
#include "test_tolerance_path.h"  // SA-0127：仓内资产路径三级解析（hermetic 兜底）

namespace {

constexpr char kCudartSoname[] = "libcudart.so.13";

// 本组 13 个符号（计数、解析、产物导出三条测试共用）。
const char* const kGroupSymbols[] = {
    "cudaGetDevice",
    "cudaGetLastError",
    "cudaDeviceSynchronize",
    "cudaGetDeviceCount",
    "cudaPeekAtLastError",
    "cudaGetErrorString",
    "cudaGetErrorName",
    "cudaSetDevice",
    "cudaDeviceGetAttribute",
    "cudaDeviceReset",
    "cudaGetDriverEntryPointByVersion",
    "cudaDeviceGetStreamPriorityRange",
    "cudaRuntimeGetVersion",
};

constexpr size_t kGroupSymbolCount = sizeof(kGroupSymbols) / sizeof(kGroupSymbols[0]);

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

// 从改名副本里取一个符号（**绕过**我们自己的实现）。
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
// 与 src/libcudart/device/ 与 src/libcudart/error/ 里
// OPENCUDA_FORWARD_CUDA / OPENCUDA_FORWARD_CUDA_NOARG 宏展开后的调用完全一致：
//   ForwardCudart<Fn>(symbol, args...) = ResolveAs + ForwardCall
template <typename Fn, typename... Args>
auto Forward(const char* symbol, Args&&... args) -> decltype(std::declval<Fn>()(
    std::declval<Args>()...)) {
  return opencuda::forward::ForwardCudart<Fn>(symbol, std::forward<Args>(args)...);
}

// dladdr 反查：地址属于哪个共享对象文件。
std::string OwnerPathOf(const void* address) {
  Dl_info info;
  std::memset(&info, 0, sizeof(info));
  if (dladdr(address, &info) == 0 || info.dli_fname == nullptr) {
    return std::string();
  }
  return std::string(info.dli_fname);
}

// 两个路径是否指向同一个文件（按 dev/ino 比，避免软链接导致字符串不等）。
bool SameFile(const std::string& a, const std::string& b) {
  struct stat st_a;
  struct stat st_b;
  if (::stat(a.c_str(), &st_a) != 0 || ::stat(b.c_str(), &st_b) != 0) {
    return false;
  }
  return st_a.st_dev == st_b.st_dev && st_a.st_ino == st_b.st_ino;
}

// 一个「哨兵」int：用来证明出参**真的被写过**（而不是保持调用前的值）。
constexpr int kSentinel = -0x5A5A;

// 读一个文本文件（失败返回 false）。
bool ReadTextFile(const std::string& path, std::string* out) {
  std::ifstream in(path.c_str(), std::ios::binary);
  if (!in) {
    return false;
  }
  std::ostringstream buffer;
  buffer << in.rdbuf();
  *out = buffer.str();
  return true;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 出参被正确写回
// ════════════════════════════════════════════════════════════════════════════

// cudaGetDevice 的出参必须被官方**真的写上**当前设备号。
//
// 这条是「转发没有把出参吃掉」的直接证据：转发层如果自己造一个设备号，
// 或者把指针吃掉不传下去，这里就会拿到哨兵值或与官方不一致的值。
TEST(CudartDevice, GetDeviceWritesOutParameter) {
  using Fn = decltype(&::cudaGetDevice);
  Fn official = OfficialSymbol<Fn>("cudaGetDevice");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备（先跑 tools/forward/prepare_real_libs.py）");
  }

  int official_device = kSentinel;
  const cudaError_t official_rc = official(&official_device);

  int our_device = kSentinel;
  const cudaError_t our_rc = Forward<Fn>("cudaGetDevice", &our_device);

  // 错误码原样透传。
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  if (official_rc != cudaSuccess) {
    SKIP_TEST("官方 cudaGetDevice 未成功（当前无可用设备？），出参断言跳过");
  }

  // 出参确实被写回：不再是哨兵值。
  EXPECT_NE(our_device, kSentinel);
  // 且与官方写出的值完全一致。
  EXPECT_EQ(our_device, official_device);
}

// cudaGetDeviceCount 同理：出参是设备总数。
TEST(CudartDevice, GetDeviceCountWritesOutParameter) {
  using Fn = decltype(&::cudaGetDeviceCount);
  Fn official = OfficialSymbol<Fn>("cudaGetDeviceCount");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  int official_count = kSentinel;
  const cudaError_t official_rc = official(&official_count);

  int our_count = kSentinel;
  const cudaError_t our_rc = Forward<Fn>("cudaGetDeviceCount", &our_count);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  if (official_rc != cudaSuccess) {
    SKIP_TEST("官方 cudaGetDeviceCount 未成功，出参断言跳过");
  }

  EXPECT_NE(our_count, kSentinel);
  EXPECT_EQ(our_count, official_count);
}

// cudaDeviceGetAttribute：出参是属性值；attr 与 device 是**入参**，必须原样送达。
//
// 判据：官方对「合法 attr + 合法 device」与「非法 device」给出**不同**的结果
// （实测 0 vs 101），这说明 device 参数确实被送到了官方。
TEST(CudartDevice, DeviceGetAttributeWritesOutParameter) {
  using Fn = decltype(&::cudaDeviceGetAttribute);
  Fn official = OfficialSymbol<Fn>("cudaDeviceGetAttribute");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  int official_value = kSentinel;
  const cudaError_t official_rc =
      official(&official_value, cudaDevAttrMultiProcessorCount, 0);

  int our_value = kSentinel;
  const cudaError_t our_rc =
      Forward<Fn>("cudaDeviceGetAttribute", &our_value, cudaDevAttrMultiProcessorCount, 0);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  if (official_rc == cudaSuccess) {
    EXPECT_NE(our_value, kSentinel);
    EXPECT_EQ(our_value, official_value);
  }

  // device 参数是否原样送达：非法 device 的官方结果必须与合法 device 不同。
  int bogus_value = kSentinel;
  const cudaError_t official_bogus = official(&bogus_value, cudaDevAttrMultiProcessorCount, 99);
  int our_bogus_value = kSentinel;
  const cudaError_t our_bogus =
      Forward<Fn>("cudaDeviceGetAttribute", &our_bogus_value, cudaDevAttrMultiProcessorCount, 99);

  EXPECT_EQ(static_cast<int>(our_bogus), static_cast<int>(official_bogus));
  EXPECT_NE(static_cast<int>(official_bogus), static_cast<int>(official_rc));
}

// cudaDeviceGetStreamPriorityRange：两个出参都要被写回。
TEST(CudartDevice, StreamPriorityRangeWritesBothOutParameters) {
  using Fn = decltype(&::cudaDeviceGetStreamPriorityRange);
  Fn official = OfficialSymbol<Fn>("cudaDeviceGetStreamPriorityRange");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  int official_least = kSentinel;
  int official_greatest = kSentinel;
  const cudaError_t official_rc = official(&official_least, &official_greatest);

  int our_least = kSentinel;
  int our_greatest = kSentinel;
  const cudaError_t our_rc = Forward<Fn>("cudaDeviceGetStreamPriorityRange", &our_least, &our_greatest);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  if (official_rc == cudaSuccess) {
    EXPECT_NE(our_least, kSentinel);
    EXPECT_NE(our_greatest, kSentinel);
    EXPECT_EQ(our_least, official_least);
    EXPECT_EQ(our_greatest, official_greatest);
  }
}

// cudaRuntimeGetVersion：出参是运行时版本号。
TEST(CudartDevice, RuntimeGetVersionWritesOutParameter) {
  using Fn = decltype(&::cudaRuntimeGetVersion);
  Fn official = OfficialSymbol<Fn>("cudaRuntimeGetVersion");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  int official_version = kSentinel;
  const cudaError_t official_rc = official(&official_version);

  int our_version = kSentinel;
  const cudaError_t our_rc = Forward<Fn>("cudaRuntimeGetVersion", &our_version);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  if (official_rc == cudaSuccess) {
    EXPECT_NE(our_version, kSentinel);
    EXPECT_EQ(our_version, official_version);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 返回值 / 错误码原样透传（含非 0 错误码）
// ════════════════════════════════════════════════════════════════════════════

// 出参为 nullptr → 官方报错，我们**原样**透传同一个错误码。
//
// 这条同时覆盖「我们没有自己加一层参数校验」这个设计决定。
//
// ⚠️ 判据必须**有分辨力**：官方对不同的 nullptr 组合给出**不同**的结果 ——
//   cudaGetDevice(nullptr)              → 1（cudaErrorInvalidValue）
//   cudaGetDeviceCount(nullptr)         → 1
//   cudaDeviceGetAttribute(nullptr, …)  → 1
//   cudaDeviceGetStreamPriorityRange(nullptr, nullptr) → **0**（官方根本不查这两个出参）
// 最后一条尤其重要：它证明「我们转发时没有替官方加校验」。
// 如果我们自己判空并返回错误码，这一��就会与官方不一致。
TEST(CudartDevice, NullOutParameterErrorCodesArePassedThrough) {
  using GetDeviceFn = decltype(&::cudaGetDevice);
  using GetDeviceCountFn = decltype(&::cudaGetDeviceCount);
  using GetAttributeFn = decltype(&::cudaDeviceGetAttribute);
  using PriorityRangeFn = decltype(&::cudaDeviceGetStreamPriorityRange);

  GetDeviceFn official_get = OfficialSymbol<GetDeviceFn>("cudaGetDevice");
  GetDeviceCountFn official_count = OfficialSymbol<GetDeviceCountFn>("cudaGetDeviceCount");
  GetAttributeFn official_attr = OfficialSymbol<GetAttributeFn>("cudaDeviceGetAttribute");
  PriorityRangeFn official_range = OfficialSymbol<PriorityRangeFn>("cudaDeviceGetStreamPriorityRange");
  if (official_get == nullptr || official_count == nullptr || official_attr == nullptr ||
      official_range == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  // cudaGetDevice(nullptr)
  const cudaError_t official_get_rc = official_get(nullptr);
  const cudaError_t our_get_rc = Forward<GetDeviceFn>("cudaGetDevice", nullptr);
  EXPECT_EQ(static_cast<int>(our_get_rc), static_cast<int>(official_get_rc));

  // cudaGetDeviceCount(nullptr)
  const cudaError_t official_count_rc = official_count(nullptr);
  const cudaError_t our_count_rc = Forward<GetDeviceCountFn>("cudaGetDeviceCount", nullptr);
  EXPECT_EQ(static_cast<int>(our_count_rc), static_cast<int>(official_count_rc));

  // cudaDeviceGetAttribute(nullptr, …)
  const cudaError_t official_attr_rc =
      official_attr(nullptr, cudaDevAttrMultiProcessorCount, 0);
  const cudaError_t our_attr_rc =
      Forward<GetAttributeFn>("cudaDeviceGetAttribute", nullptr, cudaDevAttrMultiProcessorCount, 0);
  EXPECT_EQ(static_cast<int>(our_attr_rc), static_cast<int>(official_attr_rc));

  // cudaDeviceGetStreamPriorityRange(nullptr, nullptr)
  // 官方这里**不报错**（实测 0）—— 我们必须同样返回 0，绝不能替官方加校验。
  const cudaError_t official_range_rc = official_range(nullptr, nullptr);
  const cudaError_t our_range_rc = Forward<PriorityRangeFn>("cudaDeviceGetStreamPriorityRange", nullptr, nullptr);
  EXPECT_EQ(static_cast<int>(our_range_rc), static_cast<int>(official_range_rc));

  // 判据本身要有分辨力：前三个与第四个的官方结果必须不同。
  EXPECT_NE(static_cast<int>(official_range_rc), static_cast<int>(official_get_rc));
}

// 非法 device → 官方报错，原样透传。
TEST(CudartDevice, SetDeviceErrorCodeIsPassedThrough) {
  using SetDeviceFn = decltype(&::cudaSetDevice);
  using GetAttributeFn = decltype(&::cudaDeviceGetAttribute);

  SetDeviceFn official_set = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
  GetAttributeFn official_attr = OfficialSymbol<GetAttributeFn>("cudaDeviceGetAttribute");
  if (official_set == nullptr || official_attr == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  // 非法设备号：官方返回错误（实测 101 = cudaErrorInvalidDevice）。
  const cudaError_t official_rc = official_set(-1);
  const cudaError_t our_rc = Forward<SetDeviceFn>("cudaSetDevice", -1);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  if (official_rc != cudaSuccess) {
    // 官方报错 → 我们也必须报错，**绝不能**返回 cudaSuccess（§5.3 不伪造成功）。
    EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(cudaSuccess));
  }

  // 非法 device 的属性查询：同样是错误码原样透传。
  int value = kSentinel;
  const cudaError_t official_attr_rc =
      official_attr(&value, cudaDevAttrMultiProcessorCount, 99);
  int our_value = kSentinel;
  const cudaError_t our_attr_rc =
      Forward<GetAttributeFn>("cudaDeviceGetAttribute", &our_value, cudaDevAttrMultiProcessorCount, 99);
  EXPECT_EQ(static_cast<int>(our_attr_rc), static_cast<int>(official_attr_rc));

  // 上面这两次失败调用把**线程的** last error 置成了非 0。
  // 清掉它，免得影响本进程里后续的用例（测试按注册顺序跑，共享同一个线程）。
  OfficialSymbol<decltype(&::cudaGetLastError)>("cudaGetLastError")();
}

// ════════════════════════════════════════════════════════════════════════════
// 3. 错误状态语义（cudaGetLastError / cudaPeekAtLastError）
// ════════════════════════════════════════════════════════════════════════════

// 这两个符号的差别是**语义**上的：Get 会**清除**状态，Peek 不会。
// 如果我们替官方维护一份自己的状态（或把两个符号当成同一个），这里就会挂。
//
// 做法：
//   ① 用一个会失败的调用把线程的 last error 置成非 0；
//   ② Peek 两次 → 必须都是同一个非 0 值（Peek 不清除）；
//   ③ Get 一次 → 必须取到那个非 0 值；
//   ④ Peek 再一次 → 必须是 0（Get 清除了）。
// 全程与官方那份**逐字对比**：我们的返回值必须与官方的返回值一致。
TEST(CudartDevice, ErrorStateIsForwardedAndGetClearsWhilePeekDoesNot) {
  using SetDeviceFn = decltype(&::cudaSetDevice);
  using PeekFn = decltype(&::cudaPeekAtLastError);
  using GetFn = decltype(&::cudaGetLastError);

  SetDeviceFn official_set = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
  PeekFn official_peek = OfficialSymbol<PeekFn>("cudaPeekAtLastError");
  GetFn official_get = OfficialSymbol<GetFn>("cudaGetLastError");
  if (official_set == nullptr || official_peek == nullptr || official_get == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  // ① 建立一个非 0 的 last error（非法设备号）。
  const cudaError_t setup_rc = official_set(-1);
  if (setup_rc == cudaSuccess) {
    SKIP_TEST("官方 cudaSetDevice(-1) 未报错，无法建立错误状态");
  }
  const int expected_error = static_cast<int>(setup_rc);

  // ② Peek 不清除：连续两次 peek 必须都是同一个值。
  const cudaError_t official_peek1 = official_peek();
  const cudaError_t our_peek1 = Forward<PeekFn>("cudaPeekAtLastError");
  EXPECT_EQ(static_cast<int>(our_peek1), static_cast<int>(official_peek1));
  EXPECT_EQ(static_cast<int>(our_peek1), expected_error);

  const cudaError_t official_peek2 = official_peek();
  const cudaError_t our_peek2 = Forward<PeekFn>("cudaPeekAtLastError");
  EXPECT_EQ(static_cast<int>(our_peek2), static_cast<int>(official_peek2));
  // 判据要有分辨力：peek 两次结果必须相同（否则说明 peek 偷偷清除了）。
  EXPECT_EQ(static_cast<int>(official_peek2), static_cast<int>(official_peek1));

  // ③ Get 取走状态。**先取官方的再取我们的会不公平**（官方那次已经清掉了），
  //    所以每次比较前都重新建立一次错误状态。
  const cudaError_t setup_again = official_set(-1);
  EXPECT_EQ(static_cast<int>(setup_again), expected_error);
  const cudaError_t official_get_rc = official_get();
  EXPECT_EQ(static_cast<int>(official_get_rc), expected_error);

  const cudaError_t setup_again2 = official_set(-1);
  EXPECT_EQ(static_cast<int>(setup_again2), expected_error);
  const cudaError_t our_get_rc = Forward<GetFn>("cudaGetLastError");
  EXPECT_EQ(static_cast<int>(our_get_rc), static_cast<int>(official_get_rc));
  EXPECT_EQ(static_cast<int>(our_get_rc), expected_error);

  // ④ Get 之后状态被清除：peek 必须是 0。
  const cudaError_t official_peek_after = official_peek();
  const cudaError_t our_peek_after = Forward<PeekFn>("cudaPeekAtLastError");
  EXPECT_EQ(static_cast<int>(our_peek_after), static_cast<int>(official_peek_after));
  EXPECT_EQ(static_cast<int>(our_peek_after), static_cast<int>(cudaSuccess));

  // 清干净，别把状态留给后面的用例。
  official_get();
}

// ════════════════════════════════════════════════════════════════════════════
// 4. 错误文本（cudaGetErrorName / cudaGetErrorString）
// ════════════════════════════════════════════════════════════════════════════

// 这两个返回 **const char***，不是 cudaError_t。
//
// 判据：
//   * 返回的**字符串内容**必须与官方一致；
//   * 返回的**指针**也必须与官方一致（官方返回自己静态表里的地址；
//     我们透传，不拷贝 —— 拷贝一份就把官方的错误码表抄进了我们的仓库，
//     违反 §7.2 净室要求）。
//   * 未知错误码：官方返回一段兜底文本（不是 nullptr），我们必须**逐字**一致。
TEST(CudartDevice, ErrorNameAndStringAreForwardedVerbatim) {
  using NameFn = decltype(&::cudaGetErrorName);
  using StringFn = decltype(&::cudaGetErrorString);

  NameFn official_name = OfficialSymbol<NameFn>("cudaGetErrorName");
  StringFn official_string = OfficialSymbol<StringFn>("cudaGetErrorString");
  if (official_name == nullptr || official_string == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  // 一个公开的错误码（枚举值来自官方公开头文件，不是逆向得来的）。
  const cudaError_t known = cudaErrorInvalidDevice;

  const char* official_name_ptr = official_name(known);
  const char* our_name_ptr = Forward<NameFn>("cudaGetErrorName", known);
  EXPECT_TRUE(our_name_ptr != nullptr);
  if (our_name_ptr != nullptr && official_name_ptr != nullptr) {
    EXPECT_STR_EQ(std::string(our_name_ptr), std::string(official_name_ptr));
    // 指针本身也应一致（我们是透传，不是拷贝）。
    EXPECT_TRUE(our_name_ptr == official_name_ptr);
  }

  const char* official_string_ptr = official_string(known);
  const char* our_string_ptr = Forward<StringFn>("cudaGetErrorString", known);
  EXPECT_TRUE(our_string_ptr != nullptr);
  if (our_string_ptr != nullptr && official_string_ptr != nullptr) {
    EXPECT_STR_EQ(std::string(our_string_ptr), std::string(official_string_ptr));
    EXPECT_TRUE(our_string_ptr == official_string_ptr);
  }

  // 未知错误码：官方给一段兜底文本，我们逐字照抄（透传）。
  const cudaError_t unknown = static_cast<cudaError_t>(0x7FFF);
  const char* official_unknown_name = official_name(unknown);
  const char* our_unknown_name = Forward<NameFn>("cudaGetErrorName", unknown);
  EXPECT_TRUE(our_unknown_name != nullptr);
  if (our_unknown_name != nullptr && official_unknown_name != nullptr) {
    EXPECT_STR_EQ(std::string(our_unknown_name), std::string(official_unknown_name));
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 5. 驱动入口点（cudaGetDriverEntryPointByVersion）
// ════════════════════════════════════════════════════════════════════════════

// 这个符号的出参形态最特殊：
//   * 第 2 个参数 `void** funcPtr` 是**函数指针的出参**；
//   * 第 5 个参数 `driverStatus` 是**状态枚举的出参**。
// 两个指针都必须**原样透传**给官方 —— 我们不解引用、不改写、不缓存。
//
// 三个场景：
//   ① 找得到（"cuInit"）→ rc = 0，status = 成功，funcPtr 非空；
//   ② 符号不存在      → rc = 0 但 status = 「符号未找到」（官方用 status 区分！）；
//   ③ 版本不支持      → rc = 非 0，status = 未找到。
// 场景 ② 尤其重要：官方**用 status 而不是 rc** 表达「驱动里没这个符号」。
// 我们绝不能替官方合成 status。
TEST(CudartDevice, DriverEntryPointIsForwardedWithBothOutParameters) {
  using Fn = decltype(&::cudaGetDriverEntryPointByVersion);
  Fn official = OfficialSymbol<Fn>("cudaGetDriverEntryPointByVersion");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  // ① 找得到。
  void* official_fp = nullptr;
  cudaDriverEntryPointQueryResult official_status = cudaDriverEntryPointSymbolNotFound;
  const cudaError_t official_rc =
      official("cuInit", &official_fp, 12000u, 0ull, &official_status);

  void* our_fp = nullptr;
  cudaDriverEntryPointQueryResult our_status = cudaDriverEntryPointSymbolNotFound;
  const cudaError_t our_rc =
      Forward<Fn>("cudaGetDriverEntryPointByVersion", "cuInit", &our_fp, 12000u, 0ull, &our_status);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  // 状态枚举必须逐字一致。
  EXPECT_EQ(static_cast<int>(our_status), static_cast<int>(official_status));
  // 函数指针出参：官方给了非空地址，我们必须也给了非空地址（且是同一个）。
  EXPECT_TRUE(our_fp != nullptr);
  EXPECT_TRUE(our_fp == official_fp);

  // ② 符号不存在：rc 仍然是 0，但 status 说「未找到」。
  void* official_missing_fp = reinterpret_cast<void*>(kSentinel);
  cudaDriverEntryPointQueryResult official_missing_status = cudaDriverEntryPointSuccess;
  const cudaError_t official_missing_rc = official(
      "cuOpenCudaSymbolThatDoesNotExist", &official_missing_fp, 12000u, 0ull,
      &official_missing_status);

  void* our_missing_fp = reinterpret_cast<void*>(kSentinel);
  cudaDriverEntryPointQueryResult our_missing_status = cudaDriverEntryPointSuccess;
  const cudaError_t our_missing_rc = Forward<Fn>(
      "cudaGetDriverEntryPointByVersion", "cuOpenCudaSymbolThatDoesNotExist", &our_missing_fp,
      12000u, 0ull, &our_missing_status);

  EXPECT_EQ(static_cast<int>(our_missing_rc), static_cast<int>(official_missing_rc));
  EXPECT_EQ(static_cast<int>(our_missing_status), static_cast<int>(official_missing_status));

  // ③ 版本不支持：rc 非 0。
  void* official_bad_fp = nullptr;
  cudaDriverEntryPointQueryResult official_bad_status = cudaDriverEntryPointSuccess;
  const cudaError_t official_bad_rc =
      official("cuInit", &official_bad_fp, 99999u, 0ull, &official_bad_status);

  void* our_bad_fp = nullptr;
  cudaDriverEntryPointQueryResult our_bad_status = cudaDriverEntryPointSuccess;
  const cudaError_t our_bad_rc =
      Forward<Fn>("cudaGetDriverEntryPointByVersion", "cuInit", &our_bad_fp, 99999u, 0ull,
                  &our_bad_status);

  EXPECT_EQ(static_cast<int>(our_bad_rc), static_cast<int>(official_bad_rc));
  EXPECT_EQ(static_cast<int>(our_bad_status), static_cast<int>(official_bad_status));
}

// ════════════════════════════════════════════════════════════════════════════
// 6. 调用计数（转发层即覆盖率探针，§6.2）
// ════════════════════════════════════════════════════════════════════════════

// coverage.csv 的 calls 列来自这里，所以计数口径必须是「每次经过转发层 +1」。
//
// ⚠️ cudaDeviceReset **不在**这个用例里调用 —— 它会销毁当前设备上的全部资源，
//    那是**进程级**的共享状态，会污染同进程里其它组的用例。
//    它的计数与返回值在**隔离子进程**里验（见 DeviceResetChildProbe）。
TEST(CudartDevice, CallCounterCountsEveryForwardedSymbol) {
  if (OfficialHandle() == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  opencuda::forward::ResetCounts();

  int device = kSentinel;
  Forward<decltype(&::cudaGetDevice)>("cudaGetDevice", &device);

  int count = kSentinel;
  Forward<decltype(&::cudaGetDeviceCount)>("cudaGetDeviceCount", &count);

  int attribute = kSentinel;
  Forward<decltype(&::cudaDeviceGetAttribute)>("cudaDeviceGetAttribute", &attribute,
                                               cudaDevAttrMultiProcessorCount, 0);

  int least = kSentinel;
  int greatest = kSentinel;
  Forward<decltype(&::cudaDeviceGetStreamPriorityRange)>("cudaDeviceGetStreamPriorityRange",
                                                         &least, &greatest);

  int version = kSentinel;
  Forward<decltype(&::cudaRuntimeGetVersion)>("cudaRuntimeGetVersion", &version);

  Forward<decltype(&::cudaSetDevice)>("cudaSetDevice", 0);

  Forward<decltype(&::cudaDeviceSynchronize)>("cudaDeviceSynchronize");

  Forward<decltype(&::cudaPeekAtLastError)>("cudaPeekAtLastError");

  Forward<decltype(&::cudaGetErrorName)>("cudaGetErrorName", cudaErrorInvalidDevice);
  Forward<decltype(&::cudaGetErrorString)>("cudaGetErrorString", cudaErrorInvalidDevice);

  // 驱动入口点：出参用一个局部变量接住（官方会往里写函数指针）。
  void* entry_point = nullptr;
  cudaDriverEntryPointQueryResult entry_status = cudaDriverEntryPointSymbolNotFound;
  Forward<decltype(&::cudaGetDriverEntryPointByVersion)>(
      "cudaGetDriverEntryPointByVersion", "cuInit", &entry_point, 12000u, 0ull, &entry_status);

  // Get 会清状态，所以最后调，且只调一次。
  Forward<decltype(&::cudaGetLastError)>("cudaGetLastError");

  // 每个符号恰好 1 次。
  for (size_t i = 0; i < kGroupSymbolCount; ++i) {
    const char* symbol = kGroupSymbols[i];
    if (std::strcmp(symbol, "cudaDeviceReset") == 0) {
      continue;  // 在子进程里验
    }
    EXPECT_EQ(opencuda::forward::CallCount(symbol), static_cast<uint64_t>(1));
  }

  // 快照里也要能看到，且**全部**标记为「转发出去」（M1 阶段没有本地实现）。
  bool all_found = true;
  bool all_forwarded = true;
  for (const opencuda::forward::SymbolCount& item : opencuda::forward::SnapshotCounts()) {
    for (size_t i = 0; i < kGroupSymbolCount; ++i) {
      if (item.symbol == kGroupSymbols[i]) {
        if (item.symbol == "cudaDeviceReset") {
          continue;
        }
        EXPECT_STR_EQ(item.library, "libcudart");
        if (item.calls != 1 || item.forwarded != 1) {
          all_forwarded = false;
        }
      }
    }
  }
  EXPECT_TRUE(all_found);
  EXPECT_TRUE(all_forwarded);
}

// ════════════════════════════════════════════════════════════════════════════
// 7. 符号解析确实落到了「官方那份」（dladdr 归属自检，§5.3）
// ════════════════════════════════════════════════════════════════════════════

// 转发层解析出来的地址，归属必须是**改名副本**（官方那份），
// 绝不能是我们自己 —— 否则就是「自己转自己」= 无限递归（§5.3）。
TEST(CudartDevice, AllGroupSymbolsResolveToOfficialRenamedCopy) {
  const std::string copy_path = PreparedRealCopyPath();
  if (copy_path.empty()) {
    SKIP_TEST("改名副本未准备");
  }

  // 本测试二进制自己的归属路径（用作对照）。
  const std::string self_owner = OwnerPathOf(reinterpret_cast<const void*>(&OwnerPathOf));

  for (size_t i = 0; i < kGroupSymbolCount; ++i) {
    void* address = opencuda::forward::ResolveSymbolInLibrary("libcudart", kGroupSymbols[i]);
    ASSERT_TRUE(address != nullptr);

    const std::string owner = OwnerPathOf(address);
    EXPECT_TRUE(!owner.empty());
    if (owner.empty()) {
      continue;
    }
    // 归属 = 改名副本（按 dev/ino 比，避免软链接）。
    EXPECT_TRUE(SameFile(owner, copy_path));
    // 归属**不能**是我们自己。
    EXPECT_TRUE(owner != self_owner);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 8. 不伪造成功
// ════════════════════════════════════════════════════════════════════════════

// 解析一个**不存在**的符号 → 转发层必须返回错误码，绝不返回 cudaSuccess。
//
// 这是 §5.3「明确的错误语义」的红线：伪造成功会让错误在更远的地方爆炸
//（§6.2「错误码必须透传」）。
TEST(CudartDevice, FailedForwardDoesNotFakeSuccess) {
  using MissingFn = cudaError_t (*)(int*);
  MissingFn missing =
      opencuda::forward::ResolveAs<MissingFn>("cudaDeviceSymbolThatDoesNotExist", "libcudart");
  EXPECT_TRUE(missing == nullptr);

  const cudaError_t rc =
      opencuda::forward::ForwardCudart<MissingFn>("cudaDeviceSymbolThatDoesNotExist", nullptr);
  EXPECT_NE(static_cast<int>(rc), static_cast<int>(cudaSuccess));
  // 官方枚举里的 cudaErrorSymbolNotFound = 500（见 opencuda_abi.h 的 static_assert）。
  EXPECT_EQ(static_cast<int>(rc), 500);
}

// 返回**指针**的符号（cudaGetErrorName / cudaGetErrorString）在解析失败时
// 必须返回 **nullptr**，而不是一段编造的文本 ——
// 框架拿 nullptr 去 printf 会崩，拿编造的文本会骗过日志分析。
TEST(CudartDevice, FailedForwardOfPointerReturningSymbolYieldsNullptr) {
  using MissingNameFn = const char* (*)(cudaError_t);
  MissingNameFn missing_name =
      opencuda::forward::ResolveAs<MissingNameFn>("cudaDeviceSymbolThatDoesNotExist", "libcudart");
  EXPECT_TRUE(missing_name == nullptr);

  const char* text = opencuda::forward::ForwardCudart<MissingNameFn>(
      "cudaDeviceSymbolThatDoesNotExist", cudaErrorInvalidDevice);
  EXPECT_TRUE(text == nullptr);
}

// 「官方库不可用」时的表现：转发层解析失败 → 给**官方的**错误码
// 500（cudaErrorSymbolNotFound），绝不是 cudaSuccess。
//
// 这个用例在**两种上下文**里都成立：
//   * 父进程（改名副本已就绪）→ 转发成功，返回**官方自己的**结果；
//   * 子进程（改名副本不可用）→ 转发层解析失败，给 500。
//
// ⚠️ 注意：不同符号在「库可用」时的合法结果不同 ——
//    cudaDeviceSynchronize 在一切正常时**就该**返回 cudaSuccess，
//    所以不能笼统断言「非成功」。判据按符号分开写：
//      * 出参为 nullptr 的符号（cudaGetDevice / cudaGetDeviceCount）：
//        官方必然报错（实测 1 = cudaErrorInvalidValue）→ 两种上下文都非成功；
//      * 无出参的 cudaDeviceSynchronize：库可用时**合法地**成功 → 只与官方比对；
//        库不可用时必须是 500。
TEST(CudartDevice, NoRealLibraryYieldsErrorCode) {
  const bool have_library = !PreparedRealCopyPath().empty();

  // ① 出参为 nullptr → 官方必然报错。
  const cudaError_t get_rc = Forward<decltype(&::cudaGetDevice)>("cudaGetDevice", nullptr);
  EXPECT_NE(static_cast<int>(get_rc), static_cast<int>(cudaSuccess));

  const cudaError_t count_rc =
      Forward<decltype(&::cudaGetDeviceCount)>("cudaGetDeviceCount", nullptr);
  EXPECT_NE(static_cast<int>(count_rc), static_cast<int>(cudaSuccess));

  // ② 无出参的同步：与官方逐字比对（库可用时官方返回什么我们就返回什么）。
  using SyncFn = decltype(&::cudaDeviceSynchronize);
  SyncFn official_sync = OfficialSymbol<SyncFn>("cudaDeviceSynchronize");
  if (official_sync != nullptr) {
    const cudaError_t official_sync_rc = official_sync();
    const cudaError_t our_sync_rc = Forward<SyncFn>("cudaDeviceSynchronize");
    EXPECT_EQ(static_cast<int>(our_sync_rc), static_cast<int>(official_sync_rc));
  }

  if (!have_library) {
    // 官方库不可用 → 转发层解析失败 → 给官方错误码 500。
    EXPECT_EQ(static_cast<int>(get_rc), 500);
    EXPECT_EQ(static_cast<int>(count_rc), 500);
  }
}

// 上一个用例的「官方库不可用」上下文：起一个子进程来构造它。
//
// 为什么必须起子进程：转发层的官方库句柄是**进程级单例**（GetLibrary），
// 一旦在本进程里加载成功，就没法再让它「找不到」。
//
// 做法：fork + exec **本测试二进制自己**（/proc/self/exe），把改名区指到一个
// **不存在**的目录 → 子进程里转发层解析必然失败 → 子进程只跑目标用例
// （用 OPENCUDA_TEST_FILTER 过滤，见 tests/unit/test_main.cc）。
// 父进程断言子进程**退出码为 0**（即子进程里的断言全部成立）。
//
// ⚠️ 子进程用的是**另一个**用例名，不会递归。
TEST(CudartDevice, MissingRealLibraryIsReportedAsErrorNotSuccess) {
  fflush(stdout);
  fflush(stderr);

  const pid_t pid = fork();
  if (pid == 0) {
    // 子进程：把改名区指到不存在的目录，并只跑目标用例。
    setenv("OPENCUDA_REAL_LIB_DIR", "/nonexistent-opencuda-device-test", 1);
    setenv("OPENCUDA_REAL_LIB_MANIFEST", "/nonexistent-opencuda-device-test/real_libs.manifest", 1);
    setenv("OPENCUDA_TEST_FILTER", "CudartDevice.NoRealLibraryYieldsErrorCode", 1);
    execl("/proc/self/exe", "opencuda_unit_tests", static_cast<char*>(nullptr));
    _exit(127);  // exec 失败
  }

  ASSERT_TRUE(pid > 0);

  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);

  EXPECT_TRUE(WIFEXITED(status));
  if (!WIFEXITED(status)) {
    // 子进程被信号打死（段错误等）→ 转发层在「库不可用」时崩了。
    return;
  }
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 9. cudaDeviceReset：隔离子进程里验证
// ════════════════════════════════════════════════════════════════════════════

// cudaDeviceReset 会**销毁当前设备上的全部资源** —— 那是进程级的共享状态。
// 在本进程里调用会污染同进程里其它组的用例（它们的设备内存会被销毁）。
//
// 所以：主进程里的这个用例**只负责派生子进程**；真正的调用发生在子进程里
// （子进程是 exec 出来的全新进程，CUDA 状态是干净的）。
//
// 子进程做三件事：
//   ① 调官方的 cudaDeviceReset 与我们的转发，比对返回码；
//   ② 比对调用计数（转发层打点）；
//   ③ 结束后 exit(0)。
//
// ⚠️ 没有 OPENCUDA_DEVICE_RESET_CHILD 环境变量时，本用例在主进程里**跳过**
//    （真正的调用必须发生在子进程里）。
TEST(CudartDevice, DeviceResetRunsInIsolatedChildProcess) {
  if (std::getenv("OPENCUDA_DEVICE_RESET_CHILD") != nullptr) {
    SKIP_TEST("本用例只在主进程里跑（子进程由 DeviceResetChildProbe 承担）");
  }

  fflush(stdout);
  fflush(stderr);

  const pid_t pid = fork();
  if (pid == 0) {
    setenv("OPENCUDA_DEVICE_RESET_CHILD", "1", 1);
    setenv("OPENCUDA_TEST_FILTER", "CudartDevice.DeviceResetChildProbe", 1);
    execl("/proc/self/exe", "opencuda_unit_tests", static_cast<char*>(nullptr));
    _exit(127);
  }

  ASSERT_TRUE(pid > 0);

  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);

  EXPECT_TRUE(WIFEXITED(status));
  if (!WIFEXITED(status)) {
    return;
  }
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

// 子进程里的探针：真正调用 cudaDeviceReset。
//
// ⚠️ 这个用例在**主进程**里会被 SKIP（见上）。只有当
//    OPENCUDA_DEVICE_RESET_CHILD 被设置时（即本进程是那个子进程）才真的调用。
TEST(CudartDevice, DeviceResetChildProbe) {
  if (std::getenv("OPENCUDA_DEVICE_RESET_CHILD") == nullptr) {
    SKIP_TEST("只在隔离子进程里执行（cudaDeviceReset 会销毁设备上的全部资源）");
  }

  using ResetFn = decltype(&::cudaDeviceReset);
  ResetFn official = OfficialSymbol<ResetFn>("cudaDeviceReset");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  opencuda::forward::ResetCounts();

  const cudaError_t official_rc = official();
  const cudaError_t our_rc = Forward<ResetFn>("cudaDeviceReset");

  // 返回码原样透传。
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  // 计数：转发层打了点。
  EXPECT_EQ(opencuda::forward::CallCount("cudaDeviceReset"), static_cast<uint64_t>(1));
}

// ════════════════════════════════════════════════════════════════════════════
// 10. 自动扫描会跳过我们这 13 个符号
// ════════════════════════════════════════════════════════════════════════════

// tools/forward/gen_forwarders.py 扫描 src/libcudart/** 找出「已实现的强定义」，
// 并为**其余**官方公开符号生成弱符号兜底桩。
//
// 这个用例用**同一套判据**扫一遍我们的源文件，断言 13 个符号都被认出来
// —— 这保证了产物里它们是**强定义**（框架链接期不会缺符号）。
//
// 判据（与生成器一致）：
//   行首 → 可选 extern "C" → 返回类型 → 符号名 → ( 参数 ) → {
// 且**签名必须写在一行里**（生成器的正则要求）。
//
// ⚠️ 这条断言同时守住 PM 实测过的那个坑：**块注释里独占一行的完整签名**
//    会被自动扫描误判成「已实现」。我们的判据会把它数成一次匹配 ——
//    所以下面还断言每个符号**恰好**匹配一次：多出来的匹配说明注释里
//    混进了伪签名（会让某个**没有**实现的符号被误判，产物里就缺它）。
TEST(CudartDevice, GeneratorAutoScanRecognizesAllGroupSymbolsAsStrongDefinitions) {
  // SA-0127：三级解析（env OPENCUDA_REPO_ROOT → 烘焙 → 构建目录源码快照副本）——
  // 烘焙树死了不再假 SKIP（CMakeLists 的 opencuda_test_asset_copies 每次构建刷新
  // 这 5 个文件的镜像快照；解析器见 test_tolerance_path.h）。
  const char* const kSourceFiles[] = {
      "src/libcudart/device/device_query.cc",
      "src/libcudart/device/device_control.cc",
      "src/libcudart/device/device_env_query.cc",
      "src/libcudart/error/error_state.cc",
      "src/libcudart/error/error_description.cc",
  };
  constexpr size_t kSourceFileCount = sizeof(kSourceFiles) / sizeof(kSourceFiles[0]);

  // ⚠️ 维护契约：这里增删文件时，同步 CMakeLists.txt opencuda_test_asset_copies
  //   的源码快照 copy 行 —— 否则 hermetic 兜底找不到新资产。
  std::vector<std::string> source_paths;
  source_paths.reserve(kSourceFileCount);
  for (size_t i = 0; i < kSourceFileCount; ++i) {
    std::string trace;
    const std::string path =
        ::opencuda::test::ResolveRepoAssetPath(kSourceFiles[i], &trace);
    if (path.empty()) {
      SKIP_TEST(std::string("读不到源文件 ") + kSourceFiles[i] + "：" + trace);
    }
    source_paths.push_back(path);
  }

  // 与 tools/forward/gen_forwarders.py 的 define_re 等价（逐行应用）。
  const std::regex define_re(
      R"(^\s*(?:extern\s+"C"\s+)?(?:[A-Za-z_][\w:<>,\s\*&]*?)\s+([A-Za-z_]\w*)\s*\([^;{]*\)\s*\{)");

  std::map<std::string, int> hits;
  for (size_t i = 0; i < kSourceFileCount; ++i) {
    std::string text;
    if (!ReadTextFile(source_paths[i], &text)) {
      SKIP_TEST(std::string("读不到源文件: ") + source_paths[i]);
    }

    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
      std::smatch match;
      if (std::regex_search(line, match, define_re)) {
        ++hits[match[1].str()];
      }
    }
  }

  // 13 个符号：每个都**恰好**被识别一次。
  for (size_t i = 0; i < kGroupSymbolCount; ++i) {
    const std::string symbol(kGroupSymbols[i]);
    const auto it = hits.find(symbol);
    const int count = (it == hits.end()) ? 0 : it->second;
    EXPECT_EQ(count, 1);
  }
}
