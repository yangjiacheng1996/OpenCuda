// OpenCuda · 单元测试 · libcudart module 组
//
// ── 本组负责的符号 ────────────────────────────────────────────────────────
//
//   cudaFuncSetCacheConfig            设置单个函数的 L1/共享内存缓存偏好
//   cudaFuncSetSharedMemConfig        设置单个函数的共享内存 bank 大小（官方 deprecated）
//   cudaFuncGetName                   取函数名（出参：字符串指针）
//   cudaFuncGetParamInfo              取 kernel 参数的偏移与大小（出参 × 2）
//   cudaGetFuncBySymbol               由 host 符号取 device 入口函数句柄（出参）
//   cudaLibraryGetUnifiedFunction     由 CUDA library + 符号名取统一函数指针（出参）
//
// ── 测试什么、不测什么 ─────────────────────────────────────────────────────
//
// 【要测】**转发行为**（AGENTS.md §9.1 的单元测试层）：
//   1. 出参**原样透传**：官方在错误路径上**不写**出参（出参保持哨兵值），
//      我们也不能写；在成功路径上官方写了出参，我们必须**原样写回**；
//   2. 返回值 / 错误码**原样**透传（含非 0 错误码）；
//   3. 调用被**计数**（转发层即覆盖率探针，§6.2）；
//   4. 符号解析确实落到了**官方改名副本**（dladdr 反查，§5.3 的归属自检）；
//   5. 解析失败时**不伪造成功**（返回错误码而不是 cudaSuccess）。
//
// 【不测】CUDA 语义本身 —— 「cudaFuncGetName 到底该返回什么」是**官方**的行为，
//   由差分测试框架（E4）比对（§9.2）。本层只断言「我们转发的返回值 == 官方那份
//   直接调用的返回值」，**不写死**任何官方错误码的数值。
//
// ── 为什么不再用「文本包含」把被测实现塞进测试单元 ──────────────────────────
//
// 【历史】本文件曾经用预处理指令把
// `src/libcudart/module/module_func_config.cc`
// `src/libcudart/module/module_func_lookup.cc`
// `src/libcudart/module/module_func_query.cc`
// 这三个**源文件**直接**文本包含**进测试单元。三个问题：
//
//   1. **测的是源码，不是产物** —— 包含进来的是一份**副本**，
//      与框架真正加载的 `libcudart.so.13` 里那一份**不是同一个东西**。
//   2. **重复符号的定时炸弹** —— 单元测试目标（CMakeLists.txt 的
//      `opencuda_unit_tests`）只链接 `opencuda_core`（common + forward），
//      **不含** `src/libcudart/**`。一旦有人把 `src/libcudart/**` 加进
//      单元测试目标，立刻变成 **duplicate symbol** 链接错误。
//      这个坑「很隐蔽」：源码读着完全正常，只有在改构建配置时才炸。
//   3. **测试二进制自己导出这 6 个符号** —— 生产形态与测试形态不一致。
//
// 【现在】改成与 memory / stream_event 两组一致的**双层**范式：
//
//   * **本文件**：走转发层的公开入口 `opencuda::forward::ForwardCudart`，
//     复刻**转发链路**（解析 → 归属自检 → 计数 → 原样透传）——
//     与 `src/libcudart/module/` 里那 6 个强实现的函数体**逐字同构**
//     （`OPENCUDA_FORWARD_CUDA` 宏展开后即此）。
//   * **test_cudart_module_product.cc**：直接 `dlopen` 本项目构建出来的
//     `libcudart.so.13`，用 `dlsym` 取符号、用 `dladdr` 反查归属 ——
//     验证「那 6 个强实现**真的进了产物**」「归属是**我们**而不是官方改名副本」。
//
// ── 前置条件 ───────────────────────────────────────────────────────────────
//
// 需要**已准备好的官方改名副本**（tools/forward/prepare_real_libs.py 的产物）。
// 不满足时**跳过**而不是失败（§1.9：环境没准备好是部署状态，不是代码缺陷）。
//
// 非法输入一律用 **nullptr**：官方对「非空的野指针」会**直接解引用** → 段错误
// （实测，见同组 launch 组的记录）。用 nullptr 时官方返回 98 / 1 / 400，
// 是安全的错误路径。
//
// ── 「合法 device 函数句柄」从哪来 ─────────────────────────────────────────
//
// `cudaFuncGetName` / `cudaFuncGetParamInfo` 的成功路径需要**合法的** device
// 函数句柄。本测试二进制是**纯 g++** 编译的（§8.2：统一 gcc/g++），
// 里面**没有任何 `__global__` 函数**，所以拿不到 host 侧的 kernel stub。
//
// 办法：用**手写 PTX** 通过官方 `cudaLibraryLoadData` 现场造一个：
// 官方头文件明说 code 可以是「a NULL-terminated PTX」（cuda_runtime_api.h:13209）。
// 再用 `cudaLibraryGetKernel` 拿到 `cudaKernel_t` —— 官方文档说
// 「If func is not a device entry function, then it is assumed to be a
// cudaKernel_t and used as is」（cuda_runtime_api.h:4050），所以把
// `cudaKernel_t` 传给 `cudaFuncGetName` 是**官方支持的用法**（实测 rc=0，
// 且真的写出了函数名）。
//
// ⚠️ PTX 需要驱动侧的 JIT → 需要**真 GPU**。没有 GPU / JIT 不可用时
//    相关用例**跳过**（不是失败）。

#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

#include "common/common_path.h"
#include "forward/forward_dispatch.h"
#include "forward/forward_library.h"
#include "forward/forward_manifest.h"
#include "opencuda/opencuda_forward.h"
#include "test_framework.h"

namespace {

constexpr char kCudartSoname[] = "libcudart.so.13";

// ── 本组 6 个符号的官方函数指针类型 ────────────────────────────────────────
//
// 用 decltype(&::符号) 取**官方头文件里那个声明**的类型 —— 不手抄签名，
// 类型与官方实现逐字节一致（§5.3 的 ABI 零变更）。
//
// ⚠️ decltype 的操作数是**不求值**的 → 只取类型，不产生符号引用 →
//    即使单元测试目标不链接 src/libcudart/**，也不会有未定义符号。
using SetCacheConfigFn = decltype(&::cudaFuncSetCacheConfig);
using GetNameFn = decltype(&::cudaFuncGetName);
using GetParamInfoFn = decltype(&::cudaFuncGetParamInfo);
using GetFuncBySymbolFn = decltype(&::cudaGetFuncBySymbol);
using LibraryGetUnifiedFn = decltype(&::cudaLibraryGetUnifiedFunction);

// 官方头文件把 cudaFuncSetSharedMemConfig 标成 deprecated —— 引用它会告警。
// 本组是**照抄官方声明**转发它（§7.2），不是自己要用这个 API，
// 故在此**局部**关掉该告警。
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
using SetSharedMemConfigFn = decltype(&::cudaFuncSetSharedMemConfig);
#pragma GCC diagnostic pop

// 造 probe kernel 用的官方入口（**不是**本组被测符号，只是测试夹具）。
using LibraryLoadDataFn = decltype(&::cudaLibraryLoadData);
using LibraryGetKernelFn = decltype(&::cudaLibraryGetKernel);
using LibraryUnloadFn = decltype(&::cudaLibraryUnload);

// 「我们那份」：走转发层的公开入口。
//
// 与 src/libcudart/module/ 里 OPENCUDA_FORWARD_CUDA 宏展开后的调用完全一致：
//   ForwardCudart<Fn>(symbol, args...) = ResolveAs + ForwardCall
//
// 解析失败时它返回**官方的错误码** 500（cudaErrorSymbolNotFound），
// 绝不返回 cudaSuccess（§5.3「不要伪造成功」）。
template <typename Fn, typename... Args>
cudaError_t Forward(const char* symbol, Args&&... args) {
  return opencuda::forward::ForwardCudart<Fn>(symbol, std::forward<Args>(args)...);
}

// 手写的最小 PTX：一个带**一个 u32 参数**的 kernel。
//
// 为什么带参数：`cudaFuncGetParamInfo` 只在 paramIndex < 参数个数时成功
// （实测：参数个数 0 时 idx=0 返回 1 = cudaErrorInvalidValue）。
// 为什么参数用 u32 而不是 u64：`.param .u64` 的写法在本机 JIT 下返回
// 218 = cudaErrorInvalidPtx（实测），u32 则稳定通过。
//
// `.target sm_52` 是最低通用档，驱动会 JIT 到实际 GPU 架构。
constexpr char kProbePtx[] =
    ".version 7.0\n"
    ".target sm_52\n"
    ".address_size 64\n"
    ".visible .entry opencuda_module_probe_kernel(.param .u32 v)\n"
    "{\n"
    "  ret;\n"
    "}\n";

constexpr char kProbeKernelName[] = "opencuda_module_probe_kernel";

// 改名副本是否就绪。返回副本的绝对路径；不在则返回空串。
std::string PreparedRealCopyPath() {
  const std::string path = opencuda::forward::FindRealLibraryPath(kCudartSoname);
  if (path.empty() || !opencuda::common::FileExists(path)) {
    return std::string();
  }
  return path;
}

// 官方改名副本的 dlopen 句柄（进程内只开一次）。
//
// 为什么不 dlclose：转发层自己持有一个句柄且**从不** dlclose
// （官方 runtime 的析构顺序敏感）。我们再 dlclose 只会让引用计数变化，
// 徒增「对象被卸载后又被重新加载」的变数 —— 地址会变，反查判据会变得难懂。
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

// 从官方改名副本里取一个符号（**绕过**我们自己的实现）。
template <typename Fn>
Fn OfficialSymbol(const char* name) {
  void* handle = OfficialHandle();
  if (handle == nullptr) {
    return nullptr;
  }
  dlerror();
  void* address = dlsym(handle, name);
  if (address == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<Fn>(address);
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

// 两个路径是否指向同一个文件（用 dev/ino，副本可能是软链接）。
bool SameFile(const std::string& a, const std::string& b) {
  struct stat sa;
  struct stat sb;
  if (::stat(a.c_str(), &sa) != 0 || ::stat(b.c_str(), &sb) != 0) {
    return a == b;
  }
  return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}

// ── probe kernel 夹具 ──────────────────────────────────────────────────────
//
// 用手写 PTX 现场造一个合法的 device 函数句柄。
// 需要真 GPU（驱动侧 JIT）；不可用时返回 false → 调用方**跳过**用例。
struct ProbeKernel {
  cudaLibrary_t library = nullptr;
  cudaKernel_t kernel = nullptr;
  bool ok = false;
};

// 进程内只造一次：kernel 句柄在 cudaLibraryUnload 之后即失效，
// 所以造好就**一直留着**（与转发层从不 dlclose 的做法一致）。
bool GetProbeKernel(cudaLibrary_t* out_library, cudaKernel_t* out_kernel) {
  static bool attempted = false;
  static cudaLibrary_t library = nullptr;
  static cudaKernel_t kernel = nullptr;
  static bool ok = false;

  if (!attempted) {
    attempted = true;

    LibraryLoadDataFn load_data = OfficialSymbol<LibraryLoadDataFn>("cudaLibraryLoadData");
    LibraryGetKernelFn get_kernel = OfficialSymbol<LibraryGetKernelFn>("cudaLibraryGetKernel");
    if (load_data != nullptr && get_kernel != nullptr) {
      cudaLibrary_t lib = nullptr;
      const cudaError_t rc =
          load_data(&lib, kProbePtx, nullptr, nullptr, 0, nullptr, nullptr, 0);
      if (rc == cudaSuccess && lib != nullptr) {
        cudaKernel_t kern = nullptr;
        const cudaError_t rc2 = get_kernel(&kern, lib, kProbeKernelName);
        if (rc2 == cudaSuccess && kern != nullptr) {
          library = lib;
          kernel = kern;
          ok = true;
        }
      }
    }
  }

  if (out_library != nullptr) {
    *out_library = library;
  }
  if (out_kernel != nullptr) {
    *out_kernel = kernel;
  }
  return ok;
}

// 出参哨兵：用来判断「官方到底写没写这个出参」。
constexpr uintptr_t kOutSentinel = 0xABCDABCDABCDABCDULL;

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 出参型：cudaFuncGetName —— 成功路径上官方真的写出了函数名字符串
// ════════════════════════════════════════════════════════════════════════════
//
// 这是本组最关键的一条：转发必须把**出参指针原样透传**给官方，
// 官方写进调用方缓冲的内容，我们必须一字不差地看到。
//
// 判据：
//   * 我们的返回值 == 官方直接调用的返回值；
//   * 我们拿到的名字 == 官方拿到的名字（**不写死**具体字符串 ——
//     那是官方行为，差分测试的职责，§9.2）；
//   * 我们的出参**确实被写过**（不等于哨兵）—— 证明不是「两边都没写」。
TEST(CudartModule, ForwardsFuncGetNameOutParam) {
  GetNameFn official = OfficialSymbol<GetNameFn>("cudaFuncGetName");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备（先跑 tools/forward/prepare_real_libs.py）");
  }

  cudaKernel_t kernel = nullptr;
  if (!GetProbeKernel(nullptr, &kernel)) {
    SKIP_TEST("无法构造合法 device 函数句柄（需要真 GPU / 驱动侧 PTX JIT）");
  }

  // 官方那一侧。
  const char* official_name = reinterpret_cast<const char*>(kOutSentinel);
  const cudaError_t official_rc = official(&official_name, kernel);

  // 我们这一侧（走转发层）。
  const char* our_name = reinterpret_cast<const char*>(kOutSentinel);
  const cudaError_t our_rc = Forward<GetNameFn>("cudaFuncGetName", &our_name, kernel);

  // 返回值原样透传。
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  // 出参确实被写过了（不是哨兵）—— 官方写成功时我们也要写成功。
  EXPECT_TRUE(reinterpret_cast<uintptr_t>(our_name) != kOutSentinel);
  EXPECT_TRUE(reinterpret_cast<uintptr_t>(official_name) != kOutSentinel);
  EXPECT_TRUE(our_name != nullptr);

  // 内容一字不差。
  if (our_name != nullptr && official_name != nullptr) {
    EXPECT_STR_EQ(std::string(our_name), std::string(official_name));
    // 官方返回的名字应当就是那个 kernel 的名字（PTX 里我们自己写的名字）。
    EXPECT_STR_EQ(std::string(our_name), std::string(kProbeKernelName));
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 出参型：cudaFuncGetParamInfo —— 偏移与大小两个出参都要原样写回
// ════════════════════════════════════════════════════════════════════════════
TEST(CudartModule, ForwardsFuncGetParamInfoOutParams) {
  GetParamInfoFn official = OfficialSymbol<GetParamInfoFn>("cudaFuncGetParamInfo");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  cudaKernel_t kernel = nullptr;
  if (!GetProbeKernel(nullptr, &kernel)) {
    SKIP_TEST("无法构造合法 device 函数句柄（需要真 GPU / 驱动侧 PTX JIT）");
  }

  size_t official_offset = static_cast<size_t>(kOutSentinel);
  size_t official_size = static_cast<size_t>(kOutSentinel);
  const cudaError_t official_rc = official(kernel, 0, &official_offset, &official_size);

  size_t our_offset = static_cast<size_t>(kOutSentinel);
  size_t our_size = static_cast<size_t>(kOutSentinel);
  const cudaError_t our_rc =
      Forward<GetParamInfoFn>("cudaFuncGetParamInfo", kernel, size_t(0), &our_offset, &our_size);

  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  // 两个出参都被写过了。
  EXPECT_TRUE(our_offset != static_cast<size_t>(kOutSentinel));
  EXPECT_TRUE(our_size != static_cast<size_t>(kOutSentinel));

  // 逐个字节一致。
  EXPECT_EQ(our_offset, official_offset);
  EXPECT_EQ(our_size, official_size);

  // ── paramIndex 必须**原样**送达 ──────────────────────────────────────
  //
  // 上面只用了 paramIndex=0 —— 那样「我们把 paramIndex 换成别的值」是
  // **看不见**的（结果一样）。所以这里再用**越界**的 paramIndex：
  // probe kernel 只有 1 个参数，于是 paramIndex=1 必然落在越界路径上。
  //
  // 官方实测（不写死，只与官方比对）：越界 → 1 (cudaErrorInvalidValue)，
  // 且**不写**两个出参。所以：
  //   * 若我们把 paramIndex 换成 0（mutation），我们的返回值会变成 0，
  //     与官方的 1 不一致 → 判据立刻失效；
  //   * 官方在越界路径上不写出参 → 我们也必须不写。
  {
    size_t official_bad_offset = static_cast<size_t>(kOutSentinel);
    size_t official_bad_size = static_cast<size_t>(kOutSentinel);
    const cudaError_t official_bad_rc =
        official(kernel, 1, &official_bad_offset, &official_bad_size);

    size_t our_bad_offset = static_cast<size_t>(kOutSentinel);
    size_t our_bad_size = static_cast<size_t>(kOutSentinel);
    const cudaError_t our_bad_rc =
        Forward<GetParamInfoFn>("cudaFuncGetParamInfo", kernel, size_t(1), &our_bad_offset,
                                &our_bad_size);

    EXPECT_EQ(static_cast<int>(our_bad_rc), static_cast<int>(official_bad_rc));
    // 出参在越界路径上必须保持哨兵（官方不写，我们也不能写）。
    EXPECT_TRUE(official_bad_offset == static_cast<size_t>(kOutSentinel));
    EXPECT_TRUE(official_bad_size == static_cast<size_t>(kOutSentinel));
    EXPECT_TRUE(our_bad_offset == static_cast<size_t>(kOutSentinel));
    EXPECT_TRUE(our_bad_size == static_cast<size_t>(kOutSentinel));

    // 判据本身要有分辨力：合法 index 与越界 index 的官方结果必须不同。
    // 否则「我们 == 官方」可能只是「两边都返回同一个常量」。
    EXPECT_NE(static_cast<int>(official_rc), static_cast<int>(official_bad_rc));
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 3. 出参型：错误路径上官方**不写**出参 —— 我们也绝不能写
// ════════════════════════════════════════════════════════════════════════════
//
// 这一条与上面两条互为反面：光证明「成功路径写了」不够，
// 还要证明「失败路径**没有**多写」—— 那是「伪造官方行为」的红线。
//
// 官方实测（不写死，只与官方比对）：
//   cudaFuncGetName(name=NULL, 合法 func)   → 1   (cudaErrorInvalidValue)
//   cudaFuncGetName(合法 name, func=NULL)   → 98  (cudaErrorInvalidDeviceFunction)
//   cudaFuncGetParamInfo(func=NULL, ...)    → 98，且**不写**两个出参
TEST(CudartModule, DoesNotFabricateOutParamsOnErrorPath) {
  GetNameFn official_name_fn = OfficialSymbol<GetNameFn>("cudaFuncGetName");
  GetParamInfoFn official_param_fn = OfficialSymbol<GetParamInfoFn>("cudaFuncGetParamInfo");
  if (official_name_fn == nullptr || official_param_fn == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  // ── cudaFuncGetName：出参为 NULL ──
  {
    const cudaError_t official_rc = official_name_fn(nullptr, nullptr);
    const cudaError_t our_rc = Forward<GetNameFn>("cudaFuncGetName", nullptr, nullptr);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    // 非 0 错误码不能被改写成成功（§5.3「不要伪造成功」）。
    EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(cudaSuccess));
  }

  // ── cudaFuncGetName：func 为 NULL —— 出参必须保持哨兵 ──
  {
    const char* official_name = reinterpret_cast<const char*>(kOutSentinel);
    const cudaError_t official_rc = official_name_fn(&official_name, nullptr);
    const char* our_name = reinterpret_cast<const char*>(kOutSentinel);
    const cudaError_t our_rc = Forward<GetNameFn>("cudaFuncGetName", &our_name, nullptr);

    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(cudaSuccess));
    // 官方没写 → 我们也不能写。
    EXPECT_TRUE(reinterpret_cast<uintptr_t>(official_name) == kOutSentinel);
    EXPECT_TRUE(reinterpret_cast<uintptr_t>(our_name) == kOutSentinel);
  }

  // ── cudaFuncGetParamInfo：func 为 NULL —— 两个出参都必须保持哨兵 ──
  {
    size_t official_offset = static_cast<size_t>(kOutSentinel);
    size_t official_size = static_cast<size_t>(kOutSentinel);
    const cudaError_t official_rc =
        official_param_fn(nullptr, 0, &official_offset, &official_size);

    size_t our_offset = static_cast<size_t>(kOutSentinel);
    size_t our_size = static_cast<size_t>(kOutSentinel);
    const cudaError_t our_rc =
        Forward<GetParamInfoFn>("cudaFuncGetParamInfo", nullptr, size_t(0), &our_offset,
                                &our_size);

    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(cudaSuccess));
    EXPECT_TRUE(official_offset == static_cast<size_t>(kOutSentinel));
    EXPECT_TRUE(official_size == static_cast<size_t>(kOutSentinel));
    EXPECT_TRUE(our_offset == static_cast<size_t>(kOutSentinel));
    EXPECT_TRUE(our_size == static_cast<size_t>(kOutSentinel));
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 4. cudaFuncSetCacheConfig / cudaFuncSetSharedMemConfig
// ════════════════════════════════════════════════════════════════════════════
//
// 这两个是**入参型**（没有出参），所以要证明「参数原样送达」。
//
// 判据：官方对 `func == nullptr` 与「合法 func」给出**不同**结果
// （实测 98 vs 0），于是「func 是不是原值送到了」就有了可观测的判据：
// 若我们把 func 换成了别的值，两次调用的结果就会一样 → 判据失效。
TEST(CudartModule, ForwardsFuncSetConfigArguments) {
  SetCacheConfigFn official_cache = OfficialSymbol<SetCacheConfigFn>("cudaFuncSetCacheConfig");
  if (official_cache == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  cudaKernel_t kernel = nullptr;
  const bool have_kernel = GetProbeKernel(nullptr, &kernel);

  // 非法 func：官方与我们的结果必须一致，且非 0。
  {
    const cudaError_t official_rc = official_cache(nullptr, cudaFuncCachePreferNone);
    const cudaError_t our_rc =
        Forward<SetCacheConfigFn>("cudaFuncSetCacheConfig", nullptr, cudaFuncCachePreferNone);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(cudaSuccess));
  }

  if (have_kernel) {
    // 合法 func：官方成功，我们也要成功（不能把成功变成失败）。
    const cudaError_t official_rc = official_cache(kernel, cudaFuncCachePreferShared);
    const cudaError_t our_rc =
        Forward<SetCacheConfigFn>("cudaFuncSetCacheConfig", kernel, cudaFuncCachePreferShared);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(cudaSuccess));

    // 判据本身要有分辨力：两种输入的官方结果必须不同。
    const cudaError_t official_bad = official_cache(nullptr, cudaFuncCachePreferNone);
    EXPECT_NE(static_cast<int>(official_rc), static_cast<int>(official_bad));
  }
}

TEST(CudartModule, ForwardsFuncSetSharedMemConfigArguments) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  SetSharedMemConfigFn official_shared =
      OfficialSymbol<SetSharedMemConfigFn>("cudaFuncSetSharedMemConfig");
#pragma GCC diagnostic pop
  if (official_shared == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  cudaKernel_t kernel = nullptr;
  const bool have_kernel = GetProbeKernel(nullptr, &kernel);

  // 非法 func：官方与我们的结果必须一致，且非 0。
  {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    const cudaError_t official_rc = official_shared(nullptr, cudaSharedMemBankSizeDefault);
    const cudaError_t our_rc =
        Forward<SetSharedMemConfigFn>("cudaFuncSetSharedMemConfig", nullptr,
                                     cudaSharedMemBankSizeDefault);
#pragma GCC diagnostic pop
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(cudaSuccess));
  }

  if (have_kernel) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    const cudaError_t official_rc = official_shared(kernel, cudaSharedMemBankSizeFourByte);
    const cudaError_t our_rc = Forward<SetSharedMemConfigFn>(
        "cudaFuncSetSharedMemConfig", kernel, cudaSharedMemBankSizeFourByte);
#pragma GCC diagnostic pop
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(cudaSuccess));
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 5. cudaGetFuncBySymbol —— 出参型（device 入口函数句柄）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudartModule, ForwardsGetFuncBySymbolOutParam) {
  GetFuncBySymbolFn official = OfficialSymbol<GetFuncBySymbolFn>("cudaGetFuncBySymbol");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  // ── 出参为 NULL ──
  {
    const cudaError_t official_rc = official(nullptr, nullptr);
    const cudaError_t our_rc = Forward<GetFuncBySymbolFn>("cudaGetFuncBySymbol", nullptr, nullptr);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(cudaSuccess));
  }

  // ── symbolPtr 为 NULL：出参必须保持哨兵（官方在错误路径上不写它）──
  {
    cudaFunction_t official_fn = reinterpret_cast<cudaFunction_t>(kOutSentinel);
    const cudaError_t official_rc = official(&official_fn, nullptr);

    cudaFunction_t our_fn = reinterpret_cast<cudaFunction_t>(kOutSentinel);
    const cudaError_t our_rc = Forward<GetFuncBySymbolFn>("cudaGetFuncBySymbol", &our_fn, nullptr);

    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(cudaSuccess));
    EXPECT_TRUE(reinterpret_cast<uintptr_t>(official_fn) == kOutSentinel);
    EXPECT_TRUE(reinterpret_cast<uintptr_t>(our_fn) == kOutSentinel);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 6. cudaLibraryGetUnifiedFunction —— 出参型（统一函数指针）
// ════════════════════════════════════════════════════════════════════════════
TEST(CudartModule, ForwardsLibraryGetUnifiedFunctionOutParam) {
  LibraryGetUnifiedFn official =
      OfficialSymbol<LibraryGetUnifiedFn>("cudaLibraryGetUnifiedFunction");
  if (official == nullptr) {
    SKIP_TEST("改名副本未准备");
  }

  // ── 出参为 NULL ──
  {
    const cudaError_t official_rc = official(nullptr, nullptr, nullptr);
    const cudaError_t our_rc =
        Forward<LibraryGetUnifiedFn>("cudaLibraryGetUnifiedFunction", nullptr, nullptr, nullptr);
    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(cudaSuccess));
  }

  // ── library 为 NULL：出参必须保持哨兵 ──
  {
    void* official_fptr = reinterpret_cast<void*>(kOutSentinel);
    const cudaError_t official_rc = official(&official_fptr, nullptr, "opencuda_module_probe");

    void* our_fptr = reinterpret_cast<void*>(kOutSentinel);
    const cudaError_t our_rc = Forward<LibraryGetUnifiedFn>(
        "cudaLibraryGetUnifiedFunction", &our_fptr, nullptr, "opencuda_module_probe");

    EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
    EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(cudaSuccess));
    EXPECT_TRUE(reinterpret_cast<uintptr_t>(official_fptr) == kOutSentinel);
    EXPECT_TRUE(reinterpret_cast<uintptr_t>(our_fptr) == kOutSentinel);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 7. 调用计数正确（转发层即覆盖率探针，§6.2）
// ════════════════════════════════════════════════════════════════════════════
//
// coverage.csv 的 calls 列来自这里，所以计数口径必须是「每次经过转发层 +1」。
// 用**增量**（before/after）而不是绝对值 —— 避免与其它用例的调用互相干扰。
TEST(CudartModule, CountsForwardedCalls) {
  const uint64_t before_cache = opencuda::forward::CallCount("cudaFuncSetCacheConfig");
  const uint64_t before_name = opencuda::forward::CallCount("cudaFuncGetName");
  const uint64_t before_param = opencuda::forward::CallCount("cudaFuncGetParamInfo");
  const uint64_t before_by_symbol = opencuda::forward::CallCount("cudaGetFuncBySymbol");
  const uint64_t before_unified = opencuda::forward::CallCount("cudaLibraryGetUnifiedFunction");
  uint64_t before_shared = 0;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  before_shared = opencuda::forward::CallCount("cudaFuncSetSharedMemConfig");
#pragma GCC diagnostic pop

  Forward<SetCacheConfigFn>("cudaFuncSetCacheConfig", nullptr, cudaFuncCachePreferNone);
  Forward<SetCacheConfigFn>("cudaFuncSetCacheConfig", nullptr, cudaFuncCachePreferNone);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  Forward<SetSharedMemConfigFn>("cudaFuncSetSharedMemConfig", nullptr,
                                cudaSharedMemBankSizeDefault);
#pragma GCC diagnostic pop
  Forward<GetNameFn>("cudaFuncGetName", nullptr, nullptr);
  Forward<GetParamInfoFn>("cudaFuncGetParamInfo", nullptr, size_t(0), nullptr, nullptr);
  Forward<GetFuncBySymbolFn>("cudaGetFuncBySymbol", nullptr, nullptr);
  Forward<LibraryGetUnifiedFn>("cudaLibraryGetUnifiedFunction", nullptr, nullptr, nullptr);

  EXPECT_EQ(opencuda::forward::CallCount("cudaFuncSetCacheConfig") - before_cache,
            static_cast<uint64_t>(2));
  EXPECT_EQ(opencuda::forward::CallCount("cudaFuncGetName") - before_name,
            static_cast<uint64_t>(1));
  EXPECT_EQ(opencuda::forward::CallCount("cudaFuncGetParamInfo") - before_param,
            static_cast<uint64_t>(1));
  EXPECT_EQ(opencuda::forward::CallCount("cudaGetFuncBySymbol") - before_by_symbol,
            static_cast<uint64_t>(1));
  EXPECT_EQ(opencuda::forward::CallCount("cudaLibraryGetUnifiedFunction") - before_unified,
            static_cast<uint64_t>(1));
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  EXPECT_EQ(opencuda::forward::CallCount("cudaFuncSetSharedMemConfig") - before_shared,
            static_cast<uint64_t>(1));
#pragma GCC diagnostic pop

  // 快照里也要能看到，且全部标记为「转发出去」。
  bool seen = false;
  for (const opencuda::forward::SymbolCount& item : opencuda::forward::SnapshotCounts()) {
    if (item.symbol == "cudaFuncGetName") {
      seen = true;
      EXPECT_STR_EQ(item.library, "libcudart");
      EXPECT_TRUE(item.calls >= 1);
      EXPECT_TRUE(item.forwarded >= 1);
    }
  }
  EXPECT_TRUE(seen);
}

// ════════════════════════════════════════════════════════════════════════════
// 8. 符号解析确实落到了「官方那份」（dladdr 归属自检，§5.3）
// ════════════════════════════════════════════════════════════════════════════
//
// 这是防「转发转自己 → 无限递归」的最后一道闸。
// 判据：转发层解析出的每个符号，其归属文件必须是**改名副本**，
// 且**不能**是本测试二进制自己。
TEST(CudartModule, ResolvesToOfficialRenamedCopy) {
  const std::string copy_path = PreparedRealCopyPath();
  if (copy_path.empty()) {
    SKIP_TEST("改名副本未准备");
  }

  const char* symbols[] = {"cudaFuncSetCacheConfig",
                           "cudaFuncSetSharedMemConfig",
                           "cudaFuncGetName",
                           "cudaFuncGetParamInfo",
                           "cudaGetFuncBySymbol",
                           "cudaLibraryGetUnifiedFunction"};

  // 本测试二进制自己的归属路径（用作对照）。
  const std::string self_owner = OwnerPathOf(reinterpret_cast<const void*>(&OwnerPathOf));

  for (const char* name : symbols) {
    void* address = opencuda::forward::ResolveSymbolInLibrary("libcudart", name);
    ASSERT_TRUE(address != nullptr);

    const std::string owner = OwnerPathOf(address);
    EXPECT_TRUE(!owner.empty());
    if (owner.empty()) {
      continue;
    }

    // 归属必须是改名副本（dev/ino 比较：副本可能是软链接）。
    EXPECT_TRUE(SameFile(owner, copy_path));
    // 归属**不能**是我们自己。
    EXPECT_TRUE(owner != self_owner);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 9. 不伪造成功：解析失败时返回错误码，而不是假装成功
// ════════════════════════════════════════════════════════════════════════════
//
// 这个用例在**两种上下文**里都成立：
//
//   * 父进程（官方改名副本就绪）→ 官方返回它自己的错误码（实测 98 / 1 / 400）；
//   * 子进程（改名副本**不可用**，见下一个用例）→ 转发层解析失败，
//     必须给**官方的错误码** 500（cudaErrorSymbolNotFound），绝不是 cudaSuccess。
//
// 两种情况下都**不能**是 cudaSuccess —— 这正是 §5.3「不要伪造成功」的可观测形式。
TEST(CudartModule, NoRealLibraryYieldsErrorCode) {
  const bool have_library = !PreparedRealCopyPath().empty();

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  const cudaError_t shared_rc =
      Forward<SetSharedMemConfigFn>("cudaFuncSetSharedMemConfig", nullptr,
                                    cudaSharedMemBankSizeDefault);
#pragma GCC diagnostic pop
  const cudaError_t cache_rc =
      Forward<SetCacheConfigFn>("cudaFuncSetCacheConfig", nullptr, cudaFuncCachePreferNone);
  const cudaError_t name_rc = Forward<GetNameFn>("cudaFuncGetName", nullptr, nullptr);
  const cudaError_t param_rc =
      Forward<GetParamInfoFn>("cudaFuncGetParamInfo", nullptr, size_t(0), nullptr, nullptr);
  const cudaError_t by_symbol_rc = Forward<GetFuncBySymbolFn>("cudaGetFuncBySymbol", nullptr, nullptr);
  const cudaError_t unified_rc =
      Forward<LibraryGetUnifiedFn>("cudaLibraryGetUnifiedFunction", nullptr, nullptr, nullptr);

  EXPECT_NE(static_cast<int>(shared_rc), static_cast<int>(cudaSuccess));
  EXPECT_NE(static_cast<int>(cache_rc), static_cast<int>(cudaSuccess));
  EXPECT_NE(static_cast<int>(name_rc), static_cast<int>(cudaSuccess));
  EXPECT_NE(static_cast<int>(param_rc), static_cast<int>(cudaSuccess));
  EXPECT_NE(static_cast<int>(by_symbol_rc), static_cast<int>(cudaSuccess));
  EXPECT_NE(static_cast<int>(unified_rc), static_cast<int>(cudaSuccess));

  if (!have_library) {
    // 官方库不可用 → 转发层解析失败 → 给官方错误码 500（cudaErrorSymbolNotFound）。
    EXPECT_EQ(static_cast<int>(shared_rc), 500);
    EXPECT_EQ(static_cast<int>(cache_rc), 500);
    EXPECT_EQ(static_cast<int>(name_rc), 500);
    EXPECT_EQ(static_cast<int>(param_rc), 500);
    EXPECT_EQ(static_cast<int>(by_symbol_rc), 500);
    EXPECT_EQ(static_cast<int>(unified_rc), 500);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 9b. 上一个用例的「官方库不可用」上下文：起一个子进程来构造它
// ════════════════════════════════════════════════════════════════════════════
//
// 为什么必须起子进程：转发层的官方库句柄是**进程级单例**（GetLibrary），
// 一旦在本进程里加载成功，就没法再让它「找不到」。
//
// 做法：fork + exec **本测试二进制自己**（/proc/self/exe），把改名区指到一个
// **不存在**的目录 → 子进程里转发层解析必然失败 → 子进程只跑上面那个用例
// （用 OPENCUDA_TEST_FILTER 过滤，见 tests/unit/test_main.cc）。
// 父进程断言子进程**退出码为 0**（即子进程里的断言全部成立）。
//
// ⚠️ 必须用 **exec**（而不是只 fork）：fork 出来的子进程会**继承**父进程里
// 已经 dlopen 好的改名副本 —— 那样「找不到官方库」的上下文就构造不出来。
// exec 会换成全新的进程映像，静态状态全部重置。
//
// ⚠️ 子进程用的是**另一个**用例名，不会递归。
TEST(CudartModule, MissingRealLibraryIsReportedAsErrorNotSuccess) {
  fflush(stdout);
  fflush(stderr);

  const pid_t pid = fork();
  if (pid == 0) {
    // 子进程：把改名区指到不存在的目录，并只跑目标用例。
    setenv("OPENCUDA_REAL_LIB_DIR", "/nonexistent-opencuda-module-test", 1);
    setenv("OPENCUDA_REAL_LIB_MANIFEST",
           "/nonexistent-opencuda-module-test/real_libs.manifest", 1);
    setenv("OPENCUDA_TEST_FILTER", "CudartModule.NoRealLibraryYieldsErrorCode", 1);
    execl("/proc/self/exe", "opencuda_unit_tests", static_cast<char*>(nullptr));
    _exit(127);  // exec 失败
  }

  ASSERT_TRUE(pid > 0);

  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);

  EXPECT_TRUE(WIFEXITED(status));
  if (!WIFEXITED(status)) {
    // 子进程被信号打死（段错误等）→ 转发层在「库不可用」时崩了。
    // 上面那条 EXPECT_TRUE 已经记了失败，这里直接收尾。
    return;
  }
  EXPECT_EQ(WEXITSTATUS(status), 0);
}
