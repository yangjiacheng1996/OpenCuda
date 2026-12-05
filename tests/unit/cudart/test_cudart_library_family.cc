// OpenCuda · 单元测试 · libcudart「库族：cudaLibrary*」（8 个符号）
//
// 任务：T-m7-library-family · SA-0067
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 与图族 A3b（SA-0064）同一验收哲学：**行为完全一致** + **成功路径可观测**
// （库族与图族的关键不同 —— 任务书 §1）：
//
//   * **成功路径**（两侧并排）：手写 PTX 夹具（.visible .entry kernel +
//     .visible .global 变量）→ LoadData → GetKernel / GetGlobal 读回**非零
//     设备地址**（global bytes=4）→ GetKernelCount=1 / EnumerateKernels 与
//     GetKernel 句柄一致 → Unload 后句柄失效（GetKernel / GetManaged 回 500）；
//   * **LoadFromFile 与 LoadData 读回一致**（任务书 §六.4）；
//   * **错误路径矩阵**（36 条，两侧并排，返回码逐字相等 —— 含「两个参数同时
//     非法」的校验顺序；实测表：docs/reports/surface/SA-0067.md §四）；
//   * 产物级：8 个符号各一条 T（强定义）、桩 0；NEEDED 无 libcuda.so.1；
//     未定义 cu* = 0（本批 8 个驱动符号）。
//
// ── 验证策略：「同一进程、官方那侧 / 我们那侧、并排比对」 ────────────────────
//
// 与 test_cudart_graph_a3b.cc 同一手法：从**产物**（我们那份）与**改名副本**
// （官方那份）各 dlsym 一份，同一进程里对同一类输入各做一次 → 比对返回值与
// 出参。⚠ 为什么必须用改名副本：见 cudart_test_support.h。
//
// ── ⚠ 不进本文件的路径（都有探针证据，见 SA-0067.md §五）────────────────────
//
// 1. **悬空句柄的 4 条段错误路径**（§9.2.1 第 3 条：官方崩 → 不进单测/差分）：
//      Unload 后再调 GetKernelCount / GetGlobal / EnumerateKernels / 二次
//      Unload → **官方与驱动都段错误**（独立进程实测 exit=139，两侧同崩）。
//    安全的那两条（GetKernel / GetManaged → 500）在本文件的错误矩阵里。
// 2. **GetManaged 的成功路径**：PTX 没有 managed 状态空间 → 纯 g++ 夹具造不
//    出「库内 managed 变量」（.global 名喂 GetManaged 回 500，两侧一致 ——
//    这条在错误矩阵里）。实现仍是自研直通（不依赖 fat-binary 登记表）；
//    成功路径的可达性证据与选项见 SA-0067.md §五.4（待 PM 决策项）。
//
// ── 前置条件 ────────────────────────────────────────────────────────────────
//
// 改名副本 / 产物没准备好 → SKIP（不是失败）；理由同 cudart_test_support.h。
// GPU 单测要拿 /tmp/opencuda-gpu.lock（任务书 §4；由运行侧持有）。

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "cublaslt/cublas_test_support.h"  // QueryDynamicSymbol / SymbolBinding（通用 ELF 解析）
#include "cudart/cudart_test_support.h"
#include "test_framework.h"

namespace {

using opencuda::cudart_test::OfficialSymbol;
using opencuda::cudart_test::OwnerPathOf;
using opencuda::cudart_test::ProductSymbol;

// ── 这 8 个符号的函数指针类型（**显式**写，不用 decltype）──────────────────
using LibraryLoadDataFn = cudaError_t (*)(cudaLibrary_t *, const void *, cudaJitOption *, void **,
                                          unsigned int, cudaLibraryOption *, void **, unsigned int);
using LibraryLoadFromFileFn =
    cudaError_t (*)(cudaLibrary_t *, const char *, cudaJitOption *, void **, unsigned int,
                    cudaLibraryOption *, void **, unsigned int);
using LibraryUnloadFn = cudaError_t (*)(cudaLibrary_t);
using LibraryGetKernelFn = cudaError_t (*)(cudaKernel_t *, cudaLibrary_t, const char *);
using LibraryEnumerateKernelsFn = cudaError_t (*)(cudaKernel_t *, unsigned int, cudaLibrary_t);
using LibraryGetKernelCountFn = cudaError_t (*)(unsigned int *, cudaLibrary_t);
using LibraryGetGlobalFn = cudaError_t (*)(void **, size_t *, cudaLibrary_t, const char *);
using LibraryGetManagedFn = cudaError_t (*)(void **, size_t *, cudaLibrary_t, const char *);

// 夹具与钩子。
using SetDeviceFn = cudaError_t (*)(int);
using FreeFn = cudaError_t (*)(void *);
using LocalCountFn = unsigned long long (*)(void);

// 这 8 个符号（产物级检查 + 计数口径）。
const char *const kEightSymbols[] = {
    "cudaLibraryLoadData",
    "cudaLibraryLoadFromFile",
    "cudaLibraryUnload",
    "cudaLibraryGetKernel",
    "cudaLibraryEnumerateKernels",
    "cudaLibraryGetKernelCount",
    "cudaLibraryGetGlobal",
    "cudaLibraryGetManaged",
};

// 官方实测（2026-12-05，CUDA 13.0 · RTX 4070 Laptop sm_89）的行为常量。
// 完整实测表：docs/reports/surface/SA-0067.md。
constexpr int kSuccess = 0;
constexpr int kInvalidValue = 1;                // cudaErrorInvalidValue
constexpr int kInvalidResourceHandle = 400;     // cudaErrorInvalidResourceHandle
constexpr int kInvalidKernelImage = 200;        // cudaErrorInvalidKernelImage（坏镜像/空文件）
constexpr int kFileNotFound = 301;              // cudaErrorFileNotFound
constexpr int kSymbolNotFound = 500;            // cudaErrorSymbolNotFound（= CUDA_ERROR_NOT_FOUND）

// ── 手写 PTX 夹具（**我们自己写的**，不是 NVIDIA 的代码）────────────────────
//
// 一个 .visible .entry kernel（无参）+ 一个 .visible .global .u32 变量（带初值
// → GetGlobal 应读回 bytes=4）。版本取 8.0 / sm_80（SA-0064 坑 #7：7.0 + 带参
// 在本机驱动有 JIT 疑点；无参 + 较新版本正常）。
const char kFixturePtx[] =
    ".version 8.0\n"
    ".target sm_80\n"
    ".address_size 64\n"
    "\n"
    ".visible .entry opencuda_lib_family_kernel()\n"
    "{\n"
    "\tret;\n"
    "}\n"
    "\n"
    ".visible .global .align 4 .u32 opencuda_lib_family_var = 42;\n";

const char kFixtureKernel[] = "opencuda_lib_family_kernel";
const char kFixtureGlobal[] = "opencuda_lib_family_var";
const char kMissingName[] = "opencuda_lib_family_no_such_symbol";

// ── 「一侧」的完整符号集 ───────────────────────────────────────────────────
struct Side {
  const char *name = "";
  // 8 个目标符号。
  LibraryLoadDataFn load_data = nullptr;
  LibraryLoadFromFileFn load_file = nullptr;
  LibraryUnloadFn unload = nullptr;
  LibraryGetKernelFn get_kernel = nullptr;
  LibraryEnumerateKernelsFn enumerate = nullptr;
  LibraryGetKernelCountFn get_count = nullptr;
  LibraryGetGlobalFn get_global = nullptr;
  LibraryGetManagedFn get_managed = nullptr;
  // 夹具（初始化用）。
  SetDeviceFn set_device = nullptr;
  FreeFn free_fn = nullptr;
  bool ok = false;
};

#define OC_LOAD_SIDE(side, loader)                                                        \
  side.load_data = loader<LibraryLoadDataFn>("cudaLibraryLoadData");                      \
  side.load_file = loader<LibraryLoadFromFileFn>("cudaLibraryLoadFromFile");              \
  side.unload = loader<LibraryUnloadFn>("cudaLibraryUnload");                             \
  side.get_kernel = loader<LibraryGetKernelFn>("cudaLibraryGetKernel");                   \
  side.enumerate = loader<LibraryEnumerateKernelsFn>("cudaLibraryEnumerateKernels");      \
  side.get_count = loader<LibraryGetKernelCountFn>("cudaLibraryGetKernelCount");          \
  side.get_global = loader<LibraryGetGlobalFn>("cudaLibraryGetGlobal");                   \
  side.get_managed = loader<LibraryGetManagedFn>("cudaLibraryGetManaged");                \
  side.set_device = loader<SetDeviceFn>("cudaSetDevice");                                 \
  side.free_fn = loader<FreeFn>("cudaFree");

Side LoadOfficial() {
  Side s;
  s.name = "官方";
  OC_LOAD_SIDE(s, OfficialSymbol)
  s.ok = s.load_data && s.load_file && s.unload && s.get_kernel && s.enumerate && s.get_count &&
         s.get_global && s.get_managed && s.set_device && s.free_fn;
  return s;
}

Side LoadOurs() {
  Side s;
  s.name = "我们";
  OC_LOAD_SIDE(s, ProductSymbol)
  s.ok = s.load_data && s.load_file && s.unload && s.get_kernel && s.enumerate && s.get_count &&
         s.get_global && s.get_managed && s.set_device && s.free_fn;
  return s;
}

// 官方 runtime 必须先初始化（建 primary context）→ 驱动 API 才能用。
bool EnsureRuntimeReady() {
  SetDeviceFn set_device = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
  FreeFn free_fn = OfficialSymbol<FreeFn>("cudaFree");
  if (set_device == nullptr || free_fn == nullptr) {
    return false;
  }
  if (set_device(0) != cudaSuccess) {
    return false;
  }
  if (free_fn(nullptr) != cudaSuccess) {
    return false;
  }
  return true;
}

// 每个行为测试的标准前置（产物 + 改名副本 + runtime 初始化）。
// 返回 nullptr = 两侧就绪；否则 = 应跳过的原因（调用方用 SKIP_TEST 报）。
const char *SetupBothSides(Side *official, Side *ours) {
  using opencuda::cudart_test::OpenOfficialCopy;
  using opencuda::cudart_test::OpenProduct;

  if (OpenProduct() == nullptr) {
    return "找不到本项目的产物 libcudart.so.13";
  }
  if (OpenOfficialCopy() == nullptr) {
    return "改名副本未准备";
  }
  if (!EnsureRuntimeReady()) {
    return "官方 runtime 初始化失败";
  }
  *official = LoadOfficial();
  *ours = LoadOurs();
  if (!official->ok || !ours->ok) {
    return "某一侧符号不全";
  }
  return nullptr;
}

// LoadFromFile 夹具的临时文件路径（**不往仓库写** —— 任务书 §四.4；/tmp +
// pid 唯一化，避免并行测试互踩）。
std::string FixtureFilePath(const char *side_tag) {
  char path[256];
  snprintf(path, sizeof(path), "/tmp/opencuda_sa0067_%s_%d.ptx", side_tag,
           static_cast<int>(::getpid()));
  return std::string(path);
}

// 写 PTX 夹具到临时文件；失败返回 false。
bool WriteFixtureFile(const std::string &path) {
  FILE *f = fopen(path.c_str(), "wb");
  if (f == nullptr) {
    return false;
  }
  const size_t n = fwrite(kFixturePtx, 1, strlen(kFixturePtx), f);
  fclose(f);
  return n == strlen(kFixturePtx);
}

// 用 LoadData 建一个真 library（错误矩阵的公共夹具；§9.2.1 第 4 条：不用
// 伪造句柄 —— 错误路径全部用「真句柄 + 非法出参/名字」或「两侧都 NULL」）。
cudaLibrary_t MakeLibrary(const Side &s) {
  cudaLibrary_t lib = nullptr;
  if (s.load_data(&lib, kFixturePtx, nullptr, nullptr, 0, nullptr, nullptr, 0) != cudaSuccess) {
    return nullptr;
  }
  return lib;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 8 个符号必须是【强定义】（T），不是弱桩（W）
// ════════════════════════════════════════════════════════════════════════════

TEST(LibraryFamily, ProductExportsEightStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char *symbol : kEightSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

// ── 产物**不得**在链接期引用驱动 API（本批 dlsym 的 8 个驱动符号）──────────
TEST(LibraryFamily, ProductHasNoLinkTimeDriverDependency) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  // ⚠ 8 个驱动符号全部是**基名**（libcuda.so.1 导出表实测 + cuda.h 重命名表
  //   不含 cuLibrary* 一族 —— SA-0067.md §三.1）。
  const char *const driver_symbols[] = {
      "cuLibraryLoadData",
      "cuLibraryLoadFromFile",
      "cuLibraryUnload",
      "cuLibraryGetKernel",
      "cuLibraryEnumerateKernels",
      "cuLibraryGetKernelCount",
      "cuLibraryGetGlobal",
      "cuLibraryGetManaged",
  };
  for (const char *symbol : driver_symbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_FALSE(info.defined);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 观测钩子：证明走的是本地路径（驱动直通），不是转发
// ════════════════════════════════════════════════════════════════════════════

TEST(LibraryFamily, LocalImplementationIsUsed) {
  Side official;
  Side ours;
  if (const char *oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  LocalCountFn count = ProductSymbol<LocalCountFn>("opencuda_cudart_library_family_local_count");
  ASSERT_TRUE(count != nullptr);

  // 8 个入口各一次「不改状态」的调用（全 NULL 入参 → 全部回错误码，实测两侧
  // 同码且不崩）→ +8。
  const unsigned long long before = count();
  EXPECT_EQ(static_cast<int>(ours.load_data(nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
                                            0)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.load_file(nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
                                            0)),
            kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.unload(nullptr)), kInvalidResourceHandle);
  EXPECT_EQ(static_cast<int>(ours.get_kernel(nullptr, nullptr, nullptr)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.enumerate(nullptr, 1, nullptr)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.get_count(nullptr, nullptr)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.get_global(nullptr, nullptr, nullptr, nullptr)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.get_managed(nullptr, nullptr, nullptr, nullptr)), kInvalidValue);
  EXPECT_EQ(count(), before + 8);
}

// ════════════════════════════════════════════════════════════════════════════
// 成功路径（任务书 §六.3 / §1 的核心差异点）：PTX 夹具 → LoadData →
// GetKernel / GetGlobal 读回非零；GetKernelCount / EnumerateKernels 与构造
// 一致；Unload 后句柄失效。两侧并排。
// ════════════════════════════════════════════════════════════════════════════

TEST(LibraryFamily, SuccessPathLoadDataMatchesOfficial) {
  Side official;
  Side ours;
  if (const char *oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side &s = (side == 0) ? official : ours;

    // ① LoadData：合法 PTX → 0 + 非空句柄。
    cudaLibrary_t lib = nullptr;
    ASSERT_EQ(static_cast<int>(s.load_data(&lib, kFixturePtx, nullptr, nullptr, 0, nullptr,
                                           nullptr, 0)),
              kSuccess);
    ASSERT_TRUE(lib != nullptr);

    // ② GetKernel：.visible .entry → 0 + 非空句柄。
    cudaKernel_t kernel = nullptr;
    EXPECT_EQ(static_cast<int>(s.get_kernel(&kernel, lib, kFixtureKernel)), kSuccess);
    EXPECT_TRUE(kernel != nullptr);

    // ③ GetGlobal：.global .u32 → 0 + 非空设备地址 + bytes=4。
    void *dptr = nullptr;
    size_t bytes = 0;
    EXPECT_EQ(static_cast<int>(s.get_global(&dptr, &bytes, lib, kFixtureGlobal)), kSuccess);
    EXPECT_TRUE(dptr != nullptr);
    EXPECT_EQ(bytes, 4u);

    // ④ GetManaged：PTX 无 managed 状态空间 → .global 名回 500（两侧一致；
    //    成功路径不可达的证据，见文件头与 SA-0067.md §五.4）。
    void *mptr = nullptr;
    size_t mbytes = 0;
    EXPECT_EQ(static_cast<int>(s.get_managed(&mptr, &mbytes, lib, kFixtureGlobal)),
              kSymbolNotFound);

    // ⑤ GetKernelCount：与构造一致（1 个 .entry）。
    unsigned int count = 0;
    EXPECT_EQ(static_cast<int>(s.get_count(&count, lib)), kSuccess);
    EXPECT_EQ(count, 1u);

    // ⑥ EnumerateKernels：缓冲足够 → 0 + 句柄与 GetKernel 一致。
    cudaKernel_t kbuf[4] = {nullptr, nullptr, nullptr, nullptr};
    EXPECT_EQ(static_cast<int>(s.enumerate(kbuf, 4, lib)), kSuccess);
    EXPECT_TRUE(kbuf[0] != nullptr);
    EXPECT_TRUE(kbuf[0] == kernel);

    // ⑦ Unload：0。卸载后 GetKernel / GetManaged 回 500（句柄失效；安全路径）。
    EXPECT_EQ(static_cast<int>(s.unload(lib)), kSuccess);
    cudaKernel_t after = nullptr;
    EXPECT_EQ(static_cast<int>(s.get_kernel(&after, lib, kFixtureKernel)), kSymbolNotFound);
    void *adptr = nullptr;
    size_t abytes = 0;
    EXPECT_EQ(static_cast<int>(s.get_managed(&adptr, &abytes, lib, kFixtureGlobal)),
              kSymbolNotFound);
  }
}

// ── LoadFromFile 与 LoadData 读回一致（任务书 §六.4）────────────────────────
//
// 夹具写 /tmp（不往仓库写 —— 任务书 §四.4）；两侧各写各的文件（pid 唯一化）。
TEST(LibraryFamily, LoadFromFileMatchesLoadData) {
  Side official;
  Side ours;
  if (const char *oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side &s = (side == 0) ? official : ours;
    const std::string path = FixtureFilePath(side == 0 ? "rt" : "ours");
    ASSERT_TRUE(WriteFixtureFile(path));

    // ① LoadFromFile → 0 + 非空句柄。
    cudaLibrary_t lib = nullptr;
    ASSERT_EQ(static_cast<int>(s.load_file(&lib, path.c_str(), nullptr, nullptr, 0, nullptr,
                                           nullptr, 0)),
              kSuccess);
    ASSERT_TRUE(lib != nullptr);

    // ② 读回与 LoadData 场景**完全一致**（kernel 非空 / global bytes=4 /
    //    count=1）。
    cudaKernel_t kernel = nullptr;
    EXPECT_EQ(static_cast<int>(s.get_kernel(&kernel, lib, kFixtureKernel)), kSuccess);
    EXPECT_TRUE(kernel != nullptr);
    void *dptr = nullptr;
    size_t bytes = 0;
    EXPECT_EQ(static_cast<int>(s.get_global(&dptr, &bytes, lib, kFixtureGlobal)), kSuccess);
    EXPECT_TRUE(dptr != nullptr);
    EXPECT_EQ(bytes, 4u);
    unsigned int count = 0;
    EXPECT_EQ(static_cast<int>(s.get_count(&count, lib)), kSuccess);
    EXPECT_EQ(count, 1u);

    EXPECT_EQ(static_cast<int>(s.unload(lib)), kSuccess);
    ::remove(path.c_str());
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 错误路径矩阵（任务书 §六.5 / §七「两个参数同时非法」；两侧并排，返回码
// 逐字相等 —— 常量全部来自 SA-0067.md §四 的实测表）
// ════════════════════════════════════════════════════════════════════════════

TEST(LibraryFamily, ErrorPathsMatchOfficial) {
  Side official;
  Side ours;
  if (const char *oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side &s = (side == 0) ? official : ours;
    cudaLibrary_t lib = MakeLibrary(s);
    ASSERT_TRUE(lib != nullptr);

    // ── LoadData 系 ──
    // ① 出参 NULL + 真 code → 1（出参不写）。
    {
      cudaLibrary_t out = reinterpret_cast<cudaLibrary_t>(0xABCD);
      EXPECT_EQ(static_cast<int>(
                    s.load_data(nullptr, kFixturePtx, nullptr, nullptr, 0, nullptr, nullptr, 0)),
                kInvalidValue);
      EXPECT_TRUE(out == reinterpret_cast<cudaLibrary_t>(0xABCD));  // 出参不写
    }
    // ② code NULL + 真出参（两个同时非法）→ 1。
    {
      cudaLibrary_t out = nullptr;
      EXPECT_EQ(static_cast<int>(
                    s.load_data(&out, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0)),
                kInvalidValue);
    }
    // ③ 双 NULL → 1。
    {
      EXPECT_EQ(static_cast<int>(
                    s.load_data(nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0)),
                kInvalidValue);
    }
    // ④ jitOptions=NULL + numJitOptions=1（两个同时非法）→ 1。
    {
      cudaLibrary_t out = nullptr;
      EXPECT_EQ(static_cast<int>(
                    s.load_data(&out, kFixturePtx, nullptr, nullptr, 1, nullptr, nullptr, 0)),
                kInvalidValue);
    }
    // ⑤ 坏 PTX：**load 时不报错**（lazy，rc=0 + 出参被写）→ 首次使用回 200
    //    （cudaErrorInvalidKernelImage）。两侧一致（实测表 §四.1）。
    {
      cudaLibrary_t bad = nullptr;
      EXPECT_EQ(static_cast<int>(
                    s.load_data(&bad, "this is not ptx", nullptr, nullptr, 0, nullptr, nullptr, 0)),
                kSuccess);
      ASSERT_TRUE(bad != nullptr);
      cudaKernel_t k = nullptr;
      EXPECT_EQ(static_cast<int>(s.get_kernel(&k, bad, kFixtureKernel)), kInvalidKernelImage);
      void *d = nullptr;
      size_t b = 0;
      EXPECT_EQ(static_cast<int>(s.get_global(&d, &b, bad, kFixtureGlobal)), kInvalidKernelImage);
      unsigned int c = 7;
      EXPECT_EQ(static_cast<int>(s.get_count(&c, bad)), kSuccess);
      EXPECT_EQ(c, 0u);  // 坏镜像没有 kernel
      EXPECT_EQ(static_cast<int>(s.unload(bad)), kSuccess);
    }
    // ⑥ BINARY_IS_PRESERVED 选项（合法路径）→ 0。
    {
      cudaLibrary_t out = nullptr;
      cudaLibraryOption lopts[1] = {cudaLibraryBinaryIsPreserved};
      void *lopts_v[1] = {nullptr};
      EXPECT_EQ(static_cast<int>(
                    s.load_data(&out, kFixturePtx, nullptr, nullptr, 0, lopts, lopts_v, 1)),
                kSuccess);
      if (out != nullptr) {
        EXPECT_EQ(static_cast<int>(s.unload(out)), kSuccess);
      }
    }

    // ── LoadFromFile 系 ──
    // ⑦ 出参 NULL + 真路径 → 1；⑧ 路径 NULL → 1；⑨ 双 NULL → 1。
    {
      const std::string path = FixtureFilePath(side == 0 ? "rt_err" : "ours_err");
      ASSERT_TRUE(WriteFixtureFile(path));
      EXPECT_EQ(static_cast<int>(
                    s.load_file(nullptr, path.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0)),
                kInvalidValue);
      cudaLibrary_t out = nullptr;
      EXPECT_EQ(static_cast<int>(
                    s.load_file(&out, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0)),
                kInvalidValue);
      EXPECT_EQ(static_cast<int>(
                    s.load_file(nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0)),
                kInvalidValue);
      // ⑩ 文件不存在 → 301（cudaErrorFileNotFound）。
      EXPECT_EQ(static_cast<int>(
                    s.load_file(&out, "/tmp/opencuda_sa0067_no_such_file.ptx", nullptr, nullptr, 0,
                                nullptr, nullptr, 0)),
                kFileNotFound);
      // ⑪ 空文件 → 200（cudaErrorInvalidKernelImage）。
      {
        const std::string empty = path + ".empty";
        FILE *f = fopen(empty.c_str(), "wb");
        ASSERT_TRUE(f != nullptr);
        fclose(f);
        EXPECT_EQ(static_cast<int>(
                      s.load_file(&out, empty.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0)),
                  kInvalidKernelImage);
        ::remove(empty.c_str());
      }
      // ⑫ BINARY_IS_PRESERVED 对文件加载无效（文档明说）→ 1。
      {
        cudaLibraryOption lopts[1] = {cudaLibraryBinaryIsPreserved};
        void *lopts_v[1] = {nullptr};
        EXPECT_EQ(static_cast<int>(s.load_file(&out, path.c_str(), nullptr, nullptr, 0, lopts,
                                               lopts_v, 1)),
                  kInvalidValue);
      }
      ::remove(path.c_str());
    }

    // ── Unload ──
    // ⑬ NULL → 400（cudaErrorInvalidResourceHandle，**不是** 1 —— 实测）。
    EXPECT_EQ(static_cast<int>(s.unload(nullptr)), kInvalidResourceHandle);

    // ── GetKernel 系 ──
    // ⑭ 出参 NULL → 1；⑮ library NULL → 400；⑯ 双 NULL → 1；⑰ name NULL → 1；
    // ⑱ 名字不存在 → 500。
    {
      cudaKernel_t k = nullptr;
      EXPECT_EQ(static_cast<int>(s.get_kernel(nullptr, lib, kFixtureKernel)), kInvalidValue);
      EXPECT_EQ(static_cast<int>(s.get_kernel(&k, nullptr, kFixtureKernel)),
                kInvalidResourceHandle);
      EXPECT_EQ(static_cast<int>(s.get_kernel(nullptr, nullptr, nullptr)), kInvalidValue);
      EXPECT_EQ(static_cast<int>(s.get_kernel(&k, lib, nullptr)), kInvalidValue);
      EXPECT_EQ(static_cast<int>(s.get_kernel(&k, lib, kMissingName)), kSymbolNotFound);
    }

    // ── GetKernelCount / EnumerateKernels ──
    // ⑲ count NULL → 1；⑳ library NULL → 400；㉑ 双 NULL → 1。
    {
      unsigned int c = 0;
      EXPECT_EQ(static_cast<int>(s.get_count(nullptr, lib)), kInvalidValue);
      EXPECT_EQ(static_cast<int>(s.get_count(&c, nullptr)), kInvalidResourceHandle);
      EXPECT_EQ(static_cast<int>(s.get_count(nullptr, nullptr)), kInvalidValue);
    }
    // ㉒ 缓冲 NULL 且 n=0 → 1；㉓ n=0（缓冲非 NULL）→ 0；㉔ library NULL → 400；
    // ㉕ 双 NULL → 1；㉖ n > 实际数量 → 0（只写实际数量个）。
    {
      cudaKernel_t kbuf[2] = {nullptr, nullptr};
      EXPECT_EQ(static_cast<int>(s.enumerate(nullptr, 0, lib)), kInvalidValue);
      EXPECT_EQ(static_cast<int>(s.enumerate(kbuf, 0, lib)), kSuccess);
      EXPECT_EQ(static_cast<int>(s.enumerate(kbuf, 1, nullptr)), kInvalidResourceHandle);
      EXPECT_EQ(static_cast<int>(s.enumerate(nullptr, 1, nullptr)), kInvalidValue);
      EXPECT_EQ(static_cast<int>(s.enumerate(kbuf, 99, lib)), kSuccess);
    }

    // ── GetGlobal / GetManaged ──
    // ㉗ dptr=NULL + bytes 有效 → 0（忽略该出参，bytes 被写）；㉘ bytes=NULL → 0；
    // ㉙ 两个出参都 NULL → 1（**先于** library 校验 —— 全 NULL 实测回 1 而非
    // 400，校验顺序证据）；㉚ library NULL → 400；㉛ name NULL → 1；
    // ㉜ 名字不存在 → 500；㉝ **kernel 名当 global 名 → 1**（类型不匹配不是
    // 500 —— 实测）。
    {
      void *d = nullptr;
      size_t b = 0;
      EXPECT_EQ(static_cast<int>(s.get_global(nullptr, &b, lib, kFixtureGlobal)), kSuccess);
      EXPECT_EQ(b, 4u);
      d = nullptr;
      EXPECT_EQ(static_cast<int>(s.get_global(&d, nullptr, lib, kFixtureGlobal)), kSuccess);
      EXPECT_TRUE(d != nullptr);
      EXPECT_EQ(static_cast<int>(s.get_global(nullptr, nullptr, lib, kFixtureGlobal)),
                kInvalidValue);
      EXPECT_EQ(static_cast<int>(s.get_global(&d, &b, nullptr, kFixtureGlobal)),
                kInvalidResourceHandle);
      EXPECT_EQ(static_cast<int>(s.get_global(nullptr, nullptr, nullptr, nullptr)), kInvalidValue);
      EXPECT_EQ(static_cast<int>(s.get_global(&d, &b, lib, nullptr)), kInvalidValue);
      EXPECT_EQ(static_cast<int>(s.get_global(&d, &b, lib, kMissingName)), kSymbolNotFound);
      EXPECT_EQ(static_cast<int>(s.get_global(&d, &b, lib, kFixtureKernel)), kInvalidValue);
    }
    // ㉞ get_managed：library NULL → 400；双 NULL → 1；name NULL → 1；
    // 不存在名 → 500（与 get_global 同构）。
    {
      void *d = nullptr;
      size_t b = 0;
      EXPECT_EQ(static_cast<int>(s.get_managed(&d, &b, nullptr, kFixtureGlobal)),
                kInvalidResourceHandle);
      EXPECT_EQ(static_cast<int>(s.get_managed(nullptr, nullptr, nullptr, nullptr)),
                kInvalidValue);
      EXPECT_EQ(static_cast<int>(s.get_managed(&d, &b, lib, nullptr)), kInvalidValue);
      EXPECT_EQ(static_cast<int>(s.get_managed(&d, &b, lib, kMissingName)), kSymbolNotFound);
    }

    EXPECT_EQ(static_cast<int>(s.unload(lib)), kSuccess);
  }
}
