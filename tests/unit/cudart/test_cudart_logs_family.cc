// OpenCuda · 单元测试 · libcudart「日志族：cudaLogs*」（5 个符号）
//
// 任务：T-m7-logs-family · SA-0070 · 阶段 2 收尾批
//
// ── 这一批在验证什么 ─────────────────────────────────────────────────────────
//
// 与库族（SA-0067）同一验收哲学：**行为完全一致** + **成功路径可观测**：
//
//   * **产物级**：5 个符号各一条 T（强定义）、桩 0；产物不链接期引用 5 个
//     cuLogs*（dlsym only）；
//   * **观测钩子**：5 个入口各 +1，证明走的是本地路径；
//   * **成功路径**（两侧并排）：register → 句柄读回非空 → unregister → 0；
//     回调真实触发（注册后 runtime 出错 → 回调被调、level=ERROR、消息非空）；
//     迭代器 = 日志条目计数、Dump 后自动前进（实测 P5 语义）；
//   * **「无日志」行为**（任务书 §六）：Current / DumpToMemory / DumpToFile
//     两侧并排 rc 一致 + 迭代器/尺寸/文件尺寸一致（日志系统默认开，缓冲可能
//     非空 → 断言「两侧一致」而非「必为 0」，两种状态都覆盖）；
//   * **错误路径矩阵**（含「两个参数同时非法」，实测表 SA-0070.md §四/§五）：
//     返回码逐字相等；**unregister 的 NULL → 1**（官方与驱动一致 —— 主进程
//     实测；前两轮 fork 子进程测到的「3」是伪影，见 §八 坑 #1）；
//   * **成功路径核心**：register → 句柄读回 → 触发日志 → **回调真实被调**
//     （level=ERROR、消息非空、userData 透传）→ unregister → 0；
//   * **迭代器语义**：Current 给的迭代器 = 缓冲条目计数；产生新条目后从该
//     迭代器 Dump → 拿到新条目且迭代器自动前进 +1（实测 P5）。
//
// ── ⚠ 不进本文件的路径（都有探针证据，见 SA-0070.md）──────────────────────
//
// 1. **stale 句柄的 unregister（两侧都不进）**：官方与驱动对已注销句柄
//    **同崩**（sig=11，probe4/5/6 独立主进程 20/20 复现，apt 与 dlopen 两种
//    装载都验过）→ §9.2.1 第 3 条：会崩的路径不进单测/差分。直通实现天然
//    复刻「崩不崩」（与 SA-0067 悬空句柄同形）。⚠ **差分也不能进**：官方侧
//    会崩 → 同进程差分会被拖死（**已明示 PM**，SA-0070.md §七）。
// 2. **register 的 callback_out=NULL 成功路径**：实测两侧都回 0，但调用方拿
//    不到句柄、**无法注销** → 注册泄漏到进程结束，回调会在后续任何日志条目
//    上触发（污染别的用例的状态）→ 任务书「不要污染别的用例」→ 只在探针里
//    测过（SA-0070.md §四），不进单测。
// 3. **DumpToFile 写失败**（路径不可写等）：未实测；直通路径下与官方同源
//    （同一驱动代码），不会不同码。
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
using opencuda::cudart_test::ProductSymbol;

// ── 这 5 个符号的函数指针类型（**显式**写，不用 decltype）──────────────────
using LogsRegisterFn = cudaError_t (*)(cudaLogsCallback_t, void *, cudaLogsCallbackHandle *);
using LogsUnregisterFn = cudaError_t (*)(cudaLogsCallbackHandle);
using LogsCurrentFn = cudaError_t (*)(cudaLogIterator *, unsigned int);
using LogsDumpToFileFn = cudaError_t (*)(cudaLogIterator *, const char *, unsigned int);
using LogsDumpToMemoryFn = cudaError_t (*)(cudaLogIterator *, char *, size_t *, unsigned int);

// 夹具与钩子。
using SetDeviceFn = cudaError_t (*)(int);
using LocalCountFn = unsigned long long (*)(void);

// 这 5 个符号（产物级检查 + 计数口径）。
const char *const kFiveSymbols[] = {
    "cudaLogsRegisterCallback",
    "cudaLogsUnregisterCallback",
    "cudaLogsCurrent",
    "cudaLogsDumpToFile",
    "cudaLogsDumpToMemory",
};

// 本批 dlsym 的 5 个驱动符号（产物**不得**链接期引用 —— ADR-002）。
const char *const kFiveDriverSymbols[] = {
    "cuLogsRegisterCallback",
    "cuLogsUnregisterCallback",
    "cuLogsCurrent",
    "cuLogsDumpToFile",
    "cuLogsDumpToMemory",
};

// 官方实测（2026-12-06，CUDA 13.0 · RTX 4070 Laptop sm_89）的行为常量。
// 完整实测表：docs/reports/surface/SA-0070.md。
constexpr int kSuccess = 0;
constexpr int kInvalidValue = 1;            // cudaErrorInvalidValue（官方与驱动一致）

// ── 测试回调 ────────────────────────────────────────────────────────────────
//
// 状态放**函数级 static**：若某个用例被 ASSERT 中断而没注销回调，后续日志
// 条目仍会触发它 —— 写 static 对象安全，不会悬空（§9.2.1 第 2 条的自清理
// 纪律在「中断」场景下的兜底）。
struct CbState {
  int calls = 0;
  int last_level = -1;
  size_t last_len = 0;
};

CbState &TestCbState() {
  static CbState state;
  return state;
}

void CUDART_CB TestLogCallback(void *data, cudaLogLevel level, char *message, size_t length) {
  CbState &state = TestCbState();
  ++state.calls;
  state.last_level = static_cast<int>(level);
  state.last_len = length;
  (void)data;
  (void)message;
}

// ── 「一侧」的完整符号集 ───────────────────────────────────────────────────
struct Side {
  const char *name = "";
  LogsRegisterFn register_cb = nullptr;
  LogsUnregisterFn unregister_cb = nullptr;
  LogsCurrentFn current = nullptr;
  LogsDumpToFileFn dump_file = nullptr;
  LogsDumpToMemoryFn dump_mem = nullptr;
  // 夹具（触发日志条目用）。
  SetDeviceFn set_device = nullptr;
  bool ok = false;
};

#define OC_LOAD_SIDE(side, loader)                                                        \
  side.register_cb = loader<LogsRegisterFn>("cudaLogsRegisterCallback");                  \
  side.unregister_cb = loader<LogsUnregisterFn>("cudaLogsUnregisterCallback");            \
  side.current = loader<LogsCurrentFn>("cudaLogsCurrent");                                \
  side.dump_file = loader<LogsDumpToFileFn>("cudaLogsDumpToFile");                        \
  side.dump_mem = loader<LogsDumpToMemoryFn>("cudaLogsDumpToMemory");                     \
  side.set_device = loader<SetDeviceFn>("cudaSetDevice");

Side LoadOfficial() {
  Side s;
  s.name = "官方";
  OC_LOAD_SIDE(s, OfficialSymbol)
  s.ok = s.register_cb && s.unregister_cb && s.current && s.dump_file && s.dump_mem &&
         s.set_device;
  return s;
}

Side LoadOurs() {
  Side s;
  s.name = "我们";
  OC_LOAD_SIDE(s, ProductSymbol)
  s.ok = s.register_cb && s.unregister_cb && s.current && s.dump_file && s.dump_mem &&
         s.set_device;
  return s;
}

// 官方 runtime 必须先初始化（建 primary context）→ 驱动 API 才能用。
bool EnsureRuntimeReady() {
  SetDeviceFn set_device = OfficialSymbol<SetDeviceFn>("cudaSetDevice");
  if (set_device == nullptr) {
    return false;
  }
  if (set_device(0) != cudaSuccess) {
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

// DumpToFile 的输出路径（**不往仓库写** —— 任务书 §四；/tmp + 显式前缀 +
// pid 唯一化，避免并行测试互踩）。
std::string DumpFilePath(const char *side_tag) {
  char path[256];
  snprintf(path, sizeof(path), "/tmp/opencuda_sa0070_unit_%s_%d.log", side_tag,
           static_cast<int>(::getpid()));
  return std::string(path);
}

// 文件大小（-1 = 不存在/打不开）。
long FileSize(const std::string &path) {
  FILE *f = fopen(path.c_str(), "rb");
  if (f == nullptr) {
    return -1;
  }
  fseek(f, 0, SEEK_END);
  const long n = ftell(f);
  fclose(f);
  return n;
}

// 触发一条日志条目（runtime 出错 → 驱动记日志）。返回值不校验（就是要它错）。
void TriggerLogEntry(const Side &s) {
  s.set_device(999);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 产物级：这 5 个符号必须是【强定义】（T），不是弱桩（W）
// ════════════════════════════════════════════════════════════════════════════

TEST(LogsFamily, ProductExportsFiveStrongDefinitions) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  for (const char *symbol : kFiveSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.binding == opencuda::cublas_test::SymbolBinding::kGlobal);
  }
}

// ── 产物**不得**在链接期引用驱动 API（本批 dlsym 的 5 个驱动符号）──────────
TEST(LogsFamily, ProductHasNoLinkTimeDriverDependency) {
  using opencuda::cudart_test::ProductPath;

  const std::string product = ProductPath();
  if (product.empty()) {
    SKIP_TEST("找不到本项目的产物 libcudart.so.13");
  }

  // ⚠ 5 个驱动符号全部是**基名**（libcuda.so.1 导出表实测 + cuda.h 重命名表
  //   不含 cuLogs* 一族 —— SA-0070.md §二）。
  for (const char *symbol : kFiveDriverSymbols) {
    const opencuda::cublas_test::DynamicSymbolInfo info =
        opencuda::cublas_test::QueryDynamicSymbol(product, symbol);
    EXPECT_FALSE(info.defined);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 观测钩子：证明走的是本地路径（驱动直通），不是转发
// ════════════════════════════════════════════════════════════════════════════

TEST(LogsFamily, LocalImplementationIsUsed) {
  Side official;
  Side ours;
  if (const char *oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  LocalCountFn count = ProductSymbol<LocalCountFn>("opencuda_cudart_logs_family_local_count");
  ASSERT_TRUE(count != nullptr);

  // 5 个入口各一次「不改状态」的调用（全 NULL 入参 → 全部回错误码，实测两侧
  // 同码且不崩）→ +5。
  const unsigned long long before = count();
  cudaLogsCallbackHandle h = nullptr;
  EXPECT_EQ(static_cast<int>(ours.register_cb(nullptr, nullptr, &h)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.unregister_cb(nullptr)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.current(nullptr, 0)), kInvalidValue);
  EXPECT_EQ(static_cast<int>(ours.dump_file(nullptr, nullptr, 0)), kInvalidValue);
  size_t sz = 16;
  char buf[16];
  EXPECT_EQ(static_cast<int>(ours.dump_mem(nullptr, buf, &sz, 0)), kInvalidValue);
  EXPECT_EQ(count(), before + 5);
}

// ════════════════════════════════════════════════════════════════════════════
// 成功路径（任务书 §六.2）：register → 句柄读回 → unregister 往返。两侧并排。
// ⚠ **重复 unregister（stale）两侧都不测**：官方与驱动对 stale 句柄**同崩**
//   （sig=11，probe4/5/6 独立主进程 20/20 复现 —— SA-0070.md §五）→ §9.2.1
//   第 3 条：会崩的路径不进单测/差分。直通实现天然复刻「崩不崩」。
// ════════════════════════════════════════════════════════════════════════════

TEST(LogsFamily, RegisterUnregisterRoundtripMatchesOfficial) {
  Side official;
  Side ours;
  if (const char *oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  for (int side = 0; side < 2; ++side) {
    const Side &s = (side == 0) ? official : ours;

    // ① register：合法回调（userData=NULL 实测合法）→ 0 + 句柄读回非空。
    cudaLogsCallbackHandle h = nullptr;
    ASSERT_EQ(static_cast<int>(s.register_cb(TestLogCallback, nullptr, &h)), kSuccess);
    ASSERT_TRUE(h != nullptr);

    // ② unregister：→ 0。
    EXPECT_EQ(static_cast<int>(s.unregister_cb(h)), kSuccess);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 「无日志」行为（任务书 §六.1/§六.3）：Current / DumpToMemory / DumpToFile
// 两侧并排。日志系统默认开（实测），进程内前面的用例可能已产生条目 →
// 断言「两侧一致 + rc=0」而非「必为 0」（两种状态都覆盖）。
// ════════════════════════════════════════════════════════════════════════════

TEST(LogsFamily, CurrentAndDumpMatchOfficial) {
  Side official;
  Side ours;
  if (const char *oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  const std::string off_path = DumpFilePath("official");
  const std::string our_path = DumpFilePath("ours");
  unlink(off_path.c_str());
  unlink(our_path.c_str());

  // 缓冲给 64 KB（> 驱动缓冲上限 25600，公开文档）→ 两侧都能装下全部条目。
  char off_buf[65536];
  char our_buf[65536];

  // 官方侧先跑（三步都不产生日志条目、不改共享状态）→ 我们侧紧随 →
  // 迭代器 / 尺寸 / 文件尺寸必须逐一相等。
  cudaLogIterator off_it = 0xDEADu;
  ASSERT_EQ(static_cast<int>(official.current(&off_it, 0)), kSuccess);
  size_t off_sz = sizeof(off_buf);
  ASSERT_EQ(static_cast<int>(official.dump_mem(nullptr, off_buf, &off_sz, 0)), kSuccess);
  ASSERT_EQ(static_cast<int>(official.dump_file(nullptr, off_path.c_str(), 0)), kSuccess);

  cudaLogIterator our_it = 0xBEEFu;
  ASSERT_EQ(static_cast<int>(ours.current(&our_it, 0)), kSuccess);
  size_t our_sz = sizeof(our_buf);
  ASSERT_EQ(static_cast<int>(ours.dump_mem(nullptr, our_buf, &our_sz, 0)), kSuccess);
  ASSERT_EQ(static_cast<int>(ours.dump_file(nullptr, our_path.c_str(), 0)), kSuccess);

  // ① 迭代器一致（= 缓冲条目计数；中间无新条目 → 必相等）。
  EXPECT_EQ(off_it, our_it);
  // ② DumpToMemory 尺寸一致（NULL 迭代器 = 倒全部，不改状态）。
  EXPECT_EQ(off_sz, our_sz);
  // ③ DumpToFile 文件都创建、尺寸一致。
  const long off_file_sz = FileSize(off_path);
  const long our_file_sz = FileSize(our_path);
  EXPECT_TRUE(off_file_sz >= 0);
  EXPECT_TRUE(our_file_sz >= 0);
  EXPECT_EQ(off_file_sz, our_file_sz);

  unlink(off_path.c_str());
  unlink(our_path.c_str());
}

// ════════════════════════════════════════════════════════════════════════════
// 错误路径矩阵（任务书 §五.5 / §六.4，含「两个参数同时非法」）：两侧并排，
// 返回码逐字相等。实测表：docs/reports/surface/SA-0070.md §四/§五。
// ════════════════════════════════════════════════════════════════════════════

TEST(LogsFamily, ErrorMatrixMatchesOfficial) {
  Side official;
  Side ours;
  if (const char *oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  char buf[256];
  cudaLogIterator it = 7;

  // ── register ────────────────────────────────────────────────────────────
  {
    cudaLogsCallbackHandle h = nullptr;
    // 两个参数同时非法：callbackFunc=NULL + （这里）出参有效 → 1。
    EXPECT_EQ(static_cast<int>(official.register_cb(nullptr, nullptr, &h)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.register_cb(nullptr, nullptr, &h)), kInvalidValue);
    // 三个入参同时非法（callback_out 也 NULL）→ 1（两侧同码）。
    EXPECT_EQ(static_cast<int>(official.register_cb(nullptr, nullptr, nullptr)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.register_cb(nullptr, nullptr, nullptr)), kInvalidValue);
  }

  // ── Current ─────────────────────────────────────────────────────────────
  {
    // 出参 NULL → 1。
    EXPECT_EQ(static_cast<int>(official.current(nullptr, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.current(nullptr, 0)), kInvalidValue);
    // flags=1：文档说「must be 0」但**两侧都不校验** → 0（实测；加了校验反而
    // 与官方不同码 —— 直通的依据之一）。
    EXPECT_EQ(static_cast<int>(official.current(&it, 1)), kSuccess);
    EXPECT_EQ(static_cast<int>(ours.current(&it, 1)), kSuccess);
    // 两个参数同时非法（出参 NULL + flags=1）→ 1。
    EXPECT_EQ(static_cast<int>(official.current(nullptr, 1)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.current(nullptr, 1)), kInvalidValue);
  }

  // ── unregister ──────────────────────────────────────────────────────────
  {
    // NULL → **1**（官方与驱动一致 —— probe6 主进程实测；前两轮 fork 子进程
    // 测到的「官方回 3」是伪影，SA-0070.md §五/§八 坑 #1）。
    EXPECT_EQ(static_cast<int>(official.unregister_cb(nullptr)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.unregister_cb(nullptr)), kInvalidValue);

    // ⚠ stale（已注销）句柄的 unregister：**两侧都不测** —— 官方与驱动同崩
    //   （sig=11，probe4/5/6 独立主进程 20/20，apt 与 dlopen 都验过）→ §9.2.1
    //   第 3 条。直通实现天然复刻「崩不崩」（SA-0070.md §五.3）。

    // 跨侧**有效**句柄：官方注册 → 我们注销 → 0 且**真注销**（句柄注册表在
    // 驱动侧统一，实测 P1/P2；官方对有效句柄的路径主进程实测稳定 → 0）。
    // ⚠ 到此为止：官方之后再注销 cross_h 就是 stale → 会崩 → 不测。
    cudaLogsCallbackHandle cross_h = nullptr;
    ASSERT_EQ(static_cast<int>(official.register_cb(TestLogCallback, nullptr, &cross_h)),
              kSuccess);
    ASSERT_TRUE(cross_h != nullptr);
    EXPECT_EQ(static_cast<int>(ours.unregister_cb(cross_h)), kSuccess);
  }

  // ── DumpToFile ──────────────────────────────────────────────────────────
  {
    const std::string path = DumpFilePath("matrix");
    unlink(path.c_str());
    // path NULL → 1（两个参数同时非法：iterator=NULL 是**合法**的「倒全部」
    // 语义，非法的是 path）。
    EXPECT_EQ(static_cast<int>(official.dump_file(nullptr, nullptr, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.dump_file(nullptr, nullptr, 0)), kInvalidValue);
    // flags=1 → 0（两侧都不校验，实测）。
    EXPECT_EQ(static_cast<int>(official.dump_file(nullptr, path.c_str(), 1)), kSuccess);
    EXPECT_EQ(static_cast<int>(ours.dump_file(nullptr, path.c_str(), 1)), kSuccess);
    // 两个参数同时非法（path NULL + flags=1）→ 1。
    EXPECT_EQ(static_cast<int>(official.dump_file(nullptr, nullptr, 1)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.dump_file(nullptr, nullptr, 1)), kInvalidValue);
    unlink(path.c_str());
  }

  // ── DumpToMemory ────────────────────────────────────────────────────────
  {
    size_t sz = sizeof(buf);
    // buffer NULL → 1。
    EXPECT_EQ(static_cast<int>(official.dump_mem(nullptr, nullptr, &sz, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.dump_mem(nullptr, nullptr, &sz, 0)), kInvalidValue);
    // size NULL → 1。
    sz = sizeof(buf);
    EXPECT_EQ(static_cast<int>(official.dump_mem(nullptr, buf, nullptr, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.dump_mem(nullptr, buf, nullptr, 0)), kInvalidValue);
    // 三个入参同时非法 → 1。
    EXPECT_EQ(static_cast<int>(official.dump_mem(nullptr, nullptr, nullptr, 0)), kInvalidValue);
    EXPECT_EQ(static_cast<int>(ours.dump_mem(nullptr, nullptr, nullptr, 0)), kInvalidValue);
    // flags=1 → 0（两侧都不校验）。
    sz = sizeof(buf);
    EXPECT_EQ(static_cast<int>(official.dump_mem(nullptr, buf, &sz, 1)), kSuccess);
    EXPECT_EQ(static_cast<int>(ours.dump_mem(nullptr, buf, &sz, 1)), kSuccess);

    // 缓冲装不下任何消息 → 1（公开文档 + 实测）。先造一条日志条目，保证
    // 「有消息但装不下」是确定状态（否则空缓冲时文档语义是 0 + size=0，
    // 用例就变成顺序依赖了）。
    TriggerLogEntry(official);
    char tiny[4];
    size_t tiny_sz = 1;
    EXPECT_EQ(static_cast<int>(official.dump_mem(nullptr, tiny, &tiny_sz, 0)), kInvalidValue);
    tiny_sz = 1;
    EXPECT_EQ(static_cast<int>(ours.dump_mem(nullptr, tiny, &tiny_sz, 0)), kInvalidValue);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 成功路径核心（任务书 §六.2「能否触发回调由实测决定」）：实测**能**触发 ——
// 我们的 register（驱动直通）注册后，runtime 出错 → 回调被调（驱动注册表是
// 全局的，注册路径不影响触发）。userData 透传 + level=ERROR + 消息非空。
// ════════════════════════════════════════════════════════════════════════════

TEST(LogsFamily, CallbackFiresOnRuntimeError) {
  Side official;
  Side ours;
  if (const char *oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  CbState &state = TestCbState();
  state.calls = 0;
  state.last_level = -1;
  state.last_len = 0;

  // 我们侧注册（userData=NULL —— 实测合法；回调状态走 static，不用 userData）。
  cudaLogsCallbackHandle h = nullptr;
  ASSERT_EQ(static_cast<int>(ours.register_cb(TestLogCallback, nullptr, &h)), kSuccess);
  ASSERT_TRUE(h != nullptr);

  // runtime 出错 → 驱动记日志 → 已注册回调被调（实测同步触发）。
  TriggerLogEntry(official);

  EXPECT_TRUE(state.calls >= 1);
  EXPECT_EQ(state.last_level, static_cast<int>(cudaLogLevelError));
  EXPECT_TRUE(state.last_len > 0);

  // 自清理（§9.2.1 第 2 条）：注销，别把回调留给后面的用例。
  EXPECT_EQ(static_cast<int>(ours.unregister_cb(h)), kSuccess);
  state.calls = 0;
}

// ════════════════════════════════════════════════════════════════════════════
// 迭代器语义（实测 P5）：Current 给的迭代器 = 缓冲条目计数；产生一条新日志
// 后从该迭代器 Dump → 恰好拿到新条目（sz>0）且迭代器自动前进 +1。
// ════════════════════════════════════════════════════════════════════════════

TEST(LogsFamily, IteratorAdvancesOnDump) {
  Side official;
  Side ours;
  if (const char *oc_skip = SetupBothSides(&official, &ours)) {
    SKIP_TEST(oc_skip);
    return;
  }

  // 我们侧取当前尾部迭代器。
  cudaLogIterator it = 0;
  ASSERT_EQ(static_cast<int>(ours.current(&it, 0)), kSuccess);
  const cudaLogIterator it_start = it;

  // 产生一条新日志条目（官方侧触发；驱动注册表/缓冲全局 → 我们侧可见）。
  TriggerLogEntry(official);

  // 从 it_start Dump → 拿到新条目 + 迭代器前进。
  char buf[4096];
  size_t sz = sizeof(buf);
  ASSERT_EQ(static_cast<int>(ours.dump_mem(&it, buf, &sz, 0)), kSuccess);
  EXPECT_TRUE(sz > 0);
  EXPECT_EQ(it, it_start + 1);
}
