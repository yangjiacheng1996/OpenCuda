// OpenCuda · 单元测试 · 名称级转发桩（SA-0083）
//
// 这是名称级转发桩机制的「差分测试」（任务书 §一 验证 2/3）：
//
//   * **合成官方库**：测试自己编译一个小 .so（已知实现的探针符号），
//     按改名区约定摆成 `<OPENCUDA_REAL_LIB_DIR>/libcublas.so.13.real` →
//     走**与产品完全相同**的解析链（ResolveSymbolInLibrary → 改名副本 →
//     归属自检 → 缓存）；
//   * **同一个蹦床**：测试用与生成器**同一个宏**
//     （OPENCUDA_NAMESTUB_TRAMPOLINE_X86_64，定义在 forward_namestub.h）
//     产出探针桩 → 测的就是**要发布的**那段汇编；
//   * **寄存器/栈保持**：每个探针的返回值都由**全部参数**计算得出 ——
//     蹦床若破坏了任何一个参数寄存器（rdi..r9 / xmm0-7）或栈布局
//     （>6 参数的第 7/8 个在栈上），返回值必然错；
//   * **回退值**：合成库**故意不导出**的符号 → 解析失败 → 桩必须返回
//     库约定的回退值（cublas → CUBLAS_STATUS_INTERNAL_ERROR=1），绝不伪造 0。
//
// 为什么解析部分要起**子进程**：转发层的官方库句柄是进程级单例（GetLibrary），
// 本测试二进制里别的用例可能已经用别的改名区加载过 libcublas.so.13 →
// 只有 fork+exec 出来的干净进程才能确定「解析的就是我摆的合成库」
// （同款先例：tests/unit/cudart_launch/test_cudart_launch.cc 的 7b 用例）。

#include <dlfcn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#include "forward/forward_library.h"
#include "forward/forward_namestub.h"
#include "opencuda/opencuda_forward.h"
#include "test_framework.h"

namespace {

// 子进程模式标记：父进程 fork+exec 时设置；子进程用例据此确认身份。
const char* const kChildMarkerEnv = "OPENCUDA_NAMESTUB_CHILD";
// 子进程里合成库所在目录（= 父进程摆好的改名区）。
const char* const kChildDirEnv = "OPENCUDA_NAMESTUB_CHILD_DIR";

// 改名区约定（forward_manifest.cc 的优先级 ①）：<RealLibDir>/<soname>.real。
// 这里借用 "cublas" 库标识（→ soname libcublas.so.13）作为**运输通道**：
// 机制本身与库无关（蹦床不关心名字，解析走同一张映射表），而 "cublas"
// 与产品形态一致。合成库自己的 DT_SONAME 是独立唯一名（防撞 soname 去重）。
const char* const kSyntheticRealFileName = "libcublas.so.13.real";
const char* const kSyntheticSoname = "liboc_ns_synthetic.so.13";

// 合成「官方」库的源码：每个探针的返回值都由**全部参数**算出。
const char* const kSyntheticSource = R"SRC(
// SA-0083 合成官方库：探针实现「已知」，且返回值依赖全部参数 ——
// 蹦床破坏任何参数寄存器/栈布局都会在这里暴露。
extern "C" {

// 6 个整型参数：恰好占满 rdi/rsi/rdx/rcx/r8/r9。
long opencuda_ns_probe_int6(long a, long b, long c, long d, long e, long f) {
  return a + b + c + d + e + f;
}

// 3 个 double：占 xmm0/xmm1/xmm2（浮点参数寄存器）。
double opencuda_ns_probe_fp3(double a, double b, double c) {
  return a + b + c;
}

// 8 个整型参数：前 6 个在寄存器，**第 7/8 个在调用方的栈上** ——
// 蹦床若碰了 rsp（push/pop/lea）这里必错。
long opencuda_ns_probe_stack8(long a, long b, long c, long d,
                              long e, long f, long g, long h) {
  return a + b + c + d + e + f + g + h;
}

// 混合：整型 + double + 指针 + 长度（指针透传 + 混合寄存器类）。
long opencuda_ns_probe_mixed(long i, double d, const long* p, long n) {
  long sum = i;
  for (long k = 0; k < n; ++k) {
    sum += p[k];
  }
  sum += static_cast<long>(d);
  return sum;
}

}  // extern "C"
)SRC";

// 把合成源码编译成 <dir>/libcublas.so.13.real。失败返回 false（带 stderr 输出）。
bool CompileSyntheticLibrary(const std::string& dir, std::string* out_err) {
  const std::string src_path = dir + "/synthetic_official.cc";
  const std::string out_path = dir + "/" + kSyntheticRealFileName;
  {
    std::ofstream fh(src_path, std::ios::binary);
    if (!fh) {
      *out_err = "写不出合成源码: " + src_path;
      return false;
    }
    fh << kSyntheticSource;
  }
  const std::string cmd =
      "g++ -std=c++17 -O2 -fPIC -shared -Wl,-soname," + std::string(kSyntheticSoname) +
      " -o " + out_path + " " + src_path;
  const int rc = std::system(cmd.c_str());
  if (rc != 0) {
    *out_err = "合成库编译失败（rc=" + std::to_string(rc) + "）: " + cmd;
    return false;
  }
  return true;
}

// 两个路径是否同一文件（dev/ino；与 forward_library.h 的 detail::SameFile 同语义，
// 这里独立写一份是为了让测试**不依赖**实现头里的内部细节）。
bool SameFilePath(const std::string& a, const std::string& b) {
  struct stat sa;
  struct stat sb;
  if (::stat(a.c_str(), &sa) != 0 || ::stat(b.c_str(), &sb) != 0) {
    return false;
  }
  return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 探针桩：**与生成器同一个宏**（forward_namestub.h）产出的蹦床。
// 回退值按 cublas 约定 = 1（CUBLAS_STATUS_INTERNAL_ERROR）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" {
// 声明只为「按正确原型调用蹦床」—— 蹦床本身是无签名的汇编（这正是机制要点：
// 调用方按它**以为**的签名调用，蹦床原样透传，真实现按同一签名接收）。
// 指针槽的声明与定义都由蹦床宏自带（见下方宏调用），这里不需要写。
long opencuda_ns_probe_int6(long a, long b, long c, long d, long e, long f);
double opencuda_ns_probe_fp3(double a, double b, double c);
long opencuda_ns_probe_stack8(long a, long b, long c, long d,
                              long e, long f, long g, long h);
long opencuda_ns_probe_mixed(long i, double d, const long* p, long n);
long opencuda_ns_probe_absent(void);
}

OPENCUDA_NAMESTUB_TRAMPOLINE_X86_64(opencuda_ns_probe_int6, opencuda_ns_slot_probe_int6, 1);
OPENCUDA_NAMESTUB_TRAMPOLINE_X86_64(opencuda_ns_probe_fp3, opencuda_ns_slot_probe_fp3, 1);
OPENCUDA_NAMESTUB_TRAMPOLINE_X86_64(opencuda_ns_probe_stack8, opencuda_ns_slot_probe_stack8, 1);
OPENCUDA_NAMESTUB_TRAMPOLINE_X86_64(opencuda_ns_probe_mixed, opencuda_ns_slot_probe_mixed, 1);
OPENCUDA_NAMESTUB_TRAMPOLINE_X86_64(opencuda_ns_probe_absent, opencuda_ns_slot_probe_absent, 1);

namespace {

// 子进程里跑的实体：解析 + 转发 + 回退。父进程只负责摆环境 + 断言退出码。
void RunSyntheticChecks() {
  const char* dir_c = std::getenv(kChildDirEnv);
  const std::string dir = (dir_c != nullptr) ? dir_c : "";
  const std::string synthetic_path = dir + "/" + kSyntheticRealFileName;

  // ── 1. 未解析时：桩必须走回退（槽为空），且**不崩** ───────────────────────
  EXPECT_EQ(opencuda_ns_probe_int6(1, 2, 3, 4, 5, 6), 1L);

  // ── 2. 走既有转发层解析（改名区约定 → 合成库）─────────────────────────────
  ::opencuda::forward::NameStubEntry entries[] = {
      {"cublas", "opencuda_ns_probe_int6", &opencuda_ns_slot_probe_int6},
      {"cublas", "opencuda_ns_probe_fp3", &opencuda_ns_slot_probe_fp3},
      {"cublas", "opencuda_ns_probe_stack8", &opencuda_ns_slot_probe_stack8},
      {"cublas", "opencuda_ns_probe_mixed", &opencuda_ns_slot_probe_mixed},
      // 合成库**故意不导出**它 → 解析必须失败 → 槽保持空 → 回退值。
      {"cublas", "opencuda_ns_probe_absent", &opencuda_ns_slot_probe_absent},
  };
  ::opencuda::forward::NameStubResolveAll(entries, sizeof(entries) / sizeof(entries[0]));

  // ── 3. 归属自检：解析到的地址必须属于合成库（不是本二进制、不是别的库）──
  {
    Dl_info info;
    std::memset(&info, 0, sizeof(info));
    ASSERT_TRUE(dladdr(reinterpret_cast<const void*>(opencuda_ns_slot_probe_int6), &info) != 0);
    ASSERT_TRUE(info.dli_fname != nullptr);
    EXPECT_TRUE(SameFilePath(info.dli_fname, synthetic_path));
  }

  // ── 4. 转发正确性 = 寄存器/栈保持（返回值由全部参数算出）──────────────────
  EXPECT_EQ(opencuda_ns_probe_int6(1, 2, 3, 4, 5, 6), 21L);
  EXPECT_EQ(opencuda_ns_probe_int6(-7, 0, 42, 1000, -1000, 7), 42L);
  EXPECT_TRUE(opencuda_ns_probe_fp3(1.5, 2.25, 3.0) == 6.75);
  EXPECT_TRUE(opencuda_ns_probe_fp3(-0.5, -0.25, 0.125) == -0.625);
  // 栈参数（第 7/8 个）是决定性的：rsp 被动过就错。
  EXPECT_EQ(opencuda_ns_probe_stack8(1, 2, 3, 4, 5, 6, 7, 8), 36L);
  EXPECT_EQ(opencuda_ns_probe_stack8(100000, 200000, 300000, 400000,
                                     500000, 600000, 700000, 800000),
            3600000L);
  const long buf[4] = {10, 20, 30, 40};
  EXPECT_EQ(opencuda_ns_probe_mixed(5, 0.5, buf, 4), 105L);

  // ── 5. 再调一次：解析缓存稳定（蹦床每次重读槽，槽不变）────────────────────
  EXPECT_EQ(opencuda_ns_probe_int6(1, 2, 3, 4, 5, 6), 21L);

  // ── 6. 回退值（验证 3）：合成库缺符号 → 返回 cublas 约定回退值 1，绝不 0 ──
  EXPECT_NE(opencuda_ns_probe_absent(), 0L);
  EXPECT_EQ(opencuda_ns_probe_absent(), 1L);
  EXPECT_EQ(opencuda_ns_probe_absent(), 1L);  // 重复调用稳定
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 回退值约定（纯函数，验证 3 的约定面）
// ════════════════════════════════════════════════════════════════════════════
TEST(NameStub, FallbackValues) {
  using ::opencuda::forward::NameStubFallbackForLibrary;
  // cublas / cublasLt → CUBLAS_STATUS_INTERNAL_ERROR = 1（TF 先例）。
  EXPECT_EQ(NameStubFallbackForLibrary("cublas"), 1L);
  EXPECT_EQ(NameStubFallbackForLibrary("cublasLt"), 1L);
  // cudnn → CUDNN_STATUS_NOT_INITIALIZED = 1。
  EXPECT_EQ(NameStubFallbackForLibrary("cudnn"), 1L);
  // libcudart → cudaErrorSymbolNotFound = 500（与 typed 桩的 ForwardFailure 一致）。
  EXPECT_EQ(NameStubFallbackForLibrary("libcudart"), 500L);
  // 未知库 / 空指针 → 保守非零（不伪造成功）。
  EXPECT_EQ(NameStubFallbackForLibrary("cusolver"), 1L);
  EXPECT_EQ(NameStubFallbackForLibrary(nullptr), 1L);
  // 与 gen_forwarders.py 的 _NAMESTUB_FALLBACK 同步（那份烧进蹦床指令）。
  EXPECT_EQ(static_cast<int>(NameStubFallbackForLibrary("cublas")), 1);
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 子进程实体（只在父进程 fork+exec 并设置标记环境变量时运行）
// ════════════════════════════════════════════════════════════════════════════
TEST(NameStub, SyntheticForwardingChild) {
  if (std::getenv(kChildMarkerEnv) == nullptr) {
    SKIP_TEST("仅子进程模式（由 NameStub.SyntheticForwarding 用 fork+exec 拉起）");
  }
  RunSyntheticChecks();
}

// ════════════════════════════════════════════════════════════════════════════
// 3. 父进程：摆合成库 → 起子进程 → 断言子进程里的全部检查成立
// ════════════════════════════════════════════════════════════════════════════
TEST(NameStub, SyntheticForwarding) {
  fflush(stdout);
  fflush(stderr);

  // 工具链前置：编译合成库需要 g++（构建机必然有 —— 本项目就用它构建）。
  if (std::system("command -v g++ >/dev/null 2>&1") != 0) {
    SKIP_TEST("g++ 不可用（合成库测试需要工具链）");
  }

  char tmpl[] = "/tmp/opencuda-namestub-XXXXXX";
  char* dir_c = ::mkdtemp(tmpl);
  if (dir_c == nullptr) {
    SKIP_TEST("mkdtemp 失败（/tmp 不可写？）");
  }
  const std::string dir = dir_c;

  std::string err;
  if (!CompileSyntheticLibrary(dir, &err)) {
    std::fprintf(stderr, "    %s\n", err.c_str());
    const int rm_rc = ::system(("rm -rf '" + dir + "'").c_str());
    (void)rm_rc;
    SKIP_TEST(err);
  }

  // fork + exec 本二进制：子进程拿到**干净的**转发层单例 + 指向合成库的改名区。
  const pid_t pid = ::fork();
  if (pid == 0) {
    setenv("OPENCUDA_REAL_LIB_DIR", dir.c_str(), 1);
    // manifest 指到不存在的路径：杜绝「manifest 条目把解析引到别处」。
    setenv("OPENCUDA_REAL_LIB_MANIFEST", "/nonexistent-opencuda-namestub/real_libs.manifest", 1);
    setenv(kChildMarkerEnv, "1", 1);
    setenv(kChildDirEnv, dir.c_str(), 1);
    setenv("OPENCUDA_TEST_FILTER", "NameStub.SyntheticForwardingChild", 1);
    execl("/proc/self/exe", "opencuda_unit_tests", static_cast<char*>(nullptr));
    _exit(127);  // exec 失败
  }

  ASSERT_TRUE(pid > 0);
  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);

  const int rm_rc = ::system(("rm -rf '" + dir + "'").c_str());
  (void)rm_rc;

  EXPECT_TRUE(WIFEXITED(status));
  if (!WIFEXITED(status)) {
    return;  // 子进程被信号打死 → 蹦床崩了；上面已记失败。
  }
  // 子进程退出码 0 = 子进程里的全部断言成立（解析/归属/寄存器栈保持/回退值）。
  EXPECT_EQ(WEXITSTATUS(status), 0);
}