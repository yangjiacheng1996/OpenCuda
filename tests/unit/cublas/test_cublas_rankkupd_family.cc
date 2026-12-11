// OpenCuda · 单元测试 · rank-k update 族（SA-0121）
//
// 任务：T-cublas-v1-l2-rankk-update · SA-0121（阶段 1 批次 2/3：ger/gerc/geru/
// syr/syr2/hpr/hpr2 50 符号）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   50 个 W 符号加强定义（ger 6 / gerc 6 / geru 6 / syr 10 / syr2 10 / hpr 6 /
//   hpr2 6；本地 = 新内核 update_rankk_kernel.cu，16 入口；元素级无归约）：
//   → 数值：**实数族（S/D）逐位断言**（FMA 结构探针钉死：ger = fma(alpha*x,y,A) /
//     syr = fma(alpha,x*x,A) / syr2 = 嵌套 fma —— 100% 命中）+ fp64 参考容差双保险；
//     **复数族（C/Z）容差**（SA-0118 坑#2）：fp32 输出 rtol=1e-5 / fp64 输出 1e-10；
//     产物 vs CPU 参考 + 产物 vs 官方 + 跨运行逐位自洽 + 钩子 Δ。
//   → hpr/hpr2：packed 布局（LAPACK 公式，脉冲探针 + 文档双锚定）+ **对角虚部 → 0
//     精确断言** + hpr2 conj(alpha) 第二项。
//   → v1（16 符号）：**不调官方 v1**（毒化共享堆）→ CPU 参照；**v1 geru = ger
//     语义（无共轭）** —— v1 legacy 怪癖（探针钉死）的关键断言。
//   → 状态机：alpha==0 → A/AP 完全不动；产物 observable == 官方（逐字节）。
//   → 退化路由：n0/incx2/incx0/uplo7/uplofull/neg/lda_small → rc 一致 + 计数 + local 0。
//   → NULL handle：五族 rc=1；DEVICE 模式：设备标量（坑#2）→ 转发 + 恢复 + sanity；
//     别名 x==A/x==AP → 转发 + alias 计数。
//   → binding：50 符号 STB_GLOBAL + defined；reset 全清零；11 条枚举钉死。
//
// ── 排除出共享套件（§9.2.1#3 + 红线 D；探针证据 ~/sa0121/out/）────────────────
//   * 官方 v1（毒化共享堆；v1 用 CPU 参照）；
//   * **NULL 数据指针**（官方 rc=0 但毒化后续 cublasCreate —— SA-0120 坑#3 同款，
//     poison_nulldata 五族探针实证；绝不进共享套件）；
//   * inc≠1 的 A 值（stride 正确性未单独钉；只断言 rc + 计数）；
//   * 别名的 A 值（只断言 rc + 计数）。
//
// ── 硬规矩（§9.2.1 + 十一坑）──────────────────────────────────────────────────
//   计数用差值；DEVICE 跑完恢复 HOST；官方与产物独立 A 缓冲（in-place）；
//   BLAS 向量永远设备缓冲（坑#9）；DEVICE 标量永远设备缓冲（坑#2）；
//   读回 ≤ 分配宽度（坑#3）；测试用本批符号（坑#4）；参考拷贝在 Gen 后（坑#7）；
//   dlsym = 真符号名（坑#8）；packed = 探针 + 文档双锚定（坑#10/#11）。

#include <cublas_api.h>
#include <cuda.h>

#include <dlfcn.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "common/common_path.h"
#include "cublaslt/cublas_test_support.h"
#include "kernels/cuda_driver_test_support.h"
#include "libcudart/cublas/cublas_rankkupd_stats.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::kCublasSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::cublas_test::OpenRenamedCopy;
using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::SymbolBinding;
using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;

constexpr int kRuReasonCount = opencuda::cublas::kRankUpdRejectReasonCount;
using opencuda::cublas::kRankUpdRejectNullHandle;
using opencuda::cublas::kRankUpdRejectNullPointer;
using opencuda::cublas::kRankUpdRejectUploInvalid;
using opencuda::cublas::kRankUpdRejectShapeNonPositive;
using opencuda::cublas::kRankUpdRejectIncNotOne;
using opencuda::cublas::kRankUpdRejectLeadingDim;
using opencuda::cublas::kRankUpdRejectDimTooLarge;
using opencuda::cublas::kRankUpdRejectAlias;
using opencuda::cublas::kRankUpdRejectDeviceMode;
using opencuda::cublas::kRankUpdRejectStream;
using opencuda::cublas::kRankUpdRejectDriverLaunch;

// ── 产物 / 官方裸符号 ─────────────────────────────────────────────────────────
std::string ExecutableDir() {
  char buffer[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
  if (n <= 0) return std::string();
  buffer[n] = '\0';
  const std::string path(buffer);
  const size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) return std::string();
  return path.substr(0, slash);
}
std::string ProductPath() {
  const std::string dir = ExecutableDir();
  return dir.empty() ? std::string() : dir + "/libcublas.so.13";
}
void* ProductHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    const std::string path = ProductPath();
    if (!path.empty() && opencuda::common::FileExists(path))
      handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}
void* ProdSym(const char* name) {
  void* h = ProductHandle();
  return h ? dlsym(h, name) : nullptr;
}
void* OffSym(const char* name) {
  void* h = OpenRenamedCopy(kCublasSoname);
  return h ? dlsym(h, name) : nullptr;
}

using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);
using SetPointerModeFn = decltype(&::cublasSetPointerMode_v2);
CreateFn OffCreate() { return OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2"); }
DestroyFn OffDestroy() { return OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2"); }
SetPointerModeFn OffSetPointerMode() {
  return OfficialSymbol<SetPointerModeFn>(kCublasSoname, "cublasSetPointerMode_v2");
}

cublasHandle_t NewOfficialHandle(std::string* err) {
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS || h == nullptr) {
    *err = "cublasCreate 失败";
    return nullptr;
  }
  return h;
}

// ── 钩子 + 快照 ───────────────────────────────────────────────────────────────
using CountFn = unsigned long long (*)(int);
using TotalFn = unsigned long long (*)(void);
using ResetFn = void (*)(void);

struct RuHooks {
  CountFn reject = nullptr;
  TotalFn local = nullptr, ger = nullptr, gerc = nullptr, geru = nullptr;
  TotalFn syr = nullptr, syr2 = nullptr, hpr = nullptr, hpr2 = nullptr;
  TotalFn s = nullptr, d = nullptr, c = nullptr, z = nullptr;
  ResetFn reset = nullptr;
};
struct RuSnapshot {
  std::vector<unsigned long long> reject;
  unsigned long long local = 0, ger = 0, gerc = 0, geru = 0;
  unsigned long long syr = 0, syr2 = 0, hpr = 0, hpr2 = 0;
  unsigned long long s = 0, d = 0, c = 0, z = 0;
};

bool ResolveRuHooks(RuHooks* hooks, std::string* err) {
  void* h = ProductHandle();
  if (h == nullptr) {
    *err = "产物 libcublas.so.13 未就绪";
    return false;
  }
  // SA-0123（PM 裁决 A，2026-12-11）：缺官方改名副本时，本文件经
  // NewOfficialHandle/OffSym 取到的官方函数指针为 null，未判空即调用 →
  // core dump（场景 A 全量在 GerTolerance 处 SIGSEGV）。照
  // test_cublas_gemm_batched_family.cc:464 GpuPrerequisites 既有模式补官方
  // 符号判空（OffCreate/OffDestroy 双判，同时覆盖 line 496 的 OffDestroy()(h)
  // 隐患）；err 文案与 cudnn 侧 kNotReadySkipReason 一致（含两条补救路径）。
  if (OffCreate() == nullptr || OffDestroy() == nullptr) {
    *err = "cuBLAS 的改名副本未准备（补救：① 先跑 tools/forward/prepare_real_libs.py "
           "准备改名副本；② 或 export OPENCUDA_REAL_LIB_DIR=<含改名副本的目录>）";
    return false;
  }
  hooks->reject = reinterpret_cast<CountFn>(dlsym(h, "opencuda_cublas_rankkupd_reject_count"));
  hooks->local = reinterpret_cast<TotalFn>(dlsym(h, "opencuda_cublas_rankkupd_local_count"));
  hooks->ger = reinterpret_cast<TotalFn>(dlsym(h, "opencuda_cublas_rankkupd_ger_local_count"));
  hooks->gerc = reinterpret_cast<TotalFn>(dlsym(h, "opencuda_cublas_rankkupd_gerc_local_count"));
  hooks->geru = reinterpret_cast<TotalFn>(dlsym(h, "opencuda_cublas_rankkupd_geru_local_count"));
  hooks->syr = reinterpret_cast<TotalFn>(dlsym(h, "opencuda_cublas_rankkupd_syr_local_count"));
  hooks->syr2 = reinterpret_cast<TotalFn>(dlsym(h, "opencuda_cublas_rankkupd_syr2_local_count"));
  hooks->hpr = reinterpret_cast<TotalFn>(dlsym(h, "opencuda_cublas_rankkupd_hpr_local_count"));
  hooks->hpr2 = reinterpret_cast<TotalFn>(dlsym(h, "opencuda_cublas_rankkupd_hpr2_local_count"));
  hooks->s = reinterpret_cast<TotalFn>(dlsym(h, "opencuda_cublas_rankkupd_s_local_count"));
  hooks->d = reinterpret_cast<TotalFn>(dlsym(h, "opencuda_cublas_rankkupd_d_local_count"));
  hooks->c = reinterpret_cast<TotalFn>(dlsym(h, "opencuda_cublas_rankkupd_c_local_count"));
  hooks->z = reinterpret_cast<TotalFn>(dlsym(h, "opencuda_cublas_rankkupd_z_local_count"));
  hooks->reset = reinterpret_cast<ResetFn>(dlsym(h, "opencuda_cublas_rankkupd_admit_reset_stats"));
  if (!hooks->reject || !hooks->local || !hooks->reset) {
    *err = "rankkupd 钩子缺失";
    return false;
  }
  if (!EnsureCurrentContext()) {
    *err = "建不出 CUDA 上下文";
    return false;
  }
  return true;
}

RuSnapshot TakeRuSnapshot(const RuHooks& hooks) {
  RuSnapshot snap;
  snap.reject.assign(static_cast<size_t>(kRuReasonCount), 0);
  for (int i = 0; i < kRuReasonCount; ++i) snap.reject[static_cast<size_t>(i)] = hooks.reject(i);
  snap.local = hooks.local();
  snap.ger = hooks.ger ? hooks.ger() : 0;
  snap.gerc = hooks.gerc ? hooks.gerc() : 0;
  snap.geru = hooks.geru ? hooks.geru() : 0;
  snap.syr = hooks.syr ? hooks.syr() : 0;
  snap.syr2 = hooks.syr2 ? hooks.syr2() : 0;
  snap.hpr = hooks.hpr ? hooks.hpr() : 0;
  snap.hpr2 = hooks.hpr2 ? hooks.hpr2() : 0;
  snap.s = hooks.s ? hooks.s() : 0;
  snap.d = hooks.d ? hooks.d() : 0;
  snap.c = hooks.c ? hooks.c() : 0;
  snap.z = hooks.z ? hooks.z() : 0;
  return snap;
}

// ── 设备缓冲 RAII（Get 拒绝超量读回 —— 坑#3）────────────────────────────────────
struct DevBuf {
  CUdeviceptr ptr = 0;
  size_t bytes = 0;
  bool Put(const void* host, size_t n) {
    Free();
    const DriverApi& api = GetDriver();
    if (api.mem_alloc_v2(&ptr, n) != CUDA_SUCCESS) return false;
    bytes = n;
    return api.memcpy_htod_v2(ptr, host, n) == CUDA_SUCCESS;
  }
  bool Get(void* host, size_t n) const {
    return n <= bytes && GetDriver().memcpy_dtoh_v2(host, ptr, n) == CUDA_SUCCESS;
  }
  void Free() {
    if (ptr) {
      GetDriver().mem_free_v2(ptr);
      ptr = 0;
    }
    bytes = 0;
  }
  ~DevBuf() { Free(); }
};

void SyncDefault() { GetDriver().stream_synchronize(nullptr); }

inline const void* DPc(CUdeviceptr p) {
  return reinterpret_cast<const void*>(static_cast<uintptr_t>(p));
}
inline void* DPw(CUdeviceptr p) { return reinterpret_cast<void*>(static_cast<uintptr_t>(p)); }

// ── 类型工具（type：0=S 1=D 2=C 3=Z）───────────────────────────────────────────
size_t ElemBytes(int type) {
  switch (type) {
    case 0: return 4;
    case 1: return 8;
    case 2: return 8;
    default: return 16;
  }
}
bool IsFp64Type(int type) { return type == 1 || type == 3; }
bool IsCplxType(int type) { return type >= 2; }
double RtolForType(int type) { return IsFp64Type(type) ? 1e-10 : 1e-5; }

struct Lcg {
  uint64_t s;
  explicit Lcg(uint64_t seed) : s(seed ? seed : 1) {}
  uint64_t Next() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return (s >> 11) | 1;
  }
};

float GenF32(Lcg* rng) {
  const uint64_t v = rng->Next();
  const uint32_t sign = static_cast<uint32_t>(v >> 63) << 31;
  const uint32_t expo = 100u + static_cast<uint32_t>((v >> 3) % 55u);
  const uint32_t mant = static_cast<uint32_t>((v >> 8) & 0x7FFFFFu);
  float f;
  const uint32_t bits = sign | (expo << 23) | mant;
  std::memcpy(&f, &bits, 4);
  return f;
}
double GenF64(Lcg* rng) {
  const uint64_t v = rng->Next();
  const uint64_t sign = (v >> 63) << 63;
  const uint64_t expo = 950ull + ((v >> 3) % 150ull);
  const uint64_t mant = v & 0xfffffffffffffull;
  double d;
  const uint64_t bits = sign | (expo << 52) | mant;
  std::memcpy(&d, &bits, 8);
  return d;
}

void FillElem(void* dst, int type, Lcg* rng) {
  if (type == 0) {
    float f = GenF32(rng);
    std::memcpy(dst, &f, 4);
  } else if (type == 1) {
    double d = GenF64(rng);
    std::memcpy(dst, &d, 8);
  } else if (type == 2) {
    float a = GenF32(rng), b = GenF32(rng);
    std::memcpy(dst, &a, 4);
    std::memcpy(static_cast<unsigned char*>(dst) + 4, &b, 4);
  } else {
    double a = GenF64(rng), b = GenF64(rng);
    std::memcpy(dst, &a, 8);
    std::memcpy(static_cast<unsigned char*>(dst) + 8, &b, 8);
  }
}

float ReadF32(const void* p) {
  float f;
  std::memcpy(&f, p, 4);
  return f;
}
double ReadF64(const void* p) {
  double d;
  std::memcpy(&d, p, 8);
  return d;
}
void ReadC32(const void* p, float* x, float* y) {
  std::memcpy(x, p, 4);
  std::memcpy(y, static_cast<const unsigned char*>(p) + 4, 4);
}
void ReadC64(const void* p, double* x, double* y) {
  std::memcpy(x, p, 8);
  std::memcpy(y, static_cast<const unsigned char*>(p) + 8, 8);
}
void WriteC32(void* p, float x, float y) {
  std::memcpy(p, &x, 4);
  std::memcpy(static_cast<unsigned char*>(p) + 4, &y, 4);
}
void WriteC64(void* p, double x, double y) {
  std::memcpy(p, &x, 8);
  std::memcpy(static_cast<unsigned char*>(p) + 8, &y, 8);
}

// 统一读取：把 type（0=S 1=D 2=C 3=Z）的一个元素读成 double re/im（参考计算用；
// 消除 ReadC32/ReadC64 的 float*/double* 出参错配类错误）。
void ReadElemD(int type, const void* p, double* re, double* im) {
  *im = 0.0;
  if (type == 0) {
    *re = ReadF32(p);
  } else if (type == 1) {
    *re = ReadF64(p);
  } else if (type == 2) {
    float a, b;
    ReadC32(p, &a, &b);
    *re = a;
    *im = b;
  } else {
    ReadC64(p, re, im);
  }
}

int PackedSlot(int i, int j, int n, int uplo) {
  if (uplo == 0) return i + j * (2 * n - j - 1) / 2;  // lower i>=j
  return j * (j + 1) / 2 + i;                          // upper i<=j
}

const char* const kAll50[50] = {
    "cublasSger",         "cublasSger_v2",        "cublasSger_v2_64",
    "cublasDger",         "cublasDger_v2",        "cublasDger_v2_64",
    "cublasCgerc",        "cublasCgerc_v2",       "cublasCgerc_v2_64",
    "cublasZgerc",        "cublasZgerc_v2",       "cublasZgerc_v2_64",
    "cublasCgeru",        "cublasCgeru_v2",       "cublasCgeru_v2_64",
    "cublasZgeru",        "cublasZgeru_v2",       "cublasZgeru_v2_64",
    "cublasSsyr",         "cublasSsyr_v2",        "cublasSsyr_v2_64",
    "cublasDsyr",         "cublasDsyr_v2",        "cublasDsyr_v2_64",
    "cublasCsyr_v2",      "cublasCsyr_v2_64",     "cublasZsyr_v2",
    "cublasZsyr_v2_64",   "cublasSsyr2",          "cublasSsyr2_v2",
    "cublasSsyr2_v2_64",  "cublasDsyr2",          "cublasDsyr2_v2",
    "cublasDsyr2_v2_64",  "cublasCsyr2_v2",       "cublasCsyr2_v2_64",
    "cublasZsyr2_v2",     "cublasZsyr2_v2_64",    "cublasChpr",
    "cublasChpr_v2",      "cublasChpr_v2_64",     "cublasZhpr",
    "cublasZhpr_v2",      "cublasZhpr_v2_64",     "cublasChpr2",
    "cublasChpr2_v2",     "cublasChpr2_v2_64",    "cublasZhpr2",
    "cublasZhpr2_v2",     "cublasZhpr2_v2_64",
};

// ── 通用比较（实数：vs 官方逐位 + vs fp64 参考容差；复数：双容差）──────────────
// gp/go = 产物/官方读回（m*n*es 字节，列主序 lda 跨度已压实为 m）；
// ref_re/ref_im = fp64 参考（长度 m*n / 复数 2*m*n）。
bool CompareOut(int type, const unsigned char* gp, const unsigned char* go,
                const std::vector<double>& ref_re, const std::vector<double>& ref_im, int m,
                int n, bool bitwise_vs_official, std::string* err, const char* tag) {
  const size_t es = ElemBytes(type);
  const double rtol = RtolForType(type);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < m; ++i) {
      const size_t off = (size_t)(i + j * m) * es;
      const size_t roff = (size_t)i + (size_t)j * m;
      double g_re, g_im = 0.0;
      ReadElemD(type, &gp[off], &g_re, &g_im);
      const double r_re = ref_re[roff];
      const double r_im = IsCplxType(type) ? ref_im[roff] : 0.0;
      const double scale = std::fmax(1.0, std::fabs(r_re) + std::fabs(r_im));
      if (!(std::fabs(g_re - r_re) + std::fabs(g_im - r_im) <= rtol * scale)) {
        *err = std::string(tag) + ": vs fp64 参考超容差 (" + std::to_string(i) + "," +
               std::to_string(j) + ")";
        return false;
      }
      if (bitwise_vs_official) {
        if (std::memcmp(&gp[off], &go[off], es) != 0) {
          *err = std::string(tag) + ": 实数 vs 官方非逐位 (" + std::to_string(i) + "," +
                 std::to_string(j) + ")";
          return false;
        }
      } else {
        double o_re, o_im = 0.0;
        ReadElemD(type, &go[off], &o_re, &o_im);
        const double oscale = std::fmax(1.0, std::fabs(o_re) + std::fabs(o_im));
        if (!(std::fabs(g_re - o_re) + std::fabs(g_im - o_im) <= rtol * oscale)) {
          *err = std::string(tag) + ": 复数 vs 官方超容差 (" + std::to_string(i) + "," +
                 std::to_string(j) + ")";
          return false;
        }
      }
    }
  }
  return true;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// ger 族数值 runner（S/D 逐位 + fp64 参考；C/Z 容差；钩子 Δ）
// ════════════════════════════════════════════════════════════════════════════
namespace {

// variant：0=plain 1=gerc(conj y) 2=geru（**无共轭 = plain** —— 探针 sem_ger
// 钉死：官方 v1/v2 geru 的 noconj 解释 err≈0）。符号名按 type/variant/use64 选择。
std::string GerSymbolName(int type, int variant, bool use64) {
  if (type == 0) return use64 ? "cublasSger_v2_64" : "cublasSger_v2";
  if (type == 1) return use64 ? "cublasDger_v2_64" : "cublasDger_v2";
  std::string base = (type == 2) ? (variant == 1 ? "cublasCgerc" : "cublasCgeru")
                                 : (variant == 1 ? "cublasZgerc" : "cublasZgeru");
  base += use64 ? "_v2_64" : "_v2";
  return base;
}

bool RunGerNumerical(int type, int variant, bool use64, const char* tag, RuHooks* hooks,
                     std::string* err) {
  const int m = 5, n = 4, lda = m;
  const size_t es = ElemBytes(type);
  Lcg rng(static_cast<uint64_t>(type) * 977u + static_cast<uint64_t>(variant) * 131u +
          (use64 ? 7u : 3u));
  std::vector<unsigned char> xh((size_t)(m + 2) * es), yh((size_t)(n + 2) * es);
  std::vector<unsigned char> Ah((size_t)m * n * es), alphah(es);
  for (size_t i = 0; i < (size_t)(m + 2); ++i) FillElem(xh.data() + i * es, type, &rng);
  for (size_t j = 0; j < (size_t)(n + 2); ++j) FillElem(yh.data() + j * es, type, &rng);
  for (size_t k = 0; k < (size_t)m * n; ++k) FillElem(Ah.data() + k * es, type, &rng);
  FillElem(alphah.data(), type, &rng);

  DevBuf xb, yb, ap, ao, ap2;
  if (!xb.Put(xh.data(), xh.size()) || !yb.Put(yh.data(), yh.size()) ||
      !ap.Put(Ah.data(), Ah.size()) || !ao.Put(Ah.data(), Ah.size()) ||
      !ap2.Put(Ah.data(), Ah.size())) {
    *err = std::string(tag) + ": 设备缓冲分配失败";
    return false;
  }
  cublasHandle_t h = NewOfficialHandle(err);
  if (!h) return false;

  const RuSnapshot before = TakeRuSnapshot(*hooks);
  const std::string name = GerSymbolName(type, variant, use64);
  cublasStatus_t rc_p = CUBLAS_STATUS_SUCCESS;
  cublasStatus_t rc_o = CUBLAS_STATUS_SUCCESS;
  // 统一调用 lambda（产物 / 官方 / 重跑共用签名形态）
  auto call = [&](void* sym, CUdeviceptr a_dst, cublasStatus_t* rc) {
    if (type == 0) {
      using Fn = decltype(&::cublasSger_v2);
      auto f = reinterpret_cast<Fn>(sym);
      *rc = use64
          ? reinterpret_cast<decltype(&::cublasSger_v2_64)>(sym)(
          h, m, n, reinterpret_cast<const float*>(alphah.data()),
          static_cast<const float*>(DPc(xb.ptr)), 1, static_cast<const float*>(DPc(yb.ptr)), 1,
          static_cast<float*>(DPw(a_dst)), lda)
          : f(h, m, n, reinterpret_cast<const float*>(alphah.data()),
              static_cast<const float*>(DPc(xb.ptr)), 1, static_cast<const float*>(DPc(yb.ptr)), 1,
              static_cast<float*>(DPw(a_dst)), lda);
    } else if (type == 1) {
      using Fn = decltype(&::cublasDger_v2);
      auto f = reinterpret_cast<Fn>(sym);
      *rc = use64
          ? reinterpret_cast<decltype(&::cublasDger_v2_64)>(sym)(
          h, m, n, reinterpret_cast<const double*>(alphah.data()),
          static_cast<const double*>(DPc(xb.ptr)), 1, static_cast<const double*>(DPc(yb.ptr)), 1,
          static_cast<double*>(DPw(a_dst)), lda)
          : f(h, m, n, reinterpret_cast<const double*>(alphah.data()),
              static_cast<const double*>(DPc(xb.ptr)), 1, static_cast<const double*>(DPc(yb.ptr)), 1,
              static_cast<double*>(DPw(a_dst)), lda);
    } else if (type == 2) {
      using Fn = decltype(&::cublasCgerc_v2);
      *rc = reinterpret_cast<Fn>(sym)(
          h, m, n, reinterpret_cast<const cuComplex*>(alphah.data()),
          static_cast<const cuComplex*>(DPc(xb.ptr)), 1, static_cast<const cuComplex*>(DPc(yb.ptr)), 1,
          static_cast<cuComplex*>(DPw(a_dst)), lda);
    } else {
      using Fn = decltype(&::cublasZgerc_v2);
      *rc = reinterpret_cast<Fn>(sym)(h, m, n,
                                      reinterpret_cast<const cuDoubleComplex*>(alphah.data()),
                                      static_cast<const cuDoubleComplex*>(DPc(xb.ptr)), 1,
                                      static_cast<const cuDoubleComplex*>(DPc(yb.ptr)), 1,
                                      static_cast<cuDoubleComplex*>(DPw(a_dst)), lda);
    }
  };
  void* psym = ProdSym(name.c_str());
  void* osym = OffSym(name.c_str());
  if (!psym || !osym) {
    *err = std::string(tag) + ": 符号缺失 p=" + std::to_string(psym != nullptr) + " o=" +
           std::to_string(osym != nullptr);
    OffDestroy()(h);
    return false;
  }
  call(psym, ap.ptr, &rc_p);
  SyncDefault();
  call(osym, ao.ptr, &rc_o);
  SyncDefault();
  call(psym, ap2.ptr, &rc_p);  // 重跑（跨运行自洽）
  SyncDefault();
  OffDestroy()(h);

  const RuSnapshot after = TakeRuSnapshot(*hooks);
  std::vector<unsigned char> gp((size_t)m * n * es), go(gp.size()), gp2(gp.size());
  if (!ap.Get(gp.data(), gp.size()) || !ao.Get(go.data(), go.size()) ||
      !ap2.Get(gp2.data(), gp2.size())) {
    *err = std::string(tag) + ": 读回失败";
    return false;
  }
  // 钩子 Δ：产物被调 **2 次**（首跑 + 跨运行重跑）→ local/族/类型各 +2；拒绝全 0
  if (after.local - before.local != 2) {
    *err = std::string(tag) + ": local Δ != 2";
    return false;
  }
  const int fam_idx = variant == 0 ? 0 : (variant == 1 ? 1 : 2);  // ger / gerc / geru
  unsigned long long fam_before = 0, fam_after = 0;
  if (fam_idx == 0) { fam_before = before.ger; fam_after = after.ger; }
  else if (fam_idx == 1) { fam_before = before.gerc; fam_after = after.gerc; }
  else { fam_before = before.geru; fam_after = after.geru; }
  // v1 geru 计 ger —— 但本 runner 只跑 v2，geru(v2) 计 geru 族
  if (fam_after - fam_before != 2) {
    *err = std::string(tag) + ": 族计数 Δ != 2 (variant=" + std::to_string(variant) + ")";
    return false;
  }
  unsigned long long t_before = 0, t_after = 0;
  if (type == 0) { t_before = before.s; t_after = after.s; }
  else if (type == 1) { t_before = before.d; t_after = after.d; }
  else if (type == 2) { t_before = before.c; t_after = after.c; }
  else { t_before = before.z; t_after = after.z; }
  if (t_after - t_before != 2) {
    *err = std::string(tag) + ": 类型计数 Δ != 2";
    return false;
  }
  for (int i = 0; i < kRuReasonCount; ++i) {
    if (after.reject[static_cast<size_t>(i)] != before.reject[static_cast<size_t>(i)]) {
      *err = std::string(tag) + ": 拒绝计数意外增加 reason=" + std::to_string(i);
      return false;
    }
  }
  // 跨运行逐位自洽
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      const size_t off = (size_t)(i + j * m) * es;
      if (std::memcmp(&gp[off], &gp2[off], es) != 0) {
        *err = std::string(tag) + ": 跨运行不自洽";
        return false;
      }
    }
  // fp64 参考（host 计算）
  std::vector<double> ref_re((size_t)m * n), ref_im(IsCplxType(type) ? (size_t)m * n : 0);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      const size_t off = (size_t)(i + j * lda) * es;
      const size_t roff = (size_t)i + (size_t)j * m;
      double a_re, a_im = 0, x_re, x_im = 0, y_re, y_im = 0, al_re, al_im = 0;
      ReadElemD(type, Ah.data() + off, &a_re, &a_im);
      ReadElemD(type, xh.data() + (size_t)i * es, &x_re, &x_im);
      ReadElemD(type, yh.data() + (size_t)j * es, &y_re, &y_im);
      ReadElemD(type, alphah.data(), &al_re, &al_im);
      if (variant == 1) y_im = -y_im;
      // variant == 2（geru）：**无共轭**（探针 sem_ger geru C/Z noconj err≈0）
      const double pr = al_re * x_re - al_im * x_im;
      const double pi = al_re * x_im + al_im * x_re;
      const double ur = pr * y_re - pi * y_im;
      const double ui = pr * y_im + pi * y_re;
      ref_re[roff] = a_re + ur;
      if (IsCplxType(type)) ref_im[roff] = a_im + ui;
    }
  if (!CompareOut(type, gp.data(), go.data(), ref_re, ref_im, m, n, !IsCplxType(type), err, tag))
    return false;
  if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
    *err = std::string(tag) + ": rc 失败 p=" + std::to_string((int)rc_p) + " o=" +
           std::to_string((int)rc_o);
    return false;
  }
  return true;
}

}  // namespace

TEST(CublasRankUpdFamily, GerTolerance) {
  RuHooks hooks;
  std::string err;
  if (!ResolveRuHooks(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  // 代表矩阵：S/D plain × {v2, v2_64} + C/Z gerc/geru × {v2, v2_64}
  struct GerCase { int type; int variant; bool use64; const char* tag; };
  const GerCase cases[] = {
      {0, 0, false, "Sger_v2"},       {0, 0, true, "Sger_v2_64"},
      {1, 0, false, "Dger_v2"},       {1, 0, true, "Dger_v2_64"},
      {2, 1, false, "Cgerc_v2"},      {2, 1, true, "Cgerc_v2_64"},
      {3, 1, false, "Zgerc_v2"},      {3, 1, true, "Zgerc_v2_64"},
      {2, 2, false, "Cgeru_v2"},      {2, 2, true, "Cgeru_v2_64"},
      {3, 2, false, "Zgeru_v2"},      {3, 2, true, "Zgeru_v2_64"},
  };
  for (const GerCase& c : cases) {
    if (!RunGerNumerical(c.type, c.variant, c.use64, c.tag, &hooks, &err)) {
      EXPECT_TRUE(false);
      std::fprintf(stderr, "    %s\n", err.c_str());
      return;
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// syr / syr2 数值 runner（三角语义 + 另一三角 NaN 毒化不读 + 实数逐位）
// ════════════════════════════════════════════════════════════════════════════
namespace {

std::string SyrSymbolName(int type, bool use64, int rank2) {
  std::string base;
  if (type == 0) base = "cublasSsyr";
  else if (type == 1) base = "cublasDsyr";
  else if (type == 2) base = "cublasCsyr";
  else base = "cublasZsyr";
  if (rank2) base += "2";
  base += use64 ? "_v2_64" : "_v2";
  return base;
}

// rank2：0=syr（A + alpha*x*x）；1=syr2（A + alpha*(x*y + y*x)）。
bool RunSyrNumerical(int type, bool use64, int rank2, int uplo, const char* tag, RuHooks* hooks,
                     std::string* err) {
  const int n = 5, lda = n + 1;  // lda > n（顺带验证冗余列不读）
  const size_t es = ElemBytes(type);
  Lcg rng(static_cast<uint64_t>(type) * 613u + (use64 ? 11u : 5u) + (rank2 ? 3u : 1u) +
          (uplo == 0 ? 0u : 1000u));
  std::vector<unsigned char> xh((size_t)(n + 2) * es), yh((size_t)(n + 2) * es);
  std::vector<unsigned char> Ah((size_t)n * lda * es), alphah(es);
  for (size_t i = 0; i < (size_t)(n + 2); ++i) FillElem(xh.data() + i * es, type, &rng);
  if (rank2)
    for (size_t i = 0; i < (size_t)(n + 2); ++i) FillElem(yh.data() + i * es, type, &rng);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      size_t off = (size_t)(i + j * lda) * es;
      bool in_tri = (uplo == 0) ? (i >= j) : (i <= j);
      if (!in_tri) {
        // 另一三角 NaN 毒化（不读判据 —— 产物与官方都必须不碰）
        std::vector<unsigned char> nb(es, 0);
        for (size_t b = 0; b + 4 <= es; b += 4) {
          unsigned int nans = 0x7fc00000u;
          std::memcpy(&nb[b], &nans, 4);
        }
        std::memcpy(&Ah[off], nb.data(), es);
      } else {
        FillElem(&Ah[off], type, &rng);
      }
    }
  FillElem(alphah.data(), type, &rng);

  DevBuf xb, yb, ap, ao;
  if (!xb.Put(xh.data(), xh.size()) || !ap.Put(Ah.data(), Ah.size()) ||
      !ao.Put(Ah.data(), Ah.size()) ||
      (rank2 && !yb.Put(yh.data(), yh.size()))) {
    *err = std::string(tag) + ": 设备缓冲分配失败";
    return false;
  }
  cublasHandle_t h = NewOfficialHandle(err);
  if (!h) return false;

  const RuSnapshot before = TakeRuSnapshot(*hooks);
  const std::string name = SyrSymbolName(type, use64, rank2);
  const cublasFillMode_t u = (uplo == 0) ? CUBLAS_FILL_MODE_LOWER : CUBLAS_FILL_MODE_UPPER;
  cublasStatus_t rc_p = CUBLAS_STATUS_SUCCESS, rc_o = CUBLAS_STATUS_SUCCESS;
  auto call = [&](void* sym, CUdeviceptr a_dst, cublasStatus_t* rc) {
    if (!rank2) {
      if (type == 0) {
        using Fn = decltype(&::cublasSsyr_v2);
        *rc = use64 ? reinterpret_cast<decltype(&::cublasSsyr_v2_64)>(sym)(
                         h, u, n, reinterpret_cast<const float*>(alphah.data()), static_cast<const float*>(DPc(xb.ptr)), 1,
                         static_cast<float*>(DPw(a_dst)), lda)
                    : reinterpret_cast<Fn>(sym)(h, u, n,
                         reinterpret_cast<const float*>(alphah.data()), static_cast<const float*>(DPc(xb.ptr)), 1,
                         static_cast<float*>(DPw(a_dst)), lda);
      } else if (type == 1) {
        using Fn = decltype(&::cublasDsyr_v2);
        *rc = use64 ? reinterpret_cast<decltype(&::cublasDsyr_v2_64)>(sym)(
                         h, u, n, reinterpret_cast<const double*>(alphah.data()), static_cast<const double*>(DPc(xb.ptr)), 1,
                         static_cast<double*>(DPw(a_dst)), lda)
                    : reinterpret_cast<Fn>(sym)(h, u, n,
                         reinterpret_cast<const double*>(alphah.data()), static_cast<const double*>(DPc(xb.ptr)), 1,
                         static_cast<double*>(DPw(a_dst)), lda);
      } else if (type == 2) {
        using Fn = decltype(&::cublasCsyr_v2);
        *rc = reinterpret_cast<Fn>(sym)(h, u, n, reinterpret_cast<const cuComplex*>(alphah.data()),
                         static_cast<const cuComplex*>(DPc(xb.ptr)), 1, static_cast<cuComplex*>(DPw(a_dst)), lda);
      } else {
        using Fn = decltype(&::cublasZsyr_v2);
        *rc = reinterpret_cast<Fn>(sym)(h, u, n,
                         reinterpret_cast<const cuDoubleComplex*>(alphah.data()), static_cast<const cuDoubleComplex*>(DPc(xb.ptr)), 1,
                         static_cast<cuDoubleComplex*>(DPw(a_dst)), lda);
      }
    } else {
      if (type == 0) {
        using Fn = decltype(&::cublasSsyr2_v2);
        *rc = use64 ? reinterpret_cast<decltype(&::cublasSsyr2_v2_64)>(sym)(
                         h, u, n, reinterpret_cast<const float*>(alphah.data()), static_cast<const float*>(DPc(xb.ptr)), 1,
                         static_cast<const float*>(DPc(yb.ptr)), 1, static_cast<float*>(DPw(a_dst)), lda)
                    : reinterpret_cast<Fn>(sym)(h, u, n,
                         reinterpret_cast<const float*>(alphah.data()), static_cast<const float*>(DPc(xb.ptr)), 1,
                         static_cast<const float*>(DPc(yb.ptr)), 1,
                         static_cast<float*>(DPw(a_dst)), lda);
      } else if (type == 1) {
        using Fn = decltype(&::cublasDsyr2_v2);
        *rc = use64 ? reinterpret_cast<decltype(&::cublasDsyr2_v2_64)>(sym)(
                         h, u, n, reinterpret_cast<const double*>(alphah.data()), static_cast<const double*>(DPc(xb.ptr)), 1,
                         static_cast<const double*>(DPc(yb.ptr)), 1, static_cast<double*>(DPw(a_dst)), lda)
                    : reinterpret_cast<Fn>(sym)(h, u, n,
                         reinterpret_cast<const double*>(alphah.data()), static_cast<const double*>(DPc(xb.ptr)), 1,
                         static_cast<const double*>(DPc(yb.ptr)), 1,
                         static_cast<double*>(DPw(a_dst)), lda);
      } else if (type == 2) {
        using Fn = decltype(&::cublasCsyr2_v2);
        *rc = reinterpret_cast<Fn>(sym)(h, u, n, reinterpret_cast<const cuComplex*>(alphah.data()),
                         static_cast<const cuComplex*>(DPc(xb.ptr)), 1,
                         static_cast<const cuComplex*>(DPc(yb.ptr)), 1,
                         static_cast<cuComplex*>(DPw(a_dst)), lda);
      } else {
        using Fn = decltype(&::cublasZsyr2_v2);
        *rc = reinterpret_cast<Fn>(sym)(h, u, n,
                         reinterpret_cast<const cuDoubleComplex*>(alphah.data()),
                         static_cast<const cuDoubleComplex*>(DPc(xb.ptr)), 1,
                         static_cast<const cuDoubleComplex*>(DPc(yb.ptr)), 1,
                         static_cast<cuDoubleComplex*>(DPw(a_dst)), lda);
      }
    }
  };
  void* psym = ProdSym(name.c_str());
  void* osym = OffSym(name.c_str());
  if (!psym || !osym) {
    *err = std::string(tag) + ": 符号缺失";
    OffDestroy()(h);
    return false;
  }
  call(psym, ap.ptr, &rc_p);
  SyncDefault();
  call(osym, ao.ptr, &rc_o);
  SyncDefault();
  OffDestroy()(h);

  const RuSnapshot after = TakeRuSnapshot(*hooks);
  std::vector<unsigned char> gp((size_t)n * lda * es), go(gp.size());
  if (!ap.Get(gp.data(), gp.size()) || !ao.Get(go.data(), go.size())) {
    *err = std::string(tag) + ": 读回失败";
    return false;
  }
  if (after.local - before.local != 1) { *err = std::string(tag) + ": local Δ != 1"; return false; }
  unsigned long long fb = rank2 ? before.syr2 : before.syr;
  unsigned long long fa = rank2 ? after.syr2 : after.syr;
  if (fa - fb != 1) { *err = std::string(tag) + ": 族计数 Δ != 1"; return false; }
  for (int i = 0; i < kRuReasonCount; ++i)
    if (after.reject[static_cast<size_t>(i)] != before.reject[static_cast<size_t>(i)]) {
      *err = std::string(tag) + ": 拒绝计数意外增加";
      return false;
    }
  // 另一三角：产物与官方都必须原样（NaN 毒化保持）
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      bool in_tri = (uplo == 0) ? (i >= j) : (i <= j);
      if (in_tri) continue;
      size_t off = (size_t)(i + j * lda) * es;
      if (std::memcmp(&gp[off], &Ah[off], es) != 0 ||
          std::memcmp(&go[off], &Ah[off], es) != 0) {
        *err = std::string(tag) + ": 另一三角被碰";
        return false;
      }
    }
  // 三角内值级（fp64 参考；实数另钉逐位 fma 结构）
  const double rtol = RtolForType(type);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      bool in_tri = (uplo == 0) ? (i >= j) : (i <= j);
      if (!in_tri) continue;
      size_t off = (size_t)(i + j * lda) * es;
      double a_re, a_im = 0, xi_re, xi_im = 0, xj_re, xj_im = 0;
      double yi_re = 0, yi_im = 0, yj_re = 0, yj_im = 0;
      double al_re, al_im = 0;
      auto readx = [&](const unsigned char* p, double* re, double* im) {
        if (type == 0) { *re = ReadF32(p); *im = 0; }
        else if (type == 1) { *re = ReadF64(p); *im = 0; }
        else if (type == 2) { float a, b; ReadC32(p, &a, &b); *re = a; *im = b; }
        else { double a, b; ReadC64(p, &a, &b); *re = a; *im = b; }
      };
      // A 元素
      if (type == 0) a_re = ReadF32(&Ah[off]);
      else if (type == 1) a_re = ReadF64(&Ah[off]);
      else if (type == 2) { float a, b; ReadC32(&Ah[off], &a, &b); a_re = a; a_im = b; }
      else { ReadC64(&Ah[off], &a_re, &a_im); }
      readx(xh.data() + (size_t)i * es, &xi_re, &xi_im);
      readx(xh.data() + (size_t)j * es, &xj_re, &xj_im);
      if (rank2) {
        readx(yh.data() + (size_t)i * es, &yi_re, &yi_im);
        readx(yh.data() + (size_t)j * es, &yj_re, &yj_im);
      }
      if (type == 0) { al_re = ReadF32(alphah.data()); }
      else if (type == 1) { al_re = ReadF64(alphah.data()); }
      else if (type == 2) { float a, b; ReadC32(alphah.data(), &a, &b); al_re = a; al_im = b; }
      else { ReadC64(alphah.data(), &al_re, &al_im); }
      // 复数对称：无共轭（x·x，非 Hermitian）
      auto cmul = [](double ar, double ai, double br, double bi, double* rr, double* ri) {
        *rr = ar * br - ai * bi;
        *ri = ar * bi + ai * br;
      };
      double t1r, t1i;
      if (!rank2) {
        cmul(xi_re, xi_im, xj_re, xj_im, &t1r, &t1i);
      } else {
        double p1r, p1i, p2r, p2i;
        cmul(xi_re, xi_im, yj_re, yj_im, &p1r, &p1i);
        cmul(yi_re, yi_im, xj_re, xj_im, &p2r, &p2i);
        t1r = p1r + p2r;
        t1i = p1i + p2i;
      }
      double ur, ui;
      cmul(al_re, al_im, t1r, t1i, &ur, &ui);
      const double r_re = a_re + ur, r_im = a_im + ui;
      // 产物读回
      double g_re, g_im = 0;
      ReadElemD(type, &gp[off], &g_re, &g_im);
      const double scale = std::fmax(1.0, std::fabs(r_re) + std::fabs(r_im));
      if (!(std::fabs(g_re - r_re) + std::fabs(g_im - r_im) <= rtol * scale)) {
        *err = std::string(tag) + ": vs fp64 参考超容差 (" + std::to_string(i) + "," +
               std::to_string(j) + ")";
        return false;
      }
      // 实数：vs 官方逐位（FMA 结构钉死：syr = fma(a,xi*xj,A)；syr2 = 嵌套 fma）
      if (!IsCplxType(type)) {
        if (std::memcmp(&gp[off], &go[off], es) != 0) {
          *err = std::string(tag) + ": 实数 vs 官方非逐位";
          return false;
        }
        // 逐位结构期望（同类型同结构 —— 探针钉死；float/double 分开比，避免
        // 4 字节 memcpy 进 double 低半的高半垃圾）
        bool struct_ok = false;
        if (!rank2 && type == 0) {
          float xi32 = static_cast<float>(xi_re), xj32 = static_cast<float>(xj_re);
          float al32 = static_cast<float>(al_re), a32 = static_cast<float>(a_re);
          struct_ok = (ReadF32(&gp[off]) == fmaf(al32, xi32 * xj32, a32));
        } else if (!rank2 && type == 1) {
          struct_ok = (ReadF64(&gp[off]) == fma(al_re, xi_re * xj_re, a_re));
        } else if (rank2 && type == 0) {
          float xi32 = static_cast<float>(xi_re), xj32 = static_cast<float>(xj_re);
          float yi32 = static_cast<float>(yi_re), yj32 = static_cast<float>(yj_re);
          float al32 = static_cast<float>(al_re), a32 = static_cast<float>(a_re);
          struct_ok =
              (ReadF32(&gp[off]) == fmaf(al32 * yi32, xj32, fmaf(al32 * xi32, yj32, a32)));
        } else if (rank2 && type == 1) {
          struct_ok = (ReadF64(&gp[off]) ==
                       fma(al_re * yi_re, xj_re, fma(al_re * xi_re, yj_re, a_re)));
        } else {
          struct_ok = true;  // 复数不走逐位
        }
        if (!struct_ok) {
          *err = std::string(tag) + ": 实数 FMA 结构期望不符（逐位口径破）";
          return false;
        }
      } else {
        double o_re, o_im = 0;
        ReadElemD(type, &go[off], &o_re, &o_im);
        const double oscale = std::fmax(1.0, std::fabs(o_re) + std::fabs(o_im));
        if (!(std::fabs(g_re - o_re) + std::fabs(g_im - o_im) <= rtol * oscale)) {
          *err = std::string(tag) + ": 复数 vs 官方超容差";
          return false;
        }
      }
    }
  if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
    *err = std::string(tag) + ": rc 失败";
    return false;
  }
  return true;
}

}  // namespace

TEST(CublasRankUpdFamily, SyrTolerance) {
  RuHooks hooks;
  std::string err;
  if (!ResolveRuHooks(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  struct SyrCase { int type; bool use64; int uplo; const char* tag; };
  const SyrCase cases[] = {
      {0, false, 0, "Ssyr_v2_L"},   {0, false, 1, "Ssyr_v2_U"},
      {1, true, 0, "Dsyr_v2_64_L"}, {2, false, 0, "Csyr_v2_L"},
      {3, true, 1, "Zsyr_v2_64_U"},
  };
  for (const SyrCase& c : cases) {
    if (!RunSyrNumerical(c.type, c.use64, 0, c.uplo, c.tag, &hooks, &err)) {
      EXPECT_TRUE(false);
      std::fprintf(stderr, "    %s\n", err.c_str());
      return;
    }
  }
}

TEST(CublasRankUpdFamily, Syr2Tolerance) {
  RuHooks hooks;
  std::string err;
  if (!ResolveRuHooks(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  struct Syr2Case { int type; bool use64; int uplo; const char* tag; };
  const Syr2Case cases[] = {
      {0, false, 0, "Ssyr2_v2_L"},  {1, false, 1, "Dsyr2_v2_U"},
      {2, true, 0, "Csyr2_v2_64_L"}, {3, false, 1, "Zsyr2_v2_U"},
  };
  for (const Syr2Case& c : cases) {
    if (!RunSyrNumerical(c.type, c.use64, 1, c.uplo, c.tag, &hooks, &err)) {
      EXPECT_TRUE(false);
      std::fprintf(stderr, "    %s\n", err.c_str());
      return;
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// hpr / hpr2 数值 runner（packed；对角虚部 → 0 精确断言；hpr2 conj(alpha)）
// ════════════════════════════════════════════════════════════════════════════
namespace {

std::string HprSymbolName(int type, bool use64, int rank2) {
  std::string base = (type == 2) ? "cublasChpr" : "cublasZhpr";
  if (rank2) base += "2";
  base += use64 ? "_v2_64" : "_v2";
  return base;
}

// type：2=C 3=Z。rank2：0=hpr（alpha 实数）；1=hpr2（alpha 复数）。
bool RunHprNumerical(int type, bool use64, int rank2, int uplo, const char* tag, RuHooks* hooks,
                     std::string* err) {
  const int n = 5;
  const int packed = n * (n + 1) / 2;
  const bool z = (type == 3);
  const size_t es = z ? 16u : 8u;
  Lcg rng(static_cast<uint64_t>(type) * 379u + (use64 ? 13u : 5u) + (rank2 ? 7u : 1u) +
          (uplo == 0 ? 0u : 2000u));
  std::vector<unsigned char> xh((size_t)(n + 2) * es), yh((size_t)(n + 2) * es);
  std::vector<unsigned char> APh((size_t)packed * es), alphah(z ? 8u : 4u);
  for (size_t i = 0; i < (size_t)(n + 2); ++i) FillElem(xh.data() + i * es, type, &rng);
  if (rank2)
    for (size_t i = 0; i < (size_t)(n + 2); ++i) FillElem(yh.data() + i * es, type, &rng);
  // AP：干净初值（实部唯一、虚部 0）—— 对角虚部→0 用 garbage 变体另测
  for (int s = 0; s < packed; ++s) {
    if (z) {
      cuDoubleComplex v;
      v.x = static_cast<double>(s) + 0.25;
      v.y = 0.0;
      std::memcpy(&APh[(size_t)s * 16], &v, 16);
    } else {
      cuComplex v;
      v.x = static_cast<float>(s) + 0.25f;
      v.y = 0.0f;
      std::memcpy(&APh[(size_t)s * 8], &v, 8);
    }
  }
  // alpha：hpr 实数（C=float / Z=double）；hpr2 复数
  if (!rank2) {
    if (z) {
      double a = 0.75;
      std::memcpy(alphah.data(), &a, 8);
    } else {
      float a = 0.75f;
      std::memcpy(alphah.data(), &a, 4);
    }
  } else {
    FillElem(alphah.data(), type, &rng);  // 复数 alpha（含虚部 → conj(alpha) 可辨）
  }

  DevBuf xb, yb, ap, ao, ap2;
  if (!xb.Put(xh.data(), xh.size()) || !ap.Put(APh.data(), APh.size()) ||
      !ao.Put(APh.data(), APh.size()) || !ap2.Put(APh.data(), APh.size()) ||
      (rank2 && !yb.Put(yh.data(), yh.size()))) {
    *err = std::string(tag) + ": 设备缓冲分配失败";
    return false;
  }
  cublasHandle_t h = NewOfficialHandle(err);
  if (!h) return false;

  const RuSnapshot before = TakeRuSnapshot(*hooks);
  const std::string name = HprSymbolName(type, use64, rank2);
  const cublasFillMode_t u = (uplo == 0) ? CUBLAS_FILL_MODE_LOWER : CUBLAS_FILL_MODE_UPPER;
  cublasStatus_t rc_p = CUBLAS_STATUS_SUCCESS, rc_o = CUBLAS_STATUS_SUCCESS;
  auto call = [&](void* sym, CUdeviceptr ap_dst, cublasStatus_t* rc) {
    if (!rank2 && !z) {
      using Fn = decltype(&::cublasChpr_v2);
      *rc = use64 ? reinterpret_cast<decltype(&::cublasChpr_v2_64)>(sym)(
                        h, u, n, reinterpret_cast<const float*>(alphah.data()),
                        static_cast<const cuComplex*>(DPc(xb.ptr)), 1,
                        static_cast<cuComplex*>(DPw(ap_dst)))
                  : reinterpret_cast<Fn>(sym)(h, u, n,
                        reinterpret_cast<const float*>(alphah.data()),
                        static_cast<const cuComplex*>(DPc(xb.ptr)), 1,
                        static_cast<cuComplex*>(DPw(ap_dst)));
    } else if (!rank2) {
      using Fn = decltype(&::cublasZhpr_v2);
      *rc = use64 ? reinterpret_cast<decltype(&::cublasZhpr_v2_64)>(sym)(
                        h, u, n, reinterpret_cast<const double*>(alphah.data()),
                        static_cast<const cuDoubleComplex*>(DPc(xb.ptr)), 1,
                        static_cast<cuDoubleComplex*>(DPw(ap_dst)))
                  : reinterpret_cast<Fn>(sym)(h, u, n,
                        reinterpret_cast<const double*>(alphah.data()),
                        static_cast<const cuDoubleComplex*>(DPc(xb.ptr)), 1,
                        static_cast<cuDoubleComplex*>(DPw(ap_dst)));
    } else if (!z) {
      using Fn = decltype(&::cublasChpr2_v2);
      *rc = reinterpret_cast<Fn>(sym)(
          h, u, n, reinterpret_cast<const cuComplex*>(alphah.data()),
          static_cast<const cuComplex*>(DPc(xb.ptr)), 1,
          static_cast<const cuComplex*>(DPc(yb.ptr)), 1,
          static_cast<cuComplex*>(DPw(ap_dst)));
    } else {
      using Fn = decltype(&::cublasZhpr2_v2);
      *rc = reinterpret_cast<Fn>(sym)(h, u, n,
          reinterpret_cast<const cuDoubleComplex*>(alphah.data()),
          static_cast<const cuDoubleComplex*>(DPc(xb.ptr)), 1,
          static_cast<const cuDoubleComplex*>(DPc(yb.ptr)), 1,
          static_cast<cuDoubleComplex*>(DPw(ap_dst)));
    }
  };
  void* psym = ProdSym(name.c_str());
  void* osym = OffSym(name.c_str());
  if (!psym || !osym) {
    *err = std::string(tag) + ": 符号缺失";
    OffDestroy()(h);
    return false;
  }
  call(psym, ap.ptr, &rc_p);
  SyncDefault();
  call(osym, ao.ptr, &rc_o);
  SyncDefault();
  call(psym, ap2.ptr, &rc_p);  // 重跑（跨运行自洽）
  SyncDefault();
  OffDestroy()(h);

  const RuSnapshot after = TakeRuSnapshot(*hooks);
  std::vector<unsigned char> gp((size_t)packed * es), go(gp.size()), gp2(gp.size());
  if (!ap.Get(gp.data(), gp.size()) || !ao.Get(go.data(), go.size()) ||
      !ap2.Get(gp2.data(), gp2.size())) {
    *err = std::string(tag) + ": 读回失败";
    return false;
  }
  // 产物被调 **2 次**（首跑 + 跨运行重跑）→ local/族/类型各 +2
  if (after.local - before.local != 2) { *err = std::string(tag) + ": local Δ != 2"; return false; }
  unsigned long long fb = rank2 ? before.hpr2 : before.hpr;
  unsigned long long fa = rank2 ? after.hpr2 : after.hpr;
  if (fa - fb != 2) { *err = std::string(tag) + ": 族计数 Δ != 2"; return false; }
  unsigned long long tb = (type == 2) ? before.c : before.z;
  unsigned long long ta = (type == 2) ? after.c : after.z;
  if (ta - tb != 2) { *err = std::string(tag) + ": 类型计数 Δ != 2"; return false; }
  for (int i = 0; i < kRuReasonCount; ++i)
    if (after.reject[static_cast<size_t>(i)] != before.reject[static_cast<size_t>(i)]) {
      *err = std::string(tag) + ": 拒绝计数意外增加";
      return false;
    }
  // 值级（fp64 参考；对角虚部 → 0 精确；跨运行自洽）
  const double rtol = RtolForType(type);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      bool in_tri = (uplo == 0) ? (i >= j) : (i <= j);
      if (!in_tri) continue;
      const int slot = PackedSlot(i, j, n, uplo);
      const size_t off = (size_t)slot * es;
      double a_re, a_im = 0, xi_re, xi_im = 0, xj_re, xj_im = 0;
      double yi_re = 0, yi_im = 0, yj_re = 0, yj_im = 0;
      double al_re, al_im = 0;
      const int rtype = z ? 3 : 2;
      ReadElemD(rtype, &APh[off], &a_re, &a_im);
      ReadElemD(rtype, xh.data() + (size_t)i * es, &xi_re, &xi_im);
      ReadElemD(rtype, xh.data() + (size_t)j * es, &xj_re, &xj_im);
      if (rank2) {
        ReadElemD(rtype, yh.data() + (size_t)i * es, &yi_re, &yi_im);
        ReadElemD(rtype, yh.data() + (size_t)j * es, &yj_re, &yj_im);
      }
      if (rank2) {
        ReadElemD(rtype, alphah.data(), &al_re, &al_im);
      } else {
        // hpr 的 alpha 是实数：C=float / Z=double
        if (z) {
          double a;
          std::memcpy(&a, alphah.data(), 8);
          al_re = a;
        } else {
          float a;
          std::memcpy(&a, alphah.data(), 4);
          al_re = a;
        }
        al_im = 0;
      }
      auto cmul = [](double ar, double ai, double br, double bi, double* rr, double* ri) {
        *rr = ar * br - ai * bi;
        *ri = ar * bi + ai * br;
      };
      double ur, ui;
      if (!rank2) {
        // hpr：alpha(实)·x_i·conj(x_j)
        double cr = xi_re * xj_re + xi_im * xj_im;   // x_i·conj(x_j) 实部
        double ci = xi_im * xj_re - xi_re * xj_im;   // 虚部
        ur = al_re * cr;
        ui = al_re * ci;
      } else {
        // hpr2：alpha·x_i·conj(y_j) + conj(alpha)·y_i·conj(x_j)
        double t1r, t1i, t2r, t2i;
        cmul(xi_re, xi_im, yj_re, -yj_im, &t1r, &t1i);   // x_i·conj(y_j)
        cmul(yi_re, yi_im, xj_re, -xj_im, &t2r, &t2i);   // y_i·conj(x_j)
        double car = al_re, cai = -al_im;                 // conj(alpha)
        double p1r, p1i, p2r, p2i;
        cmul(al_re, al_im, t1r, t1i, &p1r, &p1i);
        cmul(car, cai, t2r, t2i, &p2r, &p2i);
        ur = p1r + p2r;
        ui = p1i + p2i;
      }
      double r_re = a_re + ur;
      double r_im = (i == j) ? 0.0 : (a_im + ui);  // 对角虚部 → 0（探针 + 文档双证）
      // 产物读回
      double g_re, g_im = 0;
      ReadElemD(rtype, &gp[off], &g_re, &g_im);
      const double scale = std::fmax(1.0, std::fabs(r_re) + std::fabs(r_im));
      if (!(std::fabs(g_re - r_re) + std::fabs(g_im - r_im) <= rtol * scale)) {
        *err = std::string(tag) + ": vs fp64 参考超容差 (slot " + std::to_string(slot) + ")";
        return false;
      }
      // 对角虚部 → 0 精确断言
      if (i == j && g_im != 0.0) {
        *err = std::string(tag) + ": 对角虚部非 0（got " + std::to_string(g_im) + "）";
        return false;
      }
      // 跨运行自洽
      double g2_re, g2_im = 0;
      ReadElemD(rtype, &gp2[off], &g2_re, &g2_im);
      if (g_re != g2_re || g_im != g2_im) {
        *err = std::string(tag) + ": 跨运行不自洽 (slot " + std::to_string(slot) + ")";
        return false;
      }
      // vs 官方（容差 —— 复数口径）
      double o_re, o_im = 0;
      ReadElemD(rtype, &go[off], &o_re, &o_im);
      const double oscale = std::fmax(1.0, std::fabs(o_re) + std::fabs(o_im));
      if (!(std::fabs(g_re - o_re) + std::fabs(g_im - o_im) <= rtol * oscale)) {
        *err = std::string(tag) + ": vs 官方超容差 (slot " + std::to_string(slot) + ")";
        return false;
      }
    }
  if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
    *err = std::string(tag) + ": rc 失败";
    return false;
  }
  return true;
}

}  // namespace

TEST(CublasRankUpdFamily, HprTolerance) {
  RuHooks hooks;
  std::string err;
  if (!ResolveRuHooks(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  struct HprCase { int type; bool use64; int uplo; const char* tag; };
  const HprCase cases[] = {
      {2, false, 0, "Chpr_v2_L"},   {2, true, 1, "Chpr_v2_64_U"},
      {3, false, 0, "Zhpr_v2_L"},   {3, true, 1, "Zhpr_v2_64_U"},
  };
  for (const HprCase& c : cases) {
    if (!RunHprNumerical(c.type, c.use64, 0, c.uplo, c.tag, &hooks, &err)) {
      EXPECT_TRUE(false);
      std::fprintf(stderr, "    %s\n", err.c_str());
      return;
    }
  }
}

TEST(CublasRankUpdFamily, Hpr2Tolerance) {
  RuHooks hooks;
  std::string err;
  if (!ResolveRuHooks(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  struct Hpr2Case { int type; bool use64; int uplo; const char* tag; };
  const Hpr2Case cases[] = {
      {2, false, 0, "Chpr2_v2_L"},  {2, true, 1, "Chpr2_v2_64_U"},
      {3, false, 0, "Zhpr2_v2_L"},  {3, true, 1, "Zhpr2_v2_64_U"},
  };
  for (const Hpr2Case& c : cases) {
    if (!RunHprNumerical(c.type, c.use64, 1, c.uplo, c.tag, &hooks, &err)) {
      EXPECT_TRUE(false);
      std::fprintf(stderr, "    %s\n", err.c_str());
      return;
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// v1 legacy（16 符号；**不调官方 v1** —— 毒化共享堆；CPU 参照）
// **v1 geru = ger 语义（无共轭）** —— 探针钉死的 v1 怪癖关键断言。
// ════════════════════════════════════════════════════════════════════════════
namespace {

typedef void (*SgerV1Fn)(int, int, float, const float*, int, const float*, int, float*, int);
typedef void (*DgerV1Fn)(int, int, double, const double*, int, const double*, int, double*, int);
typedef void (*CgerV1Fn)(int, int, cuComplex, const cuComplex*, int, const cuComplex*, int,
                         cuComplex*, int);
typedef void (*ZgerV1Fn)(int, int, cuDoubleComplex, const cuDoubleComplex*, int,
                         const cuDoubleComplex*, int, cuDoubleComplex*, int);
typedef void (*SsyrV1Fn)(char, int, float, const float*, int, float*, int);
typedef void (*DsyrV1Fn)(char, int, double, const double*, int, double*, int);
typedef void (*Ssyr2V1Fn)(char, int, float, const float*, int, const float*, int, float*, int);
typedef void (*Dsyr2V1Fn)(char, int, double, const double*, int, const double*, int, double*, int);
typedef void (*ChprV1Fn)(char, int, float, const cuComplex*, int, cuComplex*);
typedef void (*ZhprV1Fn)(char, int, double, const cuDoubleComplex*, int, cuDoubleComplex*);
typedef void (*Chpr2V1Fn)(char, int, cuComplex, const cuComplex*, int, const cuComplex*, int,
                          cuComplex*);
typedef void (*Zhpr2V1Fn)(char, int, cuDoubleComplex, const cuDoubleComplex*, int,
                          const cuDoubleComplex*, int, cuDoubleComplex*);

// v1 ger 族：variant 0=S/D ger（plain）；variant 1=C/Z gerc（conj y）；
// variant 2=C/Z geru（**v1 = plain，无共轭** —— 探针钉死）。
bool RunV1Ger(int type, int variant, const char* tag, RuHooks* hooks, std::string* err) {
  const int m = 4, n = 3, lda = m;
  const size_t es = ElemBytes(type);
  Lcg rng(static_cast<uint64_t>(type) * 211u + static_cast<uint64_t>(variant) * 37u);
  std::vector<unsigned char> xh((size_t)(m + 2) * es), yh((size_t)(n + 2) * es);
  std::vector<unsigned char> Ah((size_t)m * n * es), alphah(es);
  for (size_t i = 0; i < (size_t)(m + 2); ++i) FillElem(xh.data() + i * es, type, &rng);
  for (size_t j = 0; j < (size_t)(n + 2); ++j) FillElem(yh.data() + j * es, type, &rng);
  for (size_t k = 0; k < (size_t)m * n; ++k) FillElem(Ah.data() + k * es, type, &rng);
  FillElem(alphah.data(), type, &rng);

  DevBuf xb, yb, ab;
  if (!xb.Put(xh.data(), xh.size()) || !yb.Put(yh.data(), yh.size()) ||
      !ab.Put(Ah.data(), Ah.size())) {
    *err = std::string(tag) + ": 设备缓冲分配失败";
    return false;
  }
  const RuSnapshot before = TakeRuSnapshot(*hooks);
  // variant → 共轭位置（v1 geru = plain！）
  const bool conj_y = (variant == 1);
  const bool conj_x = false;  // v1 geru 无共轭（探针钉死）—— 永远 false
  if (type == 0) {
    float alpha = 1.5f;
    reinterpret_cast<SgerV1Fn>(ProdSym("cublasSger"))(
        m, n, alpha, static_cast<float*>(DPw(xb.ptr)), 1, static_cast<float*>(DPw(yb.ptr)), 1,
        static_cast<float*>(DPw(ab.ptr)), lda);
  } else if (type == 1) {
    double alpha = 1.5;
    reinterpret_cast<DgerV1Fn>(ProdSym("cublasDger"))(
        m, n, alpha, static_cast<double*>(DPw(xb.ptr)), 1, static_cast<double*>(DPw(yb.ptr)), 1,
        static_cast<double*>(DPw(ab.ptr)), lda);
  } else if (type == 2) {
    cuComplex alpha;
    float ar, ai;
    ReadC32(alphah.data(), &ar, &ai);
    alpha.x = ar;
    alpha.y = ai;
    reinterpret_cast<CgerV1Fn>(ProdSym(variant == 1 ? "cublasCgerc" : "cublasCgeru"))(
        m, n, alpha, static_cast<cuComplex*>(DPw(xb.ptr)), 1,
        static_cast<cuComplex*>(DPw(yb.ptr)), 1, static_cast<cuComplex*>(DPw(ab.ptr)), lda);
  } else {
    cuDoubleComplex alpha;
    double ar, ai;
    ReadC64(alphah.data(), &ar, &ai);
    alpha.x = ar;
    alpha.y = ai;
    reinterpret_cast<ZgerV1Fn>(ProdSym(variant == 1 ? "cublasZgerc" : "cublasZgeru"))(
        m, n, alpha, static_cast<cuDoubleComplex*>(DPw(xb.ptr)), 1,
        static_cast<cuDoubleComplex*>(DPw(yb.ptr)), 1,
        static_cast<cuDoubleComplex*>(DPw(ab.ptr)), lda);
  }
  SyncDefault();
  const RuSnapshot after = TakeRuSnapshot(*hooks);
  std::vector<unsigned char> gp((size_t)m * n * es);
  if (!ab.Get(gp.data(), gp.size())) {
    *err = std::string(tag) + ": 读回失败";
    return false;
  }
  // 钩子 Δ：v1 geru 计 ger 族（诚实：它算的是 ger）
  if (after.local - before.local != 1) { *err = std::string(tag) + ": local Δ != 1"; return false; }
  unsigned long long fb = (variant == 1) ? before.gerc : before.ger;
  unsigned long long fa = (variant == 1) ? after.gerc : after.ger;
  if (fa - fb != 1) { *err = std::string(tag) + ": 族计数 Δ != 1（v1 geru 应计 ger）"; return false; }
  // 值级（CPU 参照；v1 geru = ger 形态）
  const double rtol = RtolForType(type);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      const size_t off = (size_t)(i + j * lda) * es;
      double a_re, a_im = 0, x_re, x_im = 0, y_re, y_im = 0, al_re, al_im = 0;
      ReadElemD(type, Ah.data() + off, &a_re, &a_im);
      ReadElemD(type, xh.data() + (size_t)i * es, &x_re, &x_im);
      ReadElemD(type, yh.data() + (size_t)j * es, &y_re, &y_im);
      if (type == 0) {
        float fa32 = 1.5f;
        al_re = fa32;
      } else if (type == 1) {
        al_re = 1.5;
      } else {
        ReadElemD(type, alphah.data(), &al_re, &al_im);
      }
      if (conj_y) y_im = -y_im;
      if (conj_x) x_im = -x_im;  // v1 永远不共轭 x
      const double pr = al_re * x_re - al_im * x_im;
      const double pi = al_re * x_im + al_im * x_re;
      const double ur = pr * y_re - pi * y_im;
      const double ui = pr * y_im + pi * y_re;
      const double r_re = a_re + ur, r_im = a_im + ui;
      double g_re, g_im = 0;
      ReadElemD(type, &gp[off], &g_re, &g_im);
      const double scale = std::fmax(1.0, std::fabs(r_re) + std::fabs(r_im));
      if (!(std::fabs(g_re - r_re) + std::fabs(g_im - r_im) <= rtol * scale)) {
        *err = std::string(tag) + ": vs CPU 参考超容差（v1 geru 应为 ger 形态！）";
        return false;
      }
    }
  return true;
}

bool RunV1Syr(int type, int rank2, char uplo_ch, const char* tag, RuHooks* hooks,
              std::string* err) {
  const int n = 4, lda = n;
  const size_t es = ElemBytes(type);
  Lcg rng(static_cast<uint64_t>(type) * 173u + (rank2 ? 29u : 7u) + (uplo_ch == 'u' ? 3u : 1u));
  std::vector<unsigned char> xh((size_t)(n + 2) * es), yh((size_t)(n + 2) * es);
  std::vector<unsigned char> Ah((size_t)n * lda * es);
  for (size_t i = 0; i < (size_t)(n + 2); ++i) {
    FillElem(xh.data() + i * es, type, &rng);
    if (rank2) FillElem(yh.data() + i * es, type, &rng);
  }
  for (size_t k = 0; k < (size_t)n * lda; ++k) FillElem(Ah.data() + k * es, type, &rng);
  DevBuf xb, yb, ab;
  if (!xb.Put(xh.data(), xh.size()) || !ab.Put(Ah.data(), Ah.size()) ||
      (rank2 && !yb.Put(yh.data(), yh.size()))) {
    *err = std::string(tag) + ": 设备缓冲分配失败";
    return false;
  }
  const RuSnapshot before = TakeRuSnapshot(*hooks);
  if (!rank2 && type == 0) {
    float alpha = 1.25f;
    reinterpret_cast<SsyrV1Fn>(ProdSym("cublasSsyr"))(
        uplo_ch, n, alpha, static_cast<float*>(DPw(xb.ptr)), 1, static_cast<float*>(DPw(ab.ptr)),
        lda);
  } else if (!rank2 && type == 1) {
    double alpha = 1.25;
    reinterpret_cast<DsyrV1Fn>(ProdSym("cublasDsyr"))(
        uplo_ch, n, alpha, static_cast<double*>(DPw(xb.ptr)), 1,
        static_cast<double*>(DPw(ab.ptr)), lda);
  } else if (rank2 && type == 0) {
    float alpha = 1.25f;
    reinterpret_cast<Ssyr2V1Fn>(ProdSym("cublasSsyr2"))(
        uplo_ch, n, alpha, static_cast<float*>(DPw(xb.ptr)), 1,
        static_cast<float*>(DPw(yb.ptr)), 1, static_cast<float*>(DPw(ab.ptr)), lda);
  } else if (rank2 && type == 1) {
    double alpha = 1.25;
    reinterpret_cast<Dsyr2V1Fn>(ProdSym("cublasDsyr2"))(
        uplo_ch, n, alpha, static_cast<double*>(DPw(xb.ptr)), 1,
        static_cast<double*>(DPw(yb.ptr)), 1, static_cast<double*>(DPw(ab.ptr)), lda);
  } else {
    *err = std::string(tag) + ": v1 syr/syr2 只有 S/D（C/Z 无 v1 base）";
    return false;
  }
  SyncDefault();
  const RuSnapshot after = TakeRuSnapshot(*hooks);
  std::vector<unsigned char> gp((size_t)n * lda * es);
  if (!ab.Get(gp.data(), gp.size())) {
    *err = std::string(tag) + ": 读回失败";
    return false;
  }
  if (after.local - before.local != 1) { *err = std::string(tag) + ": local Δ != 1"; return false; }
  unsigned long long fb = rank2 ? before.syr2 : before.syr;
  unsigned long long fa = rank2 ? after.syr2 : after.syr;
  if (fa - fb != 1) { *err = std::string(tag) + ": 族计数 Δ != 1"; return false; }
  // 值级（三角内；CPU 参照；复数无共轭）
  const int uplo = (uplo_ch == 'u' || uplo_ch == 'U') ? 1 : 0;
  const double rtol = RtolForType(type);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      bool in_tri = (uplo == 0) ? (i >= j) : (i <= j);
      if (!in_tri) continue;
      const size_t off = (size_t)(i + j * lda) * es;
      double a_re, a_im = 0, xi_re, xi_im = 0, xj_re, xj_im = 0;
      double yi_re = 0, yi_im = 0, yj_re = 0, yj_im = 0;
      double al_re = 1.25, al_im = 0;
      auto rx = [&](const unsigned char* p, double* re, double* im) {
        if (type == 0) { *re = ReadF32(p); *im = 0; }
        else if (type == 1) { *re = ReadF64(p); *im = 0; }
        else if (type == 2) { float a, b; ReadC32(p, &a, &b); *re = a; *im = b; }
        else { double a, b; ReadC64(p, &a, &b); *re = a; *im = b; }
      };
      rx(xh.data() + (size_t)i * es, &xi_re, &xi_im);
      rx(xh.data() + (size_t)j * es, &xj_re, &xj_im);
      if (rank2) {
        rx(yh.data() + (size_t)i * es, &yi_re, &yi_im);
        rx(yh.data() + (size_t)j * es, &yj_re, &yj_im);
      }
      if (type == 0) a_re = ReadF32(Ah.data() + off);
      else if (type == 1) a_re = ReadF64(Ah.data() + off);
      else if (type == 2) { float a, b; ReadC32(Ah.data() + off, &a, &b); a_re = a; a_im = b; }
      else { double a, b; ReadC64(Ah.data() + off, &a, &b); a_re = a; a_im = b; }
      auto cmul = [](double ar, double ai, double br, double bi, double* rr, double* ri) {
        *rr = ar * br - ai * bi;
        *ri = ar * bi + ai * br;
      };
      double t1r, t1i;
      if (!rank2) cmul(xi_re, xi_im, xj_re, xj_im, &t1r, &t1i);
      else {
        double p1r, p1i, p2r, p2i;
        cmul(xi_re, xi_im, yj_re, yj_im, &p1r, &p1i);
        cmul(yi_re, yi_im, xj_re, xj_im, &p2r, &p2i);
        t1r = p1r + p2r;
        t1i = p1i + p2i;
      }
      double ur, ui;
      cmul(al_re, al_im, t1r, t1i, &ur, &ui);
      const double r_re = a_re + ur, r_im = a_im + ui;
      double g_re, g_im = 0;
      ReadElemD(type, &gp[off], &g_re, &g_im);
      const double scale = std::fmax(1.0, std::fabs(r_re) + std::fabs(r_im));
      if (!(std::fabs(g_re - r_re) + std::fabs(g_im - r_im) <= rtol * scale)) {
        *err = std::string(tag) + ": vs CPU 参考超容差";
        return false;
      }
    }
  return true;
}

bool RunV1Hpr(int type, int rank2, char uplo_ch, const char* tag, RuHooks* hooks,
              std::string* err) {
  const int n = 4;
  const int packed = n * (n + 1) / 2;
  const bool z = (type == 3);
  const size_t es = z ? 16u : 8u;
  Lcg rng(static_cast<uint64_t>(type) * 419u + (rank2 ? 43u : 17u) + (uplo_ch == 'u' ? 5u : 1u));
  std::vector<unsigned char> xh((size_t)(n + 2) * es), yh((size_t)(n + 2) * es);
  std::vector<unsigned char> APh((size_t)packed * es);
  for (size_t i = 0; i < (size_t)(n + 2); ++i) {
    FillElem(xh.data() + i * es, type, &rng);
    if (rank2) FillElem(yh.data() + i * es, type, &rng);
  }
  for (int s = 0; s < packed; ++s) {
    if (z) {
      cuDoubleComplex v;
      v.x = static_cast<double>(s) + 0.25;
      v.y = 0.0;
      std::memcpy(&APh[(size_t)s * 16], &v, 16);
    } else {
      cuComplex v;
      v.x = static_cast<float>(s) + 0.25f;
      v.y = 0.0f;
      std::memcpy(&APh[(size_t)s * 8], &v, 8);
    }
  }
  DevBuf xb, yb, apb;
  if (!xb.Put(xh.data(), xh.size()) || !apb.Put(APh.data(), APh.size()) ||
      (rank2 && !yb.Put(yh.data(), yh.size()))) {
    *err = std::string(tag) + ": 设备缓冲分配失败";
    return false;
  }
  const RuSnapshot before = TakeRuSnapshot(*hooks);
  const int uplo = (uplo_ch == 'u' || uplo_ch == 'U') ? 1 : 0;
  if (!rank2 && !z) {
    float alpha = 0.75f;
    reinterpret_cast<ChprV1Fn>(ProdSym("cublasChpr"))(
        uplo_ch, n, alpha, static_cast<cuComplex*>(DPw(xb.ptr)), 1,
        static_cast<cuComplex*>(DPw(apb.ptr)));
  } else if (!rank2) {
    double alpha = 0.75;
    reinterpret_cast<ZhprV1Fn>(ProdSym("cublasZhpr"))(
        uplo_ch, n, alpha, static_cast<cuDoubleComplex*>(DPw(xb.ptr)), 1,
        static_cast<cuDoubleComplex*>(DPw(apb.ptr)));
  } else if (!z) {
    cuComplex alpha;
    alpha.x = 0.75f;
    alpha.y = 0.5f;
    reinterpret_cast<Chpr2V1Fn>(ProdSym("cublasChpr2"))(
        uplo_ch, n, alpha, static_cast<cuComplex*>(DPw(xb.ptr)), 1,
        static_cast<cuComplex*>(DPw(yb.ptr)), 1, static_cast<cuComplex*>(DPw(apb.ptr)));
  } else {
    cuDoubleComplex alpha;
    alpha.x = 0.75;
    alpha.y = 0.5;
    reinterpret_cast<Zhpr2V1Fn>(ProdSym("cublasZhpr2"))(
        uplo_ch, n, alpha, static_cast<cuDoubleComplex*>(DPw(xb.ptr)), 1,
        static_cast<cuDoubleComplex*>(DPw(yb.ptr)), 1,
        static_cast<cuDoubleComplex*>(DPw(apb.ptr)));
  }
  SyncDefault();
  const RuSnapshot after = TakeRuSnapshot(*hooks);
  std::vector<unsigned char> gp((size_t)packed * es);
  if (!apb.Get(gp.data(), gp.size())) {
    *err = std::string(tag) + ": 读回失败";
    return false;
  }
  if (after.local - before.local != 1) { *err = std::string(tag) + ": local Δ != 1"; return false; }
  unsigned long long fb = rank2 ? before.hpr2 : before.hpr;
  unsigned long long fa = rank2 ? after.hpr2 : after.hpr;
  if (fa - fb != 1) { *err = std::string(tag) + ": 族计数 Δ != 1"; return false; }
  // 值级（packed；对角虚部 → 0；hpr2 conj(alpha)）
  const double rtol = RtolForType(type);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      bool in_tri = (uplo == 0) ? (i >= j) : (i <= j);
      if (!in_tri) continue;
      const int slot = PackedSlot(i, j, n, uplo);
      const size_t off = (size_t)slot * es;
      double a_re, a_im = 0, xi_re, xi_im = 0, xj_re, xj_im = 0;
      double yi_re = 0, yi_im = 0, yj_re = 0, yj_im = 0;
      double al_re, al_im = 0;
      auto rx = [&](const unsigned char* p, double* re, double* im) {
        if (type == 2) { float a, b; ReadC32(p, &a, &b); *re = a; *im = b; }
        else { double a, b; ReadC64(p, &a, &b); *re = a; *im = b; }
      };
      rx(xh.data() + (size_t)i * es, &xi_re, &xi_im);
      rx(xh.data() + (size_t)j * es, &xj_re, &xj_im);
      if (rank2) {
        rx(yh.data() + (size_t)i * es, &yi_re, &yi_im);
        rx(yh.data() + (size_t)j * es, &yj_re, &yj_im);
      }
      rx(APh.data() + off, &a_re, &a_im);
      if (!rank2) {
        if (z) al_re = 0.75;
        else al_re = 0.75f;
        al_im = 0;
      } else {
        if (z) { al_re = 0.75; al_im = 0.5; }
        else { al_re = 0.75f; al_im = 0.5f; }
      }
      auto cmul = [](double ar, double ai, double br, double bi, double* rr, double* ri) {
        *rr = ar * br - ai * bi;
        *ri = ar * bi + ai * br;
      };
      double ur, ui;
      if (!rank2) {
        double cr = xi_re * xj_re + xi_im * xj_im;
        double ci = xi_im * xj_re - xi_re * xj_im;
        ur = al_re * cr;
        ui = al_re * ci;
      } else {
        double t1r, t1i, t2r, t2i;
        cmul(xi_re, xi_im, yj_re, -yj_im, &t1r, &t1i);
        cmul(yi_re, yi_im, xj_re, -xj_im, &t2r, &t2i);
        double p1r, p1i, p2r, p2i;
        cmul(al_re, al_im, t1r, t1i, &p1r, &p1i);
        cmul(al_re, -al_im, t2r, t2i, &p2r, &p2i);
        ur = p1r + p2r;
        ui = p1i + p2i;
      }
      double r_re = a_re + ur;
      double r_im = (i == j) ? 0.0 : (a_im + ui);
      double g_re, g_im = 0;
      ReadElemD(z ? 3 : 2, &gp[off], &g_re, &g_im);
      const double scale = std::fmax(1.0, std::fabs(r_re) + std::fabs(r_im));
      if (!(std::fabs(g_re - r_re) + std::fabs(g_im - r_im) <= rtol * scale)) {
        *err = std::string(tag) + ": vs CPU 参考超容差 (slot " + std::to_string(slot) + ")";
        return false;
      }
      if (i == j && g_im != 0.0) {
        *err = std::string(tag) + ": 对角虚部非 0";
        return false;
      }
    }
  return true;
}

}  // namespace

TEST(CublasRankUpdFamily, V1CpuRef) {
  RuHooks hooks;
  std::string err;
  if (!ResolveRuHooks(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  // ger 族 6：S/D ger（plain）+ C/Z gerc（conj y）+ C/Z geru（**v1 = plain**）
  struct V1GerCase { int type; int variant; const char* tag; };
  const V1GerCase gcases[] = {
      {0, 0, "v1_Sger"},   {1, 0, "v1_Dger"},
      {2, 1, "v1_Cgerc"},  {3, 1, "v1_Zgerc"},
      {2, 2, "v1_Cgeru"},  {3, 2, "v1_Zgeru"},
  };
  for (const V1GerCase& c : gcases) {
    if (!RunV1Ger(c.type, c.variant, c.tag, &hooks, &err)) {
      EXPECT_TRUE(false);
      std::fprintf(stderr, "    %s\n", err.c_str());
      return;
    }
  }
  // syr/syr2 4（S/D × syr/syr2）
  if (!RunV1Syr(0, 0, 'l', "v1_Ssyr_l", &hooks, &err)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); return;
  }
  if (!RunV1Syr(0, 0, 'u', "v1_Ssyr_u", &hooks, &err)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); return;
  }
  if (!RunV1Syr(1, 0, 'l', "v1_Dsyr_l", &hooks, &err)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); return;
  }
  if (!RunV1Syr(0, 1, 'l', "v1_Ssyr2_l", &hooks, &err)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); return;
  }
  if (!RunV1Syr(1, 1, 'u', "v1_Dsyr2_u", &hooks, &err)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); return;
  }
  // hpr/hpr2 6（C/Z × hpr/hpr2 × L/U 代表）
  if (!RunV1Hpr(2, 0, 'l', "v1_Chpr_l", &hooks, &err)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); return;
  }
  if (!RunV1Hpr(2, 0, 'u', "v1_Chpr_u", &hooks, &err)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); return;
  }
  if (!RunV1Hpr(3, 0, 'l', "v1_Zhpr_l", &hooks, &err)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); return;
  }
  if (!RunV1Hpr(2, 1, 'l', "v1_Chpr2_l", &hooks, &err)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); return;
  }
  if (!RunV1Hpr(3, 1, 'u', "v1_Zhpr2_u", &hooks, &err)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); return;
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 状态机：alpha==0 → A/AP 完全不动（产物 observable == 官方，逐字节）
// ════════════════════════════════════════════════════════════════════════════
namespace {

// 通用：填 NaN 到字节缓冲（es 字节全 NaN）
void FillNaN(unsigned char* p, size_t es) {
  for (size_t b = 0; b + 4 <= es; b += 4) {
    unsigned int nans = 0x7fc00000u;
    std::memcpy(p + b, &nans, 4);
  }
}

// 跑一个 alpha=0 case：family ∈ {ger, syr, syr2, hpr, hpr2}；type ∈ {0,2}（S/C 代表）。
// poison：0=clean 1=毒 x 2=毒 y（rank2）3=毒 A。返回产物/官方 A 是否逐字节一致 + 均不动。
bool RunAlphaZeroCase(const char* family, int type, int poison, RuHooks* hooks, std::string* err) {
  const bool cplx = (type == 2);
  const size_t es = ElemBytes(type);
  const int m = 4, n = 4, lda = m;
  const int packed = (cplx || true) ? n * (n + 1) / 2 : 0;  // hpr 用 packed
  const bool is_packed = (std::string(family) == "hpr" || std::string(family) == "hpr2");
  const size_t alen = is_packed ? (size_t)packed * es : (size_t)m * n * es;
  Lcg rng(9001u + static_cast<uint64_t>(type) * 31u);
  std::vector<unsigned char> xh((size_t)(m + 2) * es), yh((size_t)(m + 2) * es);
  std::vector<unsigned char> Ah(alen);
  for (size_t i = 0; i < (size_t)(m + 2); ++i) FillElem(xh.data() + i * es, type, &rng);
  for (size_t i = 0; i < (size_t)(m + 2); ++i) FillElem(yh.data() + i * es, type, &rng);
  for (size_t k = 0; k < alen / es; ++k) FillElem(Ah.data() + k * es, type, &rng);
  if (poison == 1)
    for (size_t i = 0; i < (size_t)(m + 2); ++i) FillNaN(xh.data() + i * es, es);
  if (poison == 2)
    for (size_t i = 0; i < (size_t)(m + 2); ++i) FillNaN(yh.data() + i * es, es);
  if (poison == 3)
    for (size_t k = 0; k < alen / es; ++k) FillNaN(Ah.data() + k * es, es);

  DevBuf xb, yb, ab, ao;
  if (!xb.Put(xh.data(), xh.size()) || !yb.Put(yh.data(), yh.size()) ||
      !ab.Put(Ah.data(), Ah.size()) || !ao.Put(Ah.data(), Ah.size())) {
    *err = std::string(family) + ": 缓冲分配失败";
    return false;
  }
  cublasHandle_t h = NewOfficialHandle(err);
  if (!h) return false;
  const RuSnapshot before = TakeRuSnapshot(*hooks);
  cublasStatus_t rc_p = CUBLAS_STATUS_SUCCESS, rc_o = CUBLAS_STATUS_SUCCESS;
  const std::string fam(family);
  auto call_prod = [&]() {
    if (fam == "ger") {
      using Fn = decltype(&::cublasSger_v2);
      float a0 = 0.0f;
      rc_p = reinterpret_cast<Fn>(ProdSym("cublasSger_v2"))(
          h, m, n, &a0, static_cast<const float*>(DPc(xb.ptr)), 1,
          static_cast<const float*>(DPc(yb.ptr)), 1, static_cast<float*>(DPw(ab.ptr)), lda);
    } else if (fam == "syr") {
      using Fn = decltype(&::cublasSsyr_v2);
      float a0 = 0.0f;
      rc_p = reinterpret_cast<Fn>(ProdSym("cublasSsyr_v2"))(
          h, CUBLAS_FILL_MODE_LOWER, n, &a0, static_cast<const float*>(DPc(xb.ptr)), 1,
          static_cast<float*>(DPw(ab.ptr)), lda);
    } else if (fam == "syr2") {
      using Fn = decltype(&::cublasSsyr2_v2);
      float a0 = 0.0f;
      rc_p = reinterpret_cast<Fn>(ProdSym("cublasSsyr2_v2"))(
          h, CUBLAS_FILL_MODE_LOWER, n, &a0, static_cast<const float*>(DPc(xb.ptr)), 1,
          static_cast<const float*>(DPc(yb.ptr)), 1, static_cast<float*>(DPw(ab.ptr)), lda);
    } else if (fam == "hpr") {
      using Fn = decltype(&::cublasChpr_v2);
      float a0 = 0.0f;
      rc_p = reinterpret_cast<Fn>(ProdSym("cublasChpr_v2"))(
          h, CUBLAS_FILL_MODE_LOWER, n, &a0, static_cast<const cuComplex*>(DPc(xb.ptr)), 1,
          static_cast<cuComplex*>(DPw(ab.ptr)));
    } else {
      using Fn = decltype(&::cublasChpr2_v2);
      cuComplex a0;
      a0.x = 0.0f;
      a0.y = 0.0f;
      rc_p = reinterpret_cast<Fn>(ProdSym("cublasChpr2_v2"))(
          h, CUBLAS_FILL_MODE_LOWER, n, &a0, static_cast<const cuComplex*>(DPc(xb.ptr)), 1,
          static_cast<const cuComplex*>(DPc(yb.ptr)), 1, static_cast<cuComplex*>(DPw(ab.ptr)));
    }
  };
  auto call_off = [&]() {
    if (fam == "ger") {
      using Fn = decltype(&::cublasSger_v2);
      float a0 = 0.0f;
      rc_o = reinterpret_cast<Fn>(OffSym("cublasSger_v2"))(
          h, m, n, &a0, static_cast<const float*>(DPc(xb.ptr)), 1,
          static_cast<const float*>(DPc(yb.ptr)), 1, static_cast<float*>(DPw(ao.ptr)), lda);
    } else if (fam == "syr") {
      using Fn = decltype(&::cublasSsyr_v2);
      float a0 = 0.0f;
      rc_o = reinterpret_cast<Fn>(OffSym("cublasSsyr_v2"))(
          h, CUBLAS_FILL_MODE_LOWER, n, &a0, static_cast<const float*>(DPc(xb.ptr)), 1,
          static_cast<float*>(DPw(ao.ptr)), lda);
    } else if (fam == "syr2") {
      using Fn = decltype(&::cublasSsyr2_v2);
      float a0 = 0.0f;
      rc_o = reinterpret_cast<Fn>(OffSym("cublasSsyr2_v2"))(
          h, CUBLAS_FILL_MODE_LOWER, n, &a0, static_cast<const float*>(DPc(xb.ptr)), 1,
          static_cast<const float*>(DPc(yb.ptr)), 1, static_cast<float*>(DPw(ao.ptr)), lda);
    } else if (fam == "hpr") {
      using Fn = decltype(&::cublasChpr_v2);
      float a0 = 0.0f;
      rc_o = reinterpret_cast<Fn>(OffSym("cublasChpr_v2"))(
          h, CUBLAS_FILL_MODE_LOWER, n, &a0, static_cast<const cuComplex*>(DPc(xb.ptr)), 1,
          static_cast<cuComplex*>(DPw(ao.ptr)));
    } else {
      using Fn = decltype(&::cublasChpr2_v2);
      cuComplex a0;
      a0.x = 0.0f;
      a0.y = 0.0f;
      rc_o = reinterpret_cast<Fn>(OffSym("cublasChpr2_v2"))(
          h, CUBLAS_FILL_MODE_LOWER, n, &a0, static_cast<const cuComplex*>(DPc(xb.ptr)), 1,
          static_cast<const cuComplex*>(DPc(yb.ptr)), 1, static_cast<cuComplex*>(DPw(ao.ptr)));
    }
  };
  call_prod();
  SyncDefault();
  call_off();
  SyncDefault();
  OffDestroy()(h);
  const RuSnapshot after = TakeRuSnapshot(*hooks);
  std::vector<unsigned char> gp(alen), go(alen);
  if (!ab.Get(gp.data(), gp.size()) || !ao.Get(go.data(), go.size())) {
    *err = std::string(family) + ": 读回失败";
    return false;
  }
  // 产物 == 官方（逐字节）
  if (std::memcmp(gp.data(), go.data(), alen) != 0) {
    *err = std::string(family) + ": alpha=0 产物 != 官方";
    return false;
  }
  // 均不动（poison != 3 时 A 必须保持原值；poison == 3 时保持 NaN 原样 = 不动）
  if (std::memcmp(gp.data(), Ah.data(), alen) != 0) {
    *err = std::string(family) + ": alpha=0 但 A 被写（poison=" + std::to_string(poison) + "）";
    return false;
  }
  // 钩子：local +1（准入通过 —— alpha=0 是合法输入；内核早退）+ 拒绝全 0
  if (after.local - before.local != 1) {
    *err = std::string(family) + ": alpha=0 local Δ != 1";
    return false;
  }
  for (int i = 0; i < kRuReasonCount; ++i)
    if (after.reject[static_cast<size_t>(i)] != before.reject[static_cast<size_t>(i)]) {
      *err = std::string(family) + ": 拒绝计数意外增加";
      return false;
    }
  (void)rc_p; (void)rc_o;
  return true;
}

}  // namespace

TEST(CublasRankUpdFamily, StateMachineAlpha0) {
  RuHooks hooks;
  std::string err;
  if (!ResolveRuHooks(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  // 五族 × {clean, 毒x, 毒y(rank2), 毒A}（S 型代表；C 型另测 hpr）
  const char* fams[] = {"ger", "syr", "syr2"};
  for (const char* fam : fams) {
    for (int poison = 0; poison < 4; ++poison) {
      if ((std::string(fam) != "syr2") && poison == 2) continue;  // syr 无 y
      if (!RunAlphaZeroCase(fam, 0, poison, &hooks, &err)) {
        EXPECT_TRUE(false);
        std::fprintf(stderr, "    %s\n", err.c_str());
        return;
      }
    }
  }
  // hpr/hpr2（C 型：packed + 复数 alpha 零判定）
  for (int poison = 0; poison < 4; ++poison) {
    if (!RunAlphaZeroCase("hpr", 2, poison == 2 ? 1 : poison, &hooks, &err)) {
      EXPECT_TRUE(false);
      std::fprintf(stderr, "    hpr poison=%d: %s\n", poison, err.c_str());
      return;
    }
    if (!RunAlphaZeroCase("hpr2", 2, poison, &hooks, &err)) {
      EXPECT_TRUE(false);
      std::fprintf(stderr, "    hpr2 poison=%d: %s\n", poison, err.c_str());
      return;
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 退化路由（rc 一致 + 计数精确 + local 0；NULL 数据指针**不进**——毒化 create）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasRankUpdFamily, ForwardDegenerateRouting) {
  RuHooks hooks;
  std::string err;
  if (!ResolveRuHooks(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  cublasHandle_t h = NewOfficialHandle(&err);
  if (!h) {
    EXPECT_TRUE(false);
    return;
  }
  // 统一缓冲：x/y 16 个 float（n<=4、incx<=2 都够）；A = m×lda。
  // **本测试不含 NULL 数据指针**（毒化 create —— SA-0120 坑#3；n0 case 传合法指针，
  // 官方 n=0 不读）。
  const int n = 4, m = 3, lda = m;
  std::vector<float> xh(16, 1.0f), yh(16, 1.0f), Ah((size_t)n * lda, 2.0f);
  const float alpha_f = 1.0f;
  DevBuf xb, yb, ap, ao;
  bool bufs_ok = xb.Put(xh.data(), xh.size() * sizeof(float)) &&
                 yb.Put(yh.data(), yh.size() * sizeof(float)) &&
                 ap.Put(Ah.data(), Ah.size() * sizeof(float)) &&
                 ao.Put(Ah.data(), Ah.size() * sizeof(float));
  if (!bufs_ok) {
    err = "缓冲分配失败";
    EXPECT_TRUE(false);
    OffDestroy()(h);
    return;
  }
  const float* dx = static_cast<float*>(DPw(xb.ptr));
  const float* dy = static_cast<float*>(DPw(yb.ptr));

  // 通用退化 case：pc/oc = 产物/官方调用（同参数）；断言 rc 一致 + 计数精确 + local 0。
  auto run_case = [&](const char* tag, int expected_reason,
                      std::function<cublasStatus_t(cublasHandle_t, CUdeviceptr, void*)> pc,
                      std::function<cublasStatus_t(cublasHandle_t, CUdeviceptr, void*)> oc
                      ) -> bool {
    const RuSnapshot before = TakeRuSnapshot(hooks);
    cublasStatus_t rc_p = pc(h, ap.ptr, nullptr);
    SyncDefault();
    cublasStatus_t rc_o = oc(h, ao.ptr, nullptr);
    SyncDefault();
    const RuSnapshot after = TakeRuSnapshot(hooks);
    if (rc_p != rc_o) {
      err = std::string(tag) + ": rc 不一致 p=" + std::to_string((int)rc_p) + " o=" +
            std::to_string((int)rc_o);
      return false;
    }
    if (after.local != before.local) {
      err = std::string(tag) + ": local 意外增加";
      return false;
    }
    for (int i = 0; i < kRuReasonCount; ++i) {
      unsigned long long d =
          after.reject[static_cast<size_t>(i)] - before.reject[static_cast<size_t>(i)];
      unsigned long long want = (i == expected_reason) ? 1 : 0;
      if (d != want) {
        err = std::string(tag) + ": reason " + std::to_string(i) + " Δ=" + std::to_string(d) +
              " 期望 " + std::to_string(want);
        return false;
      }
    }
    return true;
  };

  // ── ger 族（Sger_v2 代表）──
  auto ger_p = [&](cublasHandle_t hh, CUdeviceptr a_dst, void*) {
    return reinterpret_cast<decltype(&::cublasSger_v2)>(ProdSym("cublasSger_v2"))(
        hh, m, n, &alpha_f, dx, 1, dy, 1, static_cast<float*>(DPw(a_dst)), lda);
  };
  auto ger_o = [&](cublasHandle_t hh, CUdeviceptr a_dst, void*) {
    return reinterpret_cast<decltype(&::cublasSger_v2)>(OffSym("cublasSger_v2"))(
        hh, m, n, &alpha_f, dx, 1, dy, 1, static_cast<float*>(DPw(a_dst)), lda);
  };
  // n0（rc=0 no-op）
  {
    auto pc = [&](cublasHandle_t hh, CUdeviceptr a, void*) {
      return reinterpret_cast<decltype(&::cublasSger_v2)>(ProdSym("cublasSger_v2"))(
          hh, m, 0, &alpha_f, dx, 1, dy, 1, static_cast<float*>(DPw(a)), lda);
    };
    auto oc = [&](cublasHandle_t hh, CUdeviceptr a, void*) {
      return reinterpret_cast<decltype(&::cublasSger_v2)>(OffSym("cublasSger_v2"))(
          hh, m, 0, &alpha_f, dx, 1, dy, 1, static_cast<float*>(DPw(a)), lda);
    };
    if (!run_case("ger_n0", kRankUpdRejectShapeNonPositive, pc, oc)) {
      EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); OffDestroy()(h); return;
    }
  }
  // neg_m（rc=7 XERBLA）
  {
    auto pc = [&](cublasHandle_t hh, CUdeviceptr a, void*) {
      return reinterpret_cast<decltype(&::cublasSger_v2)>(ProdSym("cublasSger_v2"))(
          hh, -2, n, &alpha_f, dx, 1, dy, 1, static_cast<float*>(DPw(a)), lda);
    };
    auto oc = [&](cublasHandle_t hh, CUdeviceptr a, void*) {
      return reinterpret_cast<decltype(&::cublasSger_v2)>(OffSym("cublasSger_v2"))(
          hh, -2, n, &alpha_f, dx, 1, dy, 1, static_cast<float*>(DPw(a)), lda);
    };
    if (!run_case("ger_neg_m", kRankUpdRejectShapeNonPositive, pc, oc)) {
      EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); OffDestroy()(h); return;
    }
  }
  // incx2（rc=0 官方计算；本地产物转发）
  {
    auto pc = [&](cublasHandle_t hh, CUdeviceptr a, void*) {
      return reinterpret_cast<decltype(&::cublasSger_v2)>(ProdSym("cublasSger_v2"))(
          hh, m, n, &alpha_f, dx, 2, dy, 1, static_cast<float*>(DPw(a)), lda);
    };
    auto oc = [&](cublasHandle_t hh, CUdeviceptr a, void*) {
      return reinterpret_cast<decltype(&::cublasSger_v2)>(OffSym("cublasSger_v2"))(
          hh, m, n, &alpha_f, dx, 2, dy, 1, static_cast<float*>(DPw(a)), lda);
    };
    if (!run_case("ger_incx2", kRankUpdRejectIncNotOne, pc, oc)) {
      EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); OffDestroy()(h); return;
    }
  }
  // incx0（rc=7）
  {
    auto pc = [&](cublasHandle_t hh, CUdeviceptr a, void*) {
      return reinterpret_cast<decltype(&::cublasSger_v2)>(ProdSym("cublasSger_v2"))(
          hh, m, n, &alpha_f, dx, 0, dy, 1, static_cast<float*>(DPw(a)), lda);
    };
    auto oc = [&](cublasHandle_t hh, CUdeviceptr a, void*) {
      return reinterpret_cast<decltype(&::cublasSger_v2)>(OffSym("cublasSger_v2"))(
          hh, m, n, &alpha_f, dx, 0, dy, 1, static_cast<float*>(DPw(a)), lda);
    };
    if (!run_case("ger_incx0", kRankUpdRejectIncNotOne, pc, oc)) {
      EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); OffDestroy()(h); return;
    }
  }
  // lda_small（lda < m；rc=7）
  {
    auto pc = [&](cublasHandle_t hh, CUdeviceptr a, void*) {
      return reinterpret_cast<decltype(&::cublasSger_v2)>(ProdSym("cublasSger_v2"))(
          hh, m, n, &alpha_f, dx, 1, dy, 1, static_cast<float*>(DPw(a)), m - 1);
    };
    auto oc = [&](cublasHandle_t hh, CUdeviceptr a, void*) {
      return reinterpret_cast<decltype(&::cublasSger_v2)>(OffSym("cublasSger_v2"))(
          hh, m, n, &alpha_f, dx, 1, dy, 1, static_cast<float*>(DPw(a)), m - 1);
    };
    if (!run_case("ger_lda_small", kRankUpdRejectLeadingDim, pc, oc)) {
      EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); OffDestroy()(h); return;
    }
  }
  (void)ger_p; (void)ger_o;

  // ── syr（Ssyr_v2 代表）：n0 / uplo7 / uplofull / incx2 / lda_small ──
  auto syr_case = [&](const char* tag, int expected, cublasFillMode_t uplo, int nn, int incx,
                      int ll) {
    auto pc = [&](cublasHandle_t hh, CUdeviceptr a, void*) {
      return reinterpret_cast<decltype(&::cublasSsyr_v2)>(ProdSym("cublasSsyr_v2"))(
          hh, uplo, nn, &alpha_f, dx, incx, static_cast<float*>(DPw(a)), ll);
    };
    auto oc = [&](cublasHandle_t hh, CUdeviceptr a, void*) {
      return reinterpret_cast<decltype(&::cublasSsyr_v2)>(OffSym("cublasSsyr_v2"))(
          hh, uplo, nn, &alpha_f, dx, incx, static_cast<float*>(DPw(a)), ll);
    };
    return run_case(tag, expected, pc, oc);
  };
  if (!syr_case("syr_n0", kRankUpdRejectShapeNonPositive, CUBLAS_FILL_MODE_LOWER, 0, 1, lda)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); OffDestroy()(h); return;
  }
  if (!syr_case("syr_uplo7", kRankUpdRejectUploInvalid,
                static_cast<cublasFillMode_t>(7), n, 1, lda)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); OffDestroy()(h); return;
  }
  if (!syr_case("syr_uplofull", kRankUpdRejectUploInvalid, CUBLAS_FILL_MODE_FULL, n, 1, lda)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); OffDestroy()(h); return;
  }
  if (!syr_case("syr_incx2", kRankUpdRejectIncNotOne, CUBLAS_FILL_MODE_LOWER, n, 2, lda)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); OffDestroy()(h); return;
  }
  if (!syr_case("syr_lda_small", kRankUpdRejectLeadingDim, CUBLAS_FILL_MODE_LOWER, n, 1, n - 1)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); OffDestroy()(h); return;
  }

  // ── hpr（Chpr_v2 代表）：n0 / uplo7 / uplofull / incx2 ──
  const cuComplex* dcx = static_cast<const cuComplex*>(DPc(xb.ptr));
  auto hpr_case = [&](const char* tag, int expected, cublasFillMode_t uplo, int nn, int incx) {
    auto pc = [&](cublasHandle_t hh, CUdeviceptr a, void*) {
      return reinterpret_cast<decltype(&::cublasChpr_v2)>(ProdSym("cublasChpr_v2"))(
          hh, uplo, nn, &alpha_f, dcx, incx, static_cast<cuComplex*>(DPw(a)));
    };
    auto oc = [&](cublasHandle_t hh, CUdeviceptr a, void*) {
      return reinterpret_cast<decltype(&::cublasChpr_v2)>(OffSym("cublasChpr_v2"))(
          hh, uplo, nn, &alpha_f, dcx, incx, static_cast<cuComplex*>(DPw(a)));
    };
    return run_case(tag, expected, pc, oc);
  };
  if (!hpr_case("hpr_n0", kRankUpdRejectShapeNonPositive, CUBLAS_FILL_MODE_LOWER, 0, 1)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); OffDestroy()(h); return;
  }
  if (!hpr_case("hpr_uplo7", kRankUpdRejectUploInvalid, static_cast<cublasFillMode_t>(7), n, 1)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); OffDestroy()(h); return;
  }
  if (!hpr_case("hpr_uplofull", kRankUpdRejectUploInvalid, CUBLAS_FILL_MODE_FULL, n, 1)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); OffDestroy()(h); return;
  }
  if (!hpr_case("hpr_incx2", kRankUpdRejectIncNotOne, CUBLAS_FILL_MODE_LOWER, n, 2)) {
    EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); OffDestroy()(h); return;
  }

  // ── hpr2（Chpr2_v2 代表）：uplo7 ──
  {
    auto pc = [&](cublasHandle_t hh, CUdeviceptr a, void*) {
      cuComplex ac;
      ac.x = 1.0f;
      ac.y = 0.0f;
      return reinterpret_cast<decltype(&::cublasChpr2_v2)>(ProdSym("cublasChpr2_v2"))(
          hh, static_cast<cublasFillMode_t>(7), n, &ac, dcx, 1, dcx, 1,
          static_cast<cuComplex*>(DPw(a)));
    };
    auto oc = [&](cublasHandle_t hh, CUdeviceptr a, void*) {
      cuComplex ac;
      ac.x = 1.0f;
      ac.y = 0.0f;
      return reinterpret_cast<decltype(&::cublasChpr2_v2)>(OffSym("cublasChpr2_v2"))(
          hh, static_cast<cublasFillMode_t>(7), n, &ac, dcx, 1, dcx, 1,
          static_cast<cuComplex*>(DPw(a)));
    };
    if (!run_case("hpr2_uplo7", kRankUpdRejectUploInvalid, pc, oc)) {
      EXPECT_TRUE(false); std::fprintf(stderr, "    %s\n", err.c_str()); OffDestroy()(h); return;
    }
  }

  OffDestroy()(h);
}

// ════════════════════════════════════════════════════════════════════════════
// NULL handle（五族 rc=1 不崩 —— 逐族探针实证）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasRankUpdFamily, NullHandleForward) {
  RuHooks hooks;
  std::string err;
  if (!ResolveRuHooks(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  const int n = 4, m = 3, lda = m;
  std::vector<float> xh(16, 1.0f), yh(16, 1.0f), Ah((size_t)n * lda, 2.0f);
  const float alpha_f = 1.0f;
  DevBuf xb, yb, ab;
  if (!xb.Put(xh.data(), xh.size() * sizeof(float)) ||
      !yb.Put(yh.data(), yh.size() * sizeof(float)) ||
      !ab.Put(Ah.data(), Ah.size() * sizeof(float))) {
    EXPECT_TRUE(false);
    return;
  }
  const float* dx = static_cast<float*>(DPw(xb.ptr));
  const float* dy = static_cast<float*>(DPw(yb.ptr));
  float* da = static_cast<float*>(DPw(ab.ptr));
  cuComplex alpha_c;  // hpr2 的 alpha 是复数（Chpr2_v2 签名）
  alpha_c.x = 1.0f;
  alpha_c.y = 0.0f;
  // 逐族：NULL handle → 产物 rc == 官方 rc（都 1）+ null_handle +1
  auto check = [&](const char* tag, std::function<cublasStatus_t(cublasHandle_t)> pc,
                   std::function<cublasStatus_t(cublasHandle_t)> oc) {
    const RuSnapshot before = TakeRuSnapshot(hooks);
    cublasStatus_t rc_p = pc(nullptr);
    SyncDefault();
    cublasStatus_t rc_o = oc(nullptr);
    SyncDefault();
    const RuSnapshot after = TakeRuSnapshot(hooks);
    if (rc_p != rc_o || rc_p != CUBLAS_STATUS_NOT_INITIALIZED) {
      err = std::string(tag) + ": rc 异常 p=" + std::to_string((int)rc_p) + " o=" +
            std::to_string((int)rc_o);
      EXPECT_TRUE(false);
      std::fprintf(stderr, "    %s\n", err.c_str());
      return;
    }
    if (after.reject[kRankUpdRejectNullHandle] - before.reject[kRankUpdRejectNullHandle] != 1 ||
        after.local != before.local) {
      err = std::string(tag) + ": 计数异常";
      EXPECT_TRUE(false);
      std::fprintf(stderr, "    %s\n", err.c_str());
      return;
    }
  };
  check("ger", [&](cublasHandle_t h) {
    return reinterpret_cast<decltype(&::cublasSger_v2)>(ProdSym("cublasSger_v2"))(
        h, m, n, &alpha_f, dx, 1, dy, 1, da, lda);
  },
  [&](cublasHandle_t h) {
    return reinterpret_cast<decltype(&::cublasSger_v2)>(OffSym("cublasSger_v2"))(
        h, m, n, &alpha_f, dx, 1, dy, 1, da, lda);
  });
  check("syr", [&](cublasHandle_t h) {
    return reinterpret_cast<decltype(&::cublasSsyr_v2)>(ProdSym("cublasSsyr_v2"))(
        h, CUBLAS_FILL_MODE_LOWER, n, &alpha_f, dx, 1, da, lda);
  },
  [&](cublasHandle_t h) {
    return reinterpret_cast<decltype(&::cublasSsyr_v2)>(OffSym("cublasSsyr_v2"))(
        h, CUBLAS_FILL_MODE_LOWER, n, &alpha_f, dx, 1, da, lda);
  });
  check("syr2", [&](cublasHandle_t h) {
    return reinterpret_cast<decltype(&::cublasSsyr2_v2)>(ProdSym("cublasSsyr2_v2"))(
        h, CUBLAS_FILL_MODE_LOWER, n, &alpha_f, dx, 1, dy, 1, da, lda);
  },
  [&](cublasHandle_t h) {
    return reinterpret_cast<decltype(&::cublasSsyr2_v2)>(OffSym("cublasSsyr2_v2"))(
        h, CUBLAS_FILL_MODE_LOWER, n, &alpha_f, dx, 1, dy, 1, da, lda);
  });
  check("hpr", [&](cublasHandle_t h) {
    return reinterpret_cast<decltype(&::cublasChpr_v2)>(ProdSym("cublasChpr_v2"))(
        h, CUBLAS_FILL_MODE_LOWER, n, &alpha_f,
        static_cast<const cuComplex*>(DPc(xb.ptr)), 1, static_cast<cuComplex*>(DPw(ab.ptr)));
  },
  [&](cublasHandle_t h) {
    return reinterpret_cast<decltype(&::cublasChpr_v2)>(OffSym("cublasChpr_v2"))(
        h, CUBLAS_FILL_MODE_LOWER, n, &alpha_f,
        static_cast<const cuComplex*>(DPc(xb.ptr)), 1, static_cast<cuComplex*>(DPw(ab.ptr)));
  });
  check("hpr2", [&](cublasHandle_t h) {
    return reinterpret_cast<decltype(&::cublasChpr2_v2)>(ProdSym("cublasChpr2_v2"))(
        h, CUBLAS_FILL_MODE_LOWER, n, &alpha_c,
        static_cast<const cuComplex*>(DPc(xb.ptr)), 1,
        static_cast<const cuComplex*>(DPc(yb.ptr)), 1, static_cast<cuComplex*>(DPw(ab.ptr)));
  },
  [&](cublasHandle_t h) {
    return reinterpret_cast<decltype(&::cublasChpr2_v2)>(OffSym("cublasChpr2_v2"))(
        h, CUBLAS_FILL_MODE_LOWER, n, &alpha_c,
        static_cast<const cuComplex*>(DPc(xb.ptr)), 1,
        static_cast<const cuComplex*>(DPc(yb.ptr)), 1, static_cast<cuComplex*>(DPw(ab.ptr)));
  });
}

// ════════════════════════════════════════════════════════════════════════════
// DEVICE 指针模式（设备标量缓冲 —— 坑#2）→ 转发 + 计数 + 恢复 HOST + sanity
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasRankUpdFamily, DeviceModeForward) {
  RuHooks hooks;
  std::string err;
  if (!ResolveRuHooks(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  cublasHandle_t h = NewOfficialHandle(&err);
  if (!h) { EXPECT_TRUE(false); return; }
  const int n = 4, m = 3, lda = m;
  std::vector<float> xh(16, 1.0f), Ah((size_t)n * lda, 2.0f);
  DevBuf xb, ab, alo;
  if (!xb.Put(xh.data(), xh.size() * sizeof(float)) ||
      !ab.Put(Ah.data(), Ah.size() * sizeof(float)) ||
      !alo.Put(Ah.data(), Ah.size() * sizeof(float))) {
    EXPECT_TRUE(false);
    OffDestroy()(h);
    return;
  }
  const float* dx = static_cast<float*>(DPw(xb.ptr));
  // 设备标量 alpha（坑#2：DEVICE 模式标量永远设备缓冲）
  DevBuf alpha_dev;
  float alpha_one = 1.5f;
  if (!alpha_dev.Put(&alpha_one, 4)) {
    EXPECT_TRUE(false);
    OffDestroy()(h);
    return;
  }
  const float* dalpha = static_cast<float*>(DPw(alpha_dev.ptr));
  // 切 DEVICE
  if (OffSetPointerMode()(h, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS) {
    err = "SetPointerMode DEVICE 失败";
    EXPECT_TRUE(false);
    OffDestroy()(h);
    return;
  }
  // ger：产物转发（device_mode +1）；官方计算（rc=0）
  {
    const RuSnapshot before = TakeRuSnapshot(hooks);
    cublasStatus_t rc_p = reinterpret_cast<decltype(&::cublasSger_v2)>(ProdSym("cublasSger_v2"))(
        h, m, n, dalpha, dx, 1, dx, 1, static_cast<float*>(DPw(ab.ptr)), lda);
    SyncDefault();
    cublasStatus_t rc_o = reinterpret_cast<decltype(&::cublasSger_v2)>(OffSym("cublasSger_v2"))(
        h, m, n, dalpha, dx, 1, dx, 1, static_cast<float*>(DPw(alo.ptr)), lda);
    SyncDefault();
    const RuSnapshot after = TakeRuSnapshot(hooks);
    if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
      err = "DEVICE ger rc 失败";
      EXPECT_TRUE(false);
      std::fprintf(stderr, "    %s\n", err.c_str());
      OffSetPointerMode()(h, CUBLAS_POINTER_MODE_HOST);
      OffDestroy()(h);
      return;
    }
    if (after.reject[kRankUpdRejectDeviceMode] - before.reject[kRankUpdRejectDeviceMode] != 1 ||
        after.local != before.local) {
      err = "DEVICE ger 计数异常";
      EXPECT_TRUE(false);
      std::fprintf(stderr, "    %s\n", err.c_str());
      OffSetPointerMode()(h, CUBLAS_POINTER_MODE_HOST);
      OffDestroy()(h);
      return;
    }
  }
  // 恢复 HOST + sanity：产物本地路径恢复（local +1 + 值正确）
  if (OffSetPointerMode()(h, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS) {
    err = "恢复 HOST 失败";
    EXPECT_TRUE(false);
    OffDestroy()(h);
    return;
  }
  {
    const float alpha_host = 1.5f;
    // 基线：DEVICE 段产物转发已写过 ab 一次（A00 = 2.0 + 1.5 = 3.5）→
    // sanity 期望 = 基线 + 1.5（x=y=1.0 全同）。用读回基线而非硬编码，防漂移。
    std::vector<float> pre((size_t)m * lda);
    if (!ab.Get(pre.data(), (size_t)m * lda * 4)) {
      err = "sanity 基线读回失败";
      EXPECT_TRUE(false);
      OffDestroy()(h);
      return;
    }
    const RuSnapshot before = TakeRuSnapshot(hooks);
    cublasStatus_t rc_p = reinterpret_cast<decltype(&::cublasSger_v2)>(ProdSym("cublasSger_v2"))(
        h, m, n, &alpha_host, dx, 1, dx, 1, static_cast<float*>(DPw(ab.ptr)), lda);
    SyncDefault();
    const RuSnapshot after = TakeRuSnapshot(hooks);
    std::vector<float> gp((size_t)m * lda);
    if (!ab.Get(gp.data(), (size_t)m * lda * 4)) {
      err = "sanity 读回失败";
      EXPECT_TRUE(false);
      OffDestroy()(h);
      return;
    }
    const float want = pre[0] + 1.5f;
    if (rc_p != CUBLAS_STATUS_SUCCESS || after.local - before.local != 1 ||
        std::fabs(gp[0] - want) > 1e-6) {
      err = "HOST 恢复后 sanity 失败 (rc=" + std::to_string(static_cast<int>(rc_p)) +
            " localΔ=" + std::to_string(after.local - before.local) +
            " gp0=" + std::to_string(static_cast<double>(gp[0])) +
            " want=" + std::to_string(static_cast<double>(want)) + ")";
      EXPECT_TRUE(false);
      std::fprintf(stderr, "    %s\n", err.c_str());
      OffDestroy()(h);
      return;
    }
  }
  OffDestroy()(h);
}

// ════════════════════════════════════════════════════════════════════════════
// 别名（x==A / x==AP）→ 转发 + alias 计数（官方 rc=0 接受；A 值不断言）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasRankUpdFamily, AliasForward) {
  RuHooks hooks;
  std::string err;
  if (!ResolveRuHooks(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  cublasHandle_t h = NewOfficialHandle(&err);
  if (!h) { EXPECT_TRUE(false); return; }
  const int n = 4, m = 3, lda = m;
  std::vector<float> Ah((size_t)n * lda, 2.0f);
  const float alpha_f = 1.0f;
  // ger：x == A（同一设备缓冲）
  {
    DevBuf ab;
    if (!ab.Put(Ah.data(), Ah.size() * sizeof(float))) { EXPECT_TRUE(false); OffDestroy()(h); return; }
    const RuSnapshot before = TakeRuSnapshot(hooks);
    cublasStatus_t rc_p = reinterpret_cast<decltype(&::cublasSger_v2)>(ProdSym("cublasSger_v2"))(
        h, m, n, &alpha_f, static_cast<const float*>(DPc(ab.ptr)), 1,
        static_cast<const float*>(DPc(ab.ptr)), 1, static_cast<float*>(DPw(ab.ptr)), lda);
    SyncDefault();
    cublasStatus_t rc_o = reinterpret_cast<decltype(&::cublasSger_v2)>(OffSym("cublasSger_v2"))(
        h, m, n, &alpha_f, static_cast<const float*>(DPc(ab.ptr)), 1,
        static_cast<const float*>(DPc(ab.ptr)), 1, static_cast<float*>(DPw(ab.ptr)), lda);
    SyncDefault();
    const RuSnapshot after = TakeRuSnapshot(hooks);
    if (rc_p != rc_o ||
        after.reject[kRankUpdRejectAlias] - before.reject[kRankUpdRejectAlias] != 1 ||
        after.local != before.local) {
      err = "ger alias 异常";
      EXPECT_TRUE(false);
      std::fprintf(stderr, "    %s\n", err.c_str());
      OffDestroy()(h);
      return;
    }
  }
  // syr：x == A（syr 要求 lda ≥ n → 用独立 4×4 缓冲、lda=4；ger 块的 lda=3 不适用）
  {
    std::vector<float> As((size_t)4 * 4, 2.0f);
    DevBuf ab;
    if (!ab.Put(As.data(), As.size() * sizeof(float))) { EXPECT_TRUE(false); OffDestroy()(h); return; }
    const RuSnapshot before = TakeRuSnapshot(hooks);
    cublasStatus_t rc_p = reinterpret_cast<decltype(&::cublasSsyr_v2)>(ProdSym("cublasSsyr_v2"))(
        h, CUBLAS_FILL_MODE_LOWER, n, &alpha_f, static_cast<const float*>(DPc(ab.ptr)), 1,
        static_cast<float*>(DPw(ab.ptr)), 4);
    SyncDefault();
    cublasStatus_t rc_o = reinterpret_cast<decltype(&::cublasSsyr_v2)>(OffSym("cublasSsyr_v2"))(
        h, CUBLAS_FILL_MODE_LOWER, n, &alpha_f, static_cast<const float*>(DPc(ab.ptr)), 1,
        static_cast<float*>(DPw(ab.ptr)), 4);
    SyncDefault();
    const RuSnapshot after = TakeRuSnapshot(hooks);
    if (rc_p != rc_o ||
        after.reject[kRankUpdRejectAlias] - before.reject[kRankUpdRejectAlias] != 1 ||
        after.local != before.local) {
      err = "syr alias 异常";
      EXPECT_TRUE(false);
      std::fprintf(stderr, "    %s\n", err.c_str());
      OffDestroy()(h);
      return;
    }
  }
  OffDestroy()(h);
}

// ════════════════════════════════════════════════════════════════════════════
// binding：50 符号全部 STB_GLOBAL + defined（W→T 证明）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasRankUpdFamily, BindingAll50AreGlobal) {
  const std::string path = ProductPath();
  if (path.empty() || !opencuda::common::FileExists(path)) SKIP_TEST("产物未就绪");
  int global_defined = 0;
  std::string missing;
  for (int i = 0; i < 50; ++i) {
    const auto info = QueryDynamicSymbol(path, kAll50[i]);
    if (info.binding == SymbolBinding::kGlobal && info.defined) {
      ++global_defined;
    } else {
      missing += kAll50[i];
      missing += " ";
    }
  }
  if (global_defined != 50) {
    EXPECT_TRUE(false);
    std::fprintf(stderr, "    非 global/defined：%s（%d/50）\n", missing.c_str(), global_defined);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// reset 全清零 + 11 条枚举名字/顺序钉死（含越界防御）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasRankUpdFamily, ResetZeroesAllCounters) {
  RuHooks hooks;
  std::string err;
  if (!ResolveRuHooks(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  // 制造计数：1 local（ger 合法，真实 handle）+ 1 reject（n0）
  cublasHandle_t h = NewOfficialHandle(&err);
  if (!h) {
    EXPECT_TRUE(false);
    return;
  }
  const int n = 4, m = 3, lda = m;
  std::vector<float> xh(16, 1.0f), yh(16, 1.0f), Ah((size_t)n * lda, 2.0f);
  const float alpha_f = 1.0f;
  DevBuf xb, yb, ab;
  if (!xb.Put(xh.data(), xh.size() * sizeof(float)) ||
      !yb.Put(yh.data(), yh.size() * sizeof(float)) ||
      !ab.Put(Ah.data(), Ah.size() * sizeof(float))) {
    EXPECT_TRUE(false);
    OffDestroy()(h);
    return;
  }
  reinterpret_cast<decltype(&::cublasSger_v2)>(ProdSym("cublasSger_v2"))(
      h, m, n, &alpha_f, static_cast<const float*>(DPc(xb.ptr)), 1,
      static_cast<const float*>(DPc(yb.ptr)), 1, static_cast<float*>(DPw(ab.ptr)), lda);
  SyncDefault();
  reinterpret_cast<decltype(&::cublasSger_v2)>(ProdSym("cublasSger_v2"))(
      h, m, 0, &alpha_f, static_cast<const float*>(DPc(xb.ptr)), 1,
      static_cast<const float*>(DPc(yb.ptr)), 1, static_cast<float*>(DPw(ab.ptr)), lda);
  SyncDefault();
  const RuSnapshot dirty = TakeRuSnapshot(hooks);
  OffDestroy()(h);
  if (dirty.local == 0 ||
      dirty.reject[kRankUpdRejectShapeNonPositive] == 0) {
    err = "制造计数失败";
    EXPECT_TRUE(false);
    return;
  }
  hooks.reset();
  const RuSnapshot clean = TakeRuSnapshot(hooks);
  if (clean.local != 0 || clean.ger != 0 || clean.gerc != 0 || clean.geru != 0 ||
      clean.syr != 0 || clean.syr2 != 0 || clean.hpr != 0 || clean.hpr2 != 0 || clean.s != 0 ||
      clean.d != 0 || clean.c != 0 || clean.z != 0) {
    err = "reset 后 local/族/类型计数非 0";
    EXPECT_TRUE(false);
    return;
  }
  for (int i = 0; i < kRuReasonCount; ++i)
    if (clean.reject[static_cast<size_t>(i)] != 0) {
      err = "reset 后 reject[" + std::to_string(i) + "] 非 0";
      EXPECT_TRUE(false);
      return;
    }
}

TEST(CublasRankUpdFamily, ReasonEnumLayoutIsStable) {
  RuHooks hooks;
  std::string err;
  if (!ResolveRuHooks(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  // 越界防御
  if (hooks.reject(-1) != 0 || hooks.reject(kRuReasonCount) != 0) {
    err = "越界防御失败";
    EXPECT_TRUE(false);
    return;
  }
  // 摘要 = 11 条名字按枚举顺序 + local
  using SummaryFn = const char* (*)(void);
  auto summary = reinterpret_cast<SummaryFn>(
      ProductHandle() ? dlsym(ProductHandle(), "opencuda_cublas_rankkupd_reject_summary")
                      : nullptr);
  if (!summary) {
    err = "summary 钩子缺失";
    EXPECT_TRUE(false);
    return;
  }
  const std::string want =
      std::string("null_handle=0;null_pointer=0;uplo_invalid=0;shape_nonpositive=0;"
                  "inc_not_one=0;leading_dim=0;dim_too_large=0;alias=0;device_mode=0;"
                  "stream=0;driver_launch=0;local=0");
  const std::string got = summary();
  if (got != want) {
    err = "摘要不符：got=" + got;
    EXPECT_TRUE(false);
    std::fprintf(stderr, "    %s\n", err.c_str());
  }
}