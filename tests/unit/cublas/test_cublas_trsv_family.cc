// OpenCuda · 单元测试 · trsv 三角求解族（SA-0124）
//
// 任务：T-cublas-v1-l2-trsv · SA-0124（阶段 3 攻坚难尾首批：(S|D|C|Z)trsv{,_v2,_v2_64} 12 符号）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   SA-0124 给 12 个 W 符号加强定义（本地 = 新内核 trsv_kernel.cu，单线程顺序
//   前代/回代；in-place 天然安全 → 无 scratch；固定序 → 跨运行逐位自洽）：
//   → 数值容差：trsv（4 类型 × uplo×trans×diag 代表组合 × {_v2, _v2_64}）：
//     产物 vs CPU 高精度参考（容差）+ 产物 vs 官方（容差）+ 跨运行逐位自洽 + 钩子 Δ。
//     容差（探针实测裕量 ≥70×）：fp32 输出（S/C）rtol=1e-5；fp64 输出（D/Z）rtol=1e-10。
//   → **复数 trans=C = 共轭转置 A^H**（双解释对照：产物 vs 官方 + vs conj 参考；
//     SA-0121 geru 教训的值级对照 —— cuBLAS ≠ BLAS 教科书 ≠ netlib）。
//   → 退化路由（探针实证官方健康 → 转发 + 计数 + rc 一致 + local 不动）：
//     n0（rc=0）/n_neg（rc=7）/uplo7+uploFull（rc=7）/trans7（rc=7）/diag7（rc=7）/
//     ldaBad（rc=7）/incx0（rc=7）/incx2（官方真 stride，本地拒绝转发）。
//   → NULL handle：rc=1 不崩（探针 —— 与 trmv/symv/gbmv 同）。
//   → v1 legacy：char 语义 vs CPU 参考（**不调官方 v1** —— 沿 SA-0120 纪律；探针
//     实证 v1 trsv 不毒化，但单测仍用 CPU 参照保守）。
//   → binding：12 符号在产物 .dynsym 全部 STB_GLOBAL + defined（W→T 证明）。
//   → 计数行为：reset 全清零；11 条枚举名字 + 顺序钉死（含越界防御）。
//
// ── 排除出共享套件的路径（§9.2.1#3 + 红线 D；探针证据在 ~/sa0124/out/）────────
//   * NULL 数据指针（官方 rc=0 no-op，但沿 SA-0117/0120 纪律不进共享套件的**值断言**
//     —— 本文件只断言 rc 一致 + 计数，不断言 x 值）；
//   * 奇异/零对角的 **inf/nan 值断言**（官方 rc=0 + inf/nan —— 值比对无意义；本地
//     朴素除法自然复刻，路由由计数枚举契约承担 —— 诚实标注报告 §8）；
//   * incx≠1 的 stride 值断言（官方真 stride，本地拒绝转发 —— 只断言 rc + 计数）；
//   * 负 incx（官方边界行为，本地拒绝转发 —— 探针不钉值）。
//
// ── 硬规矩对照（§9.2.1 + SA-0118/0119/0120 十坑）──────────────────────────────────
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁；
//   * BLAS 向量永远设备缓冲（坑#9/SA-0117 坑#4）；trsv 无标量 → 指针模式无关；
//   * 读回缓冲 ≤ 分配宽度（DevBuf::Get 拒绝超量 —— 坑#3 空洞通过假绿）；
//   * **测试用本批符号**（坑#4：cublasStrmv_v2 是 SA-0120 的 T，用它会测别人家）；
//   * 参考缓冲拷贝在 Gen 之后（坑#8）；dlsym name = 真符号名（坑#9/SA-0118 坑#8）；
//   * 函数指针 typedef 宏 `(*)args` 不带外层括号（SA-0119 坑#5）；
//   * **良态三角阵**（对角 ~U(0.5,1.5)）—— trsv 是求解，病态阵 κ·eps 放大会假红。

#include <cublas_api.h>
#include <cuda.h>

#include <dlfcn.h>
#include <unistd.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "common/common_path.h"
#include "cublaslt/cublas_test_support.h"
#include "kernels/cuda_driver_test_support.h"
#include "libcudart/cublas/cublas_trsv_stats.h"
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

constexpr int kTrsvReasonCount = opencuda::cublas::kTrsvRejectReasonCount;
using opencuda::cublas::kTrsvRejectNullHandle;
using opencuda::cublas::kTrsvRejectNullPointer;
using opencuda::cublas::kTrsvRejectUploInvalid;
using opencuda::cublas::kTrsvRejectTransInvalid;
using opencuda::cublas::kTrsvRejectDiagInvalid;
using opencuda::cublas::kTrsvRejectShapeNonPositive;
using opencuda::cublas::kTrsvRejectIncNotOne;
using opencuda::cublas::kTrsvRejectLeadingDim;
using opencuda::cublas::kTrsvRejectDimTooLarge;
using opencuda::cublas::kTrsvRejectStream;
using opencuda::cublas::kTrsvRejectDriverLaunch;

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

// ── handle 管理 ───────────────────────────────────────────────────────────────
using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);
CreateFn OffCreate() { return OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2"); }
DestroyFn OffDestroy() { return OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2"); }

// ── 钩子 + 快照 ───────────────────────────────────────────────────────────────
using CountFn = unsigned long long (*)(int);
using TotalFn = unsigned long long (*)(void);
using ResetFn = void (*)(void);

struct TrsvHooks {
  CountFn reject = nullptr;
  TotalFn local = nullptr;
  TotalFn s = nullptr, d = nullptr, c = nullptr, z = nullptr;
  ResetFn reset = nullptr;
};
struct TrsvSnapshot {
  unsigned long long local = 0;
  unsigned long long s = 0, d = 0, c = 0, z = 0;
  std::vector<unsigned long long> reject;
};

bool ResolveTrsvHooks(TrsvHooks* h, std::string* err) {
  h->reject = (CountFn)ProdSym("opencuda_cublas_trsv_reject_count");
  h->local = (TotalFn)ProdSym("opencuda_cublas_trsv_local_count");
  h->s = (TotalFn)ProdSym("opencuda_cublas_trsv_s_local_count");
  h->d = (TotalFn)ProdSym("opencuda_cublas_trsv_d_local_count");
  h->c = (TotalFn)ProdSym("opencuda_cublas_trsv_c_local_count");
  h->z = (TotalFn)ProdSym("opencuda_cublas_trsv_z_local_count");
  h->reset = (ResetFn)ProdSym("opencuda_cublas_trsv_admit_reset_stats");
  if (!h->reject || !h->local || !h->s || !h->d || !h->c || !h->z || !h->reset) {
    *err = "产物里缺少 trsv 族强定义或钩子";
    return false;
  }
  return true;
}

TrsvSnapshot SnapshotHooks(const TrsvHooks& h) {
  TrsvSnapshot snap;
  snap.local = h.local();
  snap.s = h.s();
  snap.d = h.d();
  snap.c = h.c();
  snap.z = h.z();
  snap.reject.resize(static_cast<size_t>(kTrsvReasonCount), 0);
  for (int i = 0; i < kTrsvReasonCount; ++i) {
    snap.reject[static_cast<size_t>(i)] = h.reject(i);
  }
  return snap;
}

// 场景 A/B 双验的 guard：产物 / 改名副本 / 上下文 / 钩子任一缺失 → SKIP（不 FAIL）。
bool GpuPrerequisites(TrsvHooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveTrsvHooks(h, err);
}

// ── 设备缓冲 RAII（DriverApi；Get 拒绝超量读回 —— 坑#3）──────────────────────────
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
  bool Upload(const void* host, size_t n) {
    return n <= bytes && GetDriver().memcpy_htod_v2(ptr, host, n) == CUDA_SUCCESS;
  }
  bool Get(void* host, size_t n) const {
    return n <= bytes && GetDriver().memcpy_dtoh_v2(host, ptr, n) == CUDA_SUCCESS;
  }
  void Free() {
    if (ptr) { GetDriver().mem_free_v2(ptr); ptr = 0; }
    bytes = 0;
  }
  ~DevBuf() { Free(); }
};

void SyncDefault() { GetDriver().stream_synchronize(nullptr); }

inline const void* DPc(CUdeviceptr p) {
  return reinterpret_cast<const void*>(static_cast<uintptr_t>(p));
}
inline void* DPw(CUdeviceptr p) { return reinterpret_cast<void*>(static_cast<uintptr_t>(p)); }

// ── FP 工具 ─────────────────────────────────────────────────────────────────────
inline bool IsNanF(float v) { return std::isnan(v); }
inline float NanF() { float x = 0.0f; uint32_t b = 0x7fc00000u; std::memcpy(&x, &b, 4); return x; }
inline double NanD() { double x = 0.0; uint64_t b = 0x7ff8000000000000ull; std::memcpy(&x, &b, 8); return x; }
inline cuComplex CF(float re, float im) { cuComplex v; v.x = re; v.y = im; return v; }
inline cuDoubleComplex CZ(double re, double im) { cuDoubleComplex v; v.x = re; v.y = im; return v; }

// ── 确定性 PRNG（xorshift64；固定种子 → 跨进程可复现；与探针同源）──────────────────
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  uint64_t Next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  double Uniform(double lo, double hi) {
    const double u = (double)(Next() >> 11) / (double)(1ULL << 53);
    return lo + (hi - lo) * u;
  }
};

// ── 类型标签（0=S fp32 / 1=D fp64 / 2=C cuComplex / 3=Z cuDoubleComplex）──────────
enum TrsvTestType { kST = 0, kDT = 1, kCT = 2, kZT = 3 };
inline int TypeElemSize(TrsvTestType t) {
  return (t == kST) ? 4 : (t == kDT) ? 8 : (t == kCT) ? 8 : 16;
}
inline bool TypeIsCplx(TrsvTestType t) { return t == kCT || t == kZT; }
// 容差（探针实测裕量：S/C max~1.4e-7 / D/Z max~2.6e-16 → fp32 族 1e-5 ≥70×；
// fp64 族 1e-10 »1000×）。
inline double TypeRtol(TrsvTestType t) { return (t == kDT || t == kZT) ? 1e-10 : 1e-5; }
inline const char* TypeName(TrsvTestType t) {
  return (t == kST) ? "S" : (t == kDT) ? "D" : (t == kCT) ? "C" : "Z";
}
inline int TypeFam(TrsvTestType t) {
  return t == kST ? opencuda::cublas::kTrsvTS
       : t == kDT ? opencuda::cublas::kTrsvTD
       : t == kCT ? opencuda::cublas::kTrsvTC
                  : opencuda::cublas::kTrsvTZ;
}

// ── 良态三角阵生成（对角 ~U(0.5,1.5)；非对角小值保 κ 温和；固定种子）──────────────
//   只填 uplo 三角；调用方随后毒化非三角（+ UNIT 对角）为 NaN。
inline void GenTriRealD(int n, int lda, int uplo, uint64_t seed, std::vector<double>* A) {
  A->assign((size_t)lda * n, 0.0);
  Rng rng(seed);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const bool in_tri = (uplo == 0) ? (i >= j) : (i <= j);
      if (!in_tri) continue;
      (*A)[(size_t)i + (size_t)j * lda] =
          (i == j) ? rng.Uniform(0.5, 1.5) : rng.Uniform(-0.25, 0.25);
    }
}
inline void GenTriCplxD(int n, int lda, int uplo, uint64_t seed,
                        std::vector<std::complex<double>>* A) {
  A->assign((size_t)lda * n, std::complex<double>(0.0, 0.0));
  Rng rng(seed);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const bool in_tri = (uplo == 0) ? (i >= j) : (i <= j);
      if (!in_tri) continue;
      (*A)[(size_t)i + (size_t)j * lda] =
          (i == j) ? std::complex<double>(rng.Uniform(0.5, 1.5), 0.0)
                   : std::complex<double>(rng.Uniform(-0.25, 0.25), rng.Uniform(-0.25, 0.25));
    }
}
inline void GenRhsD(int n, uint64_t seed, std::vector<double>* b) {
  b->assign(n, 0.0);
  Rng rng(seed);
  for (int i = 0; i < n; ++i) (*b)[i] = rng.Uniform(-1.0, 1.0);
}
inline void GenRhsCplxD(int n, uint64_t seed, std::vector<std::complex<double>>* b) {
  b->assign(n, std::complex<double>(0.0, 0.0));
  Rng rng(seed);
  for (int i = 0; i < n; ++i)
    (*b)[i] = std::complex<double>(rng.Uniform(-1.0, 1.0), rng.Uniform(-1.0, 1.0));
}

// ── CPU 参考求解（fp64 累加；op(A)·x = b；探针 SolveRef* 同源 —— 已对官方钉死）──────
inline bool IsForward(int uplo, int trans) {
  return (uplo == 0 && trans == 0) || (uplo == 1 && trans != 0);
}
inline std::vector<double> SolveRefReal(int n, int lda, int uplo, int trans, int diag,
                                        const std::vector<double>& A,
                                        const std::vector<double>& b) {
  std::vector<double> x(n, 0.0);
  const bool fwd = IsForward(uplo, trans);
  auto elt = [&](int i, int j) -> double {
    const int r = (trans == 0) ? i : j;
    const int c = (trans == 0) ? j : i;
    return A[(size_t)r + (size_t)c * lda];
  };
  if (fwd) {
    for (int i = 0; i < n; ++i) {
      double sum = b[i];
      for (int j = 0; j < i; ++j) sum -= elt(i, j) * x[j];
      x[i] = sum / ((diag == 1) ? 1.0 : elt(i, i));
    }
  } else {
    for (int i = n - 1; i >= 0; --i) {
      double sum = b[i];
      for (int j = i + 1; j < n; ++j) sum -= elt(i, j) * x[j];
      x[i] = sum / ((diag == 1) ? 1.0 : elt(i, i));
    }
  }
  return x;
}
inline std::vector<std::complex<double>> SolveRefCplx(
    int n, int lda, int uplo, int trans, int diag,
    const std::vector<std::complex<double>>& A, const std::vector<std::complex<double>>& b,
    int conj_mode) {
  std::vector<std::complex<double>> x(n);
  const bool fwd = IsForward(uplo, trans);
  auto elt = [&](int i, int j) -> std::complex<double> {
    const int r = (trans == 0) ? i : j;
    const int c = (trans == 0) ? j : i;
    std::complex<double> v = A[(size_t)r + (size_t)c * lda];
    if (trans == 2 && conj_mode) v = std::conj(v);
    return v;
  };
  if (fwd) {
    for (int i = 0; i < n; ++i) {
      std::complex<double> sum = b[i];
      for (int j = 0; j < i; ++j) sum -= elt(i, j) * x[j];
      x[i] = sum / ((diag == 1) ? std::complex<double>(1.0, 0.0) : elt(i, i));
    }
  } else {
    for (int i = n - 1; i >= 0; --i) {
      std::complex<double> sum = b[i];
      for (int j = i + 1; j < n; ++j) sum -= elt(i, j) * x[j];
      x[i] = sum / ((diag == 1) ? std::complex<double>(1.0, 0.0) : elt(i, i));
    }
  }
  return x;
}

// ── 误差度量 + 逐位自洽 ───────────────────────────────────────────────────────────
double RelErrReal(const std::vector<double>& got, const std::vector<double>& ref) {
  double num = 0, den = 0;
  for (size_t i = 0; i < got.size() && i < ref.size(); ++i) {
    num += (got[i] - ref[i]) * (got[i] - ref[i]);
    den += ref[i] * ref[i];
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}
double RelErrCplx(const std::vector<std::complex<double>>& got,
                  const std::vector<std::complex<double>>& ref) {
  double num = 0, den = 0;
  for (size_t i = 0; i < got.size() && i < ref.size(); ++i) {
    num += std::abs(got[i] - ref[i]) * std::abs(got[i] - ref[i]);
    den += std::abs(ref[i]) * std::abs(ref[i]);
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}
bool SmEqualReal(double p, double o) {
  if (std::isnan(p) && std::isnan(o)) return true;
  return p == o;
}
bool SmEqualCplx(std::complex<double> p, std::complex<double> o) {
  if ((std::isnan(p.real()) || std::isnan(p.imag())) &&
      (std::isnan(o.real()) || std::isnan(o.imag())))
    return true;
  return p == o;
}

// ── 被测符号函数指针 typedef（⚠ `(*)args` 不带外层括号 —— SA-0119 坑#5）──────────
#define TRSV_V2(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const T*, int, T*, int);
TRSV_V2(StrsvV2, float)
TRSV_V2(DtrsvV2, double)
TRSV_V2(CtrsvV2, cuComplex)
TRSV_V2(ZtrsvV2, cuDoubleComplex)
#undef TRSV_V2
#define TRSV_64(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const T*, int64_t, T*, int64_t);
TRSV_64(Strsv64, float)
TRSV_64(Dtrsv64, double)
TRSV_64(Ctrsv64, cuComplex)
TRSV_64(Ztrsv64, cuDoubleComplex)
#undef TRSV_64
// v1（cublas.h：char 参数、无 handle、void 返回）。
using StrsvV1Fn = void (*)(char, char, char, int, const float*, int, float*, int);
using DtrsvV1Fn = void (*)(char, char, char, int, const double*, int, double*, int);
using CtrsvV1Fn = void (*)(char, char, char, int, const cuComplex*, int, cuComplex*, int);
using ZtrsvV1Fn = void (*)(char, char, char, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);

inline cublasFillMode_t UploOf(int u) {
  return u == 0 ? CUBLAS_FILL_MODE_LOWER : CUBLAS_FILL_MODE_UPPER;
}
inline cublasOperation_t OpOf(int t) {
  return t == 0 ? CUBLAS_OP_N : (t == 1 ? CUBLAS_OP_T : CUBLAS_OP_C);
}
inline cublasDiagType_t DiagOf(int d) {
  return d == 0 ? CUBLAS_DIAG_NON_UNIT : CUBLAS_DIAG_UNIT;
}

// ── 存储打包（源值 → 存储类型字节）+ 解码（设备回读 → double/complex<double>）──────
// 实数源统一 double（良态生成）；S 存 float / D 存 double。复数 C 存 cuComplex /
// Z 存 cuDoubleComplex。NaN 毒化：实数 NaN→NaN；复数 re/im 各 NaN。
struct TrsvData {
  std::vector<char> bytes;
};
template <typename T>
TrsvData PackVec(const std::vector<T>& v) {
  const char* b = reinterpret_cast<const char*>(v.data());
  return TrsvData{std::vector<char>(b, b + v.size() * sizeof(T))};
}
// 实数打包（double 源；NaN 保留）。毒化位由调用方先置 NaN。
inline TrsvData PackRealD(TrsvTestType t, const std::vector<double>& src) {
  if (t == kST) {
    std::vector<float> v(src.size());
    for (size_t i = 0; i < src.size(); ++i)
      v[i] = std::isnan(src[i]) ? NanF() : (float)src[i];
    return PackVec(v);
  }
  return PackVec(src);  // D：double 原样（NaN 保留）
}
inline TrsvData PackCplxD(TrsvTestType t, const std::vector<std::complex<double>>& src) {
  if (t == kCT) {
    std::vector<cuComplex> v(src.size());
    for (size_t i = 0; i < src.size(); ++i)
      v[i] = CF(std::isnan(src[i].real()) ? NanF() : (float)src[i].real(),
                std::isnan(src[i].imag()) ? NanF() : (float)src[i].imag());
    return PackVec(v);
  }
  std::vector<cuDoubleComplex> v(src.size());
  for (size_t i = 0; i < src.size(); ++i)
    v[i] = CZ(src[i].real(), src[i].imag());  // Z：double 原样（NaN 保留）
  return PackVec(v);
}
inline void DecodeRealD(TrsvTestType t, const std::vector<char>& bytes, int n,
                        std::vector<double>* out) {
  out->assign(n, 0.0);
  if (t == kST) {
    const float* p = reinterpret_cast<const float*>(bytes.data());
    for (int i = 0; i < n; ++i) (*out)[i] = p[i];
  } else {
    const double* p = reinterpret_cast<const double*>(bytes.data());
    for (int i = 0; i < n; ++i) (*out)[i] = p[i];
  }
}
inline void DecodeCplxD(TrsvTestType t, const std::vector<char>& bytes, int n,
                        std::vector<std::complex<double>>* out) {
  out->assign(n, std::complex<double>(0.0, 0.0));
  if (t == kCT) {
    const cuComplex* p = reinterpret_cast<const cuComplex*>(bytes.data());
    for (int i = 0; i < n; ++i) (*out)[i] = std::complex<double>(p[i].x, p[i].y);
  } else {
    const cuDoubleComplex* p = reinterpret_cast<const cuDoubleComplex*>(bytes.data());
    for (int i = 0; i < n; ++i) (*out)[i] = std::complex<double>(p[i].x, p[i].y);
  }
}

// ── 调用分派（fn = ProdSym/OffSym 的 void*；按类型 + 变体 cast）──────────────────
inline cublasStatus_t CallTrsv(TrsvTestType t, void* fn, cublasHandle_t h, int uplo, int trans,
                               int diag, int n, const void* A, int lda, void* x, int incx,
                               bool use64) {
  if (use64) {
    switch (t) {
      case kST:
        return ((Strsv64Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const float*)A, lda,
                               (float*)x, incx);
      case kDT:
        return ((Dtrsv64Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const double*)A, lda,
                               (double*)x, incx);
      case kCT:
        return ((Ctrsv64Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const cuComplex*)A,
                               lda, (cuComplex*)x, incx);
      default:
        return ((Ztrsv64Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n,
                               (const cuDoubleComplex*)A, lda, (cuDoubleComplex*)x, incx);
    }
  }
  switch (t) {
    case kST:
      return ((StrsvV2Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const float*)A, lda,
                             (float*)x, incx);
    case kDT:
      return ((DtrsvV2Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const double*)A, lda,
                             (double*)x, incx);
    case kCT:
      return ((CtrsvV2Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const cuComplex*)A,
                             lda, (cuComplex*)x, incx);
    default:
      return ((ZtrsvV2Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n,
                             (const cuDoubleComplex*)A, lda, (cuDoubleComplex*)x, incx);
  }
}

std::string TrsvSymbolName(TrsvTestType t, bool use64) {
  return std::string("cublas") + TypeName(t) + (use64 ? "trsv_v2_64" : "trsv_v2");
}

// ── trsv 数值 runner（in-place：x 既读（b）既写（解）；返回产物调用次数 = 2）──────
//   A：良态三角（对角 ~U(0.5,1.5)）；非三角 + UNIT 对角 → NaN 毒化（未读判据）。
//   产物 vs CPU 参考（容差）+ 产物 vs 官方（容差）+ 跨运行逐位自洽。
int RunTrsvCase(cublasHandle_t h, TrsvTestType t, int uplo, int trans, int diag, int n, int lda,
                uint64_t seed, bool use64, int* failures) {
  const char* tag = use64 ? "trsv64" : "trsv";
  // 生成良态三角 + 毒化非三角（+ UNIT 对角）。
  std::vector<double> A_r;
  std::vector<std::complex<double>> A_c;
  std::vector<double> b_r;
  std::vector<std::complex<double>> b_c;
  std::vector<char> A_bytes, b_bytes;
  if (TypeIsCplx(t)) {
    GenTriCplxD(n, lda, uplo, seed, &A_c);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        const bool in = (uplo == 0) ? (i >= j) : (i <= j);
        if (!in || (i == j && diag == 1))
          A_c[(size_t)i + (size_t)j * lda] = std::complex<double>(NanD(), NanD());
      }
    GenRhsCplxD(n, seed + 7, &b_c);
    TrsvData pa = PackCplxD(t, A_c), pb = PackCplxD(t, b_c);
    A_bytes = pa.bytes;
    b_bytes = pb.bytes;
  } else {
    GenTriRealD(n, lda, uplo, seed, &A_r);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        const bool in = (uplo == 0) ? (i >= j) : (i <= j);
        if (!in || (i == j && diag == 1)) A_r[(size_t)i + (size_t)j * lda] = NanD();
      }
    GenRhsD(n, seed + 7, &b_r);
    TrsvData pa = PackRealD(t, A_r), pb = PackRealD(t, b_r);
    A_bytes = pa.bytes;
    b_bytes = pb.bytes;
  }
  // 参考（解码存储值；只读三角内 / 非毒化对角）。复数 trans=C 用 conj 参考（官方钉死）。
  std::vector<double> ref_r;
  std::vector<std::complex<double>> ref_c;
  if (TypeIsCplx(t)) {
    ref_c = SolveRefCplx(n, lda, uplo, trans, diag, A_c, b_c, 1);
  } else {
    ref_r = SolveRefReal(n, lda, uplo, trans, diag, A_r, b_r);
  }
  // 设备缓冲（产物 / 官方独立 x —— trsv 的 x 既读既写）。
  DevBuf ab, xpb, xob;
  if (!ab.Put(A_bytes.data(), A_bytes.size()) || !xpb.Put(b_bytes.data(), b_bytes.size()) ||
      !xob.Put(b_bytes.data(), b_bytes.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 设备缓冲建败\n", tag, TypeName(t));
    return 0;
  }
  const std::string sname = TrsvSymbolName(t, use64);
  void* prod_fn = ProdSym(sname.c_str());
  void* off_fn = OffSym(sname.c_str());
  if (prod_fn == nullptr || off_fn == nullptr) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 符号缺失 prod=%p off=%p\n", tag, TypeName(t), prod_fn,
                 off_fn);
    return 0;
  }
  const int es = TypeElemSize(t);
  const cublasStatus_t rc_p =
      CallTrsv(t, prod_fn, h, uplo, trans, diag, n, DPc(ab.ptr), lda, DPw(xpb.ptr), 1, use64);
  SyncDefault();
  std::vector<char> xback((size_t)n * es, 0);
  if (!xpb.Get(xback.data(), xback.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 产物读回失败\n", tag, TypeName(t));
    return 1;
  }
  const cublasStatus_t rc_o =
      CallTrsv(t, off_fn, h, uplo, trans, diag, n, DPc(ab.ptr), lda, DPw(xob.ptr), 1, use64);
  SyncDefault();
  std::vector<char> xback_o((size_t)n * es, 0);
  if (!xob.Get(xback_o.data(), xback_o.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 官方读回失败\n", tag, TypeName(t));
    return 1;
  }
  const double rtol = TypeRtol(t);
  if (TypeIsCplx(t)) {
    std::vector<std::complex<double>> got_p, got_o;
    DecodeCplxD(t, xback, n, &got_p);
    DecodeCplxD(t, xback_o, n, &got_o);
    const double e_ref = RelErrCplx(got_p, ref_c);
    const double e_off = RelErrCplx(got_p, got_o);
    if (rc_p != CUBLAS_STATUS_SUCCESS || !(e_ref <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s u%d t%d d%d vs ref] rc=%d e=%.3e rtol=%.0e\n", tag,
                   TypeName(t), uplo, trans, diag, (int)rc_p, e_ref, rtol);
    }
    if (rc_o != CUBLAS_STATUS_SUCCESS || !(e_off <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s vs off] rc_o=%d e=%.3e\n", tag, TypeName(t), (int)rc_o,
                   e_off);
    }
    // 跨运行逐位自洽（重传 b → 再调产物 → SmEqual）。
    xpb.Upload(b_bytes.data(), b_bytes.size());
    CallTrsv(t, prod_fn, h, uplo, trans, diag, n, DPc(ab.ptr), lda, DPw(xpb.ptr), 1, use64);
    SyncDefault();
    std::vector<char> xback2((size_t)n * es, 0);
    xpb.Get(xback2.data(), xback2.size());
    std::vector<std::complex<double>> g1, g2;
    DecodeCplxD(t, xback, n, &g1);
    DecodeCplxD(t, xback2, n, &g2);
    for (int i = 0; i < n; ++i)
      if (!SmEqualCplx(g1[i], g2[i])) {
        ++*failures;
        std::fprintf(stderr, "    [%s %s] 自洽失败 x[%d]\n", tag, TypeName(t), i);
        break;
      }
  } else {
    std::vector<double> got_p, got_o;
    DecodeRealD(t, xback, n, &got_p);
    DecodeRealD(t, xback_o, n, &got_o);
    const double e_ref = RelErrReal(got_p, ref_r);
    const double e_off = RelErrReal(got_p, got_o);
    if (rc_p != CUBLAS_STATUS_SUCCESS || !(e_ref <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s u%d t%d d%d vs ref] rc=%d e=%.3e rtol=%.0e\n", tag,
                   TypeName(t), uplo, trans, diag, (int)rc_p, e_ref, rtol);
    }
    if (rc_o != CUBLAS_STATUS_SUCCESS || !(e_off <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s vs off] rc_o=%d e=%.3e\n", tag, TypeName(t), (int)rc_o,
                   e_off);
    }
    xpb.Upload(b_bytes.data(), b_bytes.size());
    CallTrsv(t, prod_fn, h, uplo, trans, diag, n, DPc(ab.ptr), lda, DPw(xpb.ptr), 1, use64);
    SyncDefault();
    std::vector<char> xback2((size_t)n * es, 0);
    xpb.Get(xback2.data(), xback2.size());
    std::vector<double> g1, g2;
    DecodeRealD(t, xback, n, &g1);
    DecodeRealD(t, xback2, n, &g2);
    for (int i = 0; i < n; ++i)
      if (!SmEqualReal(g1[i], g2[i])) {
        ++*failures;
        std::fprintf(stderr, "    [%s %s] 自洽失败 x[%d]\n", tag, TypeName(t), i);
        break;
      }
  }
  return 2;  // 产物调用次数 = 2（数值 + 自洽）
}

// ── 退化路由小工具：产物/官方同输入 → rc 一致 + 指定原因计数 +1 + local 不动 ────
void RunRouteTrsv(const TrsvHooks& hooks, const char* name, int reason,
                  const std::function<cublasStatus_t()>& prod_call,
                  const std::function<cublasStatus_t()>& off_call, int* failures) {
  const TrsvSnapshot before = SnapshotHooks(hooks);
  const cublasStatus_t rc_p = prod_call();
  const cublasStatus_t rc_o = off_call();
  const TrsvSnapshot after = SnapshotHooks(hooks);
  if (rc_p != rc_o) {
    ++*failures;
    std::fprintf(stderr, "    [route %s] rc 不一致：产物=%d 官方=%d\n", name, (int)rc_p, (int)rc_o);
  }
  const unsigned long long d_reject =
      after.reject[static_cast<size_t>(reason)] - before.reject[static_cast<size_t>(reason)];
  if (d_reject != 1) {
    ++*failures;
    std::fprintf(stderr, "    [route %s] reason=%d 计数 Δ=%llu（期望 1）\n", name, reason, d_reject);
  }
  if (after.local != before.local) {
    ++*failures;
    std::fprintf(stderr, "    [route %s] local 动了（%llu → %llu）\n", name, before.local,
                 after.local);
  }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 用例 1：trsv 容差（4 类型 × uplo×trans×diag 代表组合 × _v2 + S _v2_64）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsvFamily, TrsvTolerance) {
  TrsvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 6, lda = 7;
  uint64_t seed = 100;
  // S：L/N/NON_UNIT + U/T/UNIT + L/T/NON_UNIT + U/N/UNIT。
  RunTrsvCase(h, kST, 0, 0, 0, n, lda, seed++, false, &failures);
  RunTrsvCase(h, kST, 1, 1, 1, n, lda, seed++, false, &failures);
  RunTrsvCase(h, kST, 0, 1, 0, n, lda, seed++, false, &failures);
  RunTrsvCase(h, kST, 1, 0, 1, n, lda, seed++, false, &failures);
  // D：L/N/NON_UNIT + U/T/UNIT。
  RunTrsvCase(h, kDT, 0, 0, 0, n, lda, seed++, false, &failures);
  RunTrsvCase(h, kDT, 1, 1, 1, n, lda, seed++, false, &failures);
  // C：L/N/NON_UNIT + U/T/UNIT + L/C/NON_UNIT（共轭转置）。
  RunTrsvCase(h, kCT, 0, 0, 0, n, lda, seed++, false, &failures);
  RunTrsvCase(h, kCT, 1, 1, 1, n, lda, seed++, false, &failures);
  RunTrsvCase(h, kCT, 0, 2, 0, n, lda, seed++, false, &failures);
  // Z：L/N/NON_UNIT + U/C/UNIT。
  RunTrsvCase(h, kZT, 0, 0, 0, n, lda, seed++, false, &failures);
  RunTrsvCase(h, kZT, 1, 2, 1, n, lda, seed++, false, &failures);
  // S _v2_64：L/N/NON_UNIT。
  RunTrsvCase(h, kST, 0, 0, 0, n, lda, seed++, true, &failures);

  // 钩子 Δ：12 case × 2 产物调用（数值 + 自洽）= 24 local。分类型：
  //   S 5 case（4 v2 + 1 v2_64）×2=10；D 2×2=4；C 3×2=6；Z 2×2=4。
  const TrsvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 24 || snap.s != 10 || snap.d != 4 || snap.c != 6 || snap.z != 4) {
    ++failures;
    std::fprintf(stderr,
                 "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 24/10/4/6/4）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 2：复数 trans=C = 共轭转置 A^H（双解释对照：产物 vs 官方 + vs conj/noconj）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsvFamily, TransCComplexIsConjugateTranspose) {
  TrsvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 6, lda = 7;
  for (int t = 0; t < 2; ++t) {  // 0=C, 1=Z
    const TrsvTestType tt = (t == 0) ? kCT : kZT;
    for (int uplo = 0; uplo < 2; ++uplo) {
      const uint64_t seed = 500 + (uint64_t)t * 50 + (uint64_t)uplo;
      std::vector<std::complex<double>> A, b;
      GenTriCplxD(n, lda, uplo, seed, &A);
      GenRhsCplxD(n, seed + 3, &b);
      // 双解释参考：conj（共轭转置 A^H）vs noconj（仅转置）。
      const std::vector<std::complex<double>> ref_conj =
          SolveRefCplx(n, lda, uplo, 2, 0, A, b, 1);
      const std::vector<std::complex<double>> ref_noconj =
          SolveRefCplx(n, lda, uplo, 2, 0, A, b, 0);
      TrsvData pa = PackCplxD(tt, A), pb = PackCplxD(tt, b);
      DevBuf ab, xpb, xob;
      if (!ab.Put(pa.bytes.data(), pa.bytes.size()) ||
          !xpb.Put(pb.bytes.data(), pb.bytes.size()) ||
          !xob.Put(pb.bytes.data(), pb.bytes.size())) {
        ++failures;
        continue;
      }
      const std::string sname = TrsvSymbolName(tt, false);
      void* prod_fn = ProdSym(sname.c_str());
      void* off_fn = OffSym(sname.c_str());
      if (prod_fn == nullptr || off_fn == nullptr) { ++failures; continue; }
      CallTrsv(tt, prod_fn, h, uplo, 2, 0, n, DPc(ab.ptr), lda, DPw(xpb.ptr), 1, false);
      SyncDefault();
      CallTrsv(tt, off_fn, h, uplo, 2, 0, n, DPc(ab.ptr), lda, DPw(xob.ptr), 1, false);
      SyncDefault();
      const int es = TypeElemSize(tt);
      std::vector<char> xback((size_t)n * es, 0), xback_o((size_t)n * es, 0);
      xpb.Get(xback.data(), xback.size());
      xob.Get(xback_o.data(), xback_o.size());
      std::vector<std::complex<double>> got_p, got_o;
      DecodeCplxD(tt, xback, n, &got_p);
      DecodeCplxD(tt, xback_o, n, &got_o);
      const double e_conj = RelErrCplx(got_p, ref_conj);
      const double e_noconj = RelErrCplx(got_p, ref_noconj);
      const double e_off = RelErrCplx(got_p, got_o);
      const double rtol = TypeRtol(tt);
      // 钉死：产物 ≈ conj 参考（≪ noconj）且 ≈ 官方。
      if (!(e_conj <= rtol)) {
        ++failures;
        std::fprintf(stderr, "    [transC %s u%d] vs conj e=%.3e（rtol=%.0e）\n", TypeName(tt),
                     uplo, e_conj, rtol);
      }
      if (!(e_conj < e_noconj * 0.5)) {
        ++failures;
        std::fprintf(stderr, "    [transC %s u%d] conj/noconj 未分离 e_conj=%.3e e_noconj=%.3e\n",
                     TypeName(tt), uplo, e_conj, e_noconj);
      }
      if (!(e_off <= rtol)) {
        ++failures;
        std::fprintf(stderr, "    [transC %s u%d] vs off e=%.3e\n", TypeName(tt), uplo, e_off);
      }
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 3：退化路由（探针实证官方健康 → 转发 + 计数 + rc 一致 + local 不动）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsvFamily, ForwardDegenerateRouting) {
  TrsvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  if (OffSym("cublasStrsv_v2") == nullptr) SKIP_TEST("官方 Strsv_v2 缺失");
  hooks.reset();
  int failures = 0;

  const int n = 4, lda = 5;
  std::vector<float> hA((size_t)lda * n + 8, 1.0f), hx(n + 4, 1.0f);
  DevBuf ab, xpb, xob;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(xpb.Put(hx.data(), hx.size() * 4));
  ASSERT_TRUE(xob.Put(hx.data(), hx.size() * 4));
  void* Sv = ProdSym("cublasStrsv_v2");
  void* Sv_off = OffSym("cublasStrsv_v2");
  ASSERT_TRUE(Sv && Sv_off);
  const float* A = (const float*)DPc(ab.ptr);
  float* XP = (float*)DPw(xpb.ptr);
  float* XO = (float*)DPw(xob.ptr);

  // ① n=0（shape_nonpositive；官方 rc=0 no-op）。
  RunRouteTrsv(hooks, "n0", kTrsvRejectShapeNonPositive,
               [&] { return ((StrsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 0, A, lda, XP, 1); },
               [&] { return ((StrsvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 0, A, lda, XO, 1); },
               &failures);
  // ② n=-1（shape_nonpositive；官方 rc=7 XERBLA）。
  RunRouteTrsv(hooks, "nNeg", kTrsvRejectShapeNonPositive,
               [&] { return ((StrsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, -1, A, lda, XP, 1); },
               [&] { return ((StrsvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, -1, A, lda, XO, 1); },
               &failures);
  // ③ uplo=7（uplo_invalid；官方 rc=7）。
  RunRouteTrsv(hooks, "uplo7", kTrsvRejectUploInvalid,
               [&] { return ((StrsvV2Fn)Sv)(h, (cublasFillMode_t)7, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, A, lda, XP, 1); },
               [&] { return ((StrsvV2Fn)Sv_off)(h, (cublasFillMode_t)7, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, A, lda, XO, 1); },
               &failures);
  // ④ uplo=FULL=2（uplo_invalid；官方 rc=7）。
  RunRouteTrsv(hooks, "uploFull", kTrsvRejectUploInvalid,
               [&] { return ((StrsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_FULL, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, A, lda, XP, 1); },
               [&] { return ((StrsvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_FULL, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, A, lda, XO, 1); },
               &failures);
  // ⑤ trans=7（trans_invalid；官方 rc=7）。
  RunRouteTrsv(hooks, "trans7", kTrsvRejectTransInvalid,
               [&] { return ((StrsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, (cublasOperation_t)7, CUBLAS_DIAG_NON_UNIT, n, A, lda, XP, 1); },
               [&] { return ((StrsvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, (cublasOperation_t)7, CUBLAS_DIAG_NON_UNIT, n, A, lda, XO, 1); },
               &failures);
  // ⑥ diag=7（diag_invalid；官方 rc=7；cuBLAS 无 'D'）。
  RunRouteTrsv(hooks, "diag7", kTrsvRejectDiagInvalid,
               [&] { return ((StrsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, (cublasDiagType_t)7, n, A, lda, XP, 1); },
               [&] { return ((StrsvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, (cublasDiagType_t)7, n, A, lda, XO, 1); },
               &failures);
  // ⑦ lda=2 < n（leading_dim；官方 rc=7）。
  RunRouteTrsv(hooks, "ldaBad", kTrsvRejectLeadingDim,
               [&] { return ((StrsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, A, 2, XP, 1); },
               [&] { return ((StrsvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, A, 2, XO, 1); },
               &failures);
  // ⑧ incx=0（inc_not_one；官方 rc=7 XERBLA）。
  RunRouteTrsv(hooks, "incx0", kTrsvRejectIncNotOne,
               [&] { return ((StrsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, A, lda, XP, 0); },
               [&] { return ((StrsvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, A, lda, XO, 0); },
               &failures);
  // ⑨ incx=2（inc_not_one；官方 rc=0 真 stride —— 本地拒绝转发；只断言 rc + 计数）。
  RunRouteTrsv(hooks, "incx2", kTrsvRejectIncNotOne,
               [&] { return ((StrsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, A, lda, XP, 2); },
               [&] { return ((StrsvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, A, lda, XO, 2); },
               &failures);

  // ⚠ NULL 数据指针（官方 rc=0 no-op）**不进共享套件的值断言**（沿 SA-0117/0120
  //   纪律）；null_pointer 准入路由由探针 + 计数枚举契约承担（诚实标注报告 §8）。
  // 钩子 Δ：local 不动；uplo×2 + trans×1 + diag×1 + shape×2 + inc×2 + lda×1 = 9。
  const TrsvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu（期望 0 —— 全部转发）\n", snap.local);
  }
  const unsigned long long expect_reject[kTrsvReasonCount] = {
      0, 0, 2, 1, 1, 2, 2, 1, 0, 0, 0};
  for (int i = 0; i < kTrsvReasonCount; ++i) {
    if (snap.reject[static_cast<size_t>(i)] != expect_reject[i]) {
      ++failures;
      std::fprintf(stderr, "    [hooks] reject[%s]=%llu（期望 %llu）\n",
                   opencuda::cublas::TrsvRejectReasonName(i),
                   snap.reject[static_cast<size_t>(i)], expect_reject[i]);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 4：NULL handle（rc=1 不崩 —— 探针；与 trmv/symv/gbmv 同）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsvFamily, NullHandleForward) {
  TrsvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 3, lda = 4;
  std::vector<float> hA((size_t)lda * n, 1.0f), hx(n, 1.0f);
  DevBuf ab, xpb, xob;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(xpb.Put(hx.data(), hx.size() * 4));
  ASSERT_TRUE(xob.Put(hx.data(), hx.size() * 4));
  void* Sv = ProdSym("cublasStrsv_v2");
  void* Sv_off = OffSym("cublasStrsv_v2");
  ASSERT_TRUE(Sv && Sv_off);

  RunRouteTrsv(hooks, "nullhandle", kTrsvRejectNullHandle,
               [&] { return ((StrsvV2Fn)Sv)(nullptr, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, (const float*)DPc(ab.ptr), lda, (float*)DPw(xpb.ptr), 1); },
               [&] { return ((StrsvV2Fn)Sv_off)(nullptr, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, (const float*)DPc(ab.ptr), lda, (float*)DPw(xob.ptr), 1); },
               &failures);
  const TrsvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 0 || snap.reject[kTrsvRejectNullHandle] != 1) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu null_handle=%llu（期望 0/1）\n", snap.local,
                 snap.reject[kTrsvRejectNullHandle]);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 5：v1 legacy vs CPU 参考（不调官方 v1 —— 沿 SA-0120 纪律；4 符号）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsvFamily, V1CpuRef) {
  TrsvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  int failures = 0;

  const int n = 5, lda = 6;
  // S('l','n','n') 下三角前代。
  {
    std::vector<double> A, b;
    GenTriRealD(n, lda, 0, 7000, &A);
    GenRhsD(n, 7001, &b);
    std::vector<double> ref = SolveRefReal(n, lda, 0, 0, 0, A, b);
    TrsvData pa = PackRealD(kST, A), pb = PackRealD(kST, b);
    DevBuf ab, xb;
    ASSERT_TRUE(ab.Put(pa.bytes.data(), pa.bytes.size()));
    ASSERT_TRUE(xb.Put(pb.bytes.data(), pb.bytes.size()));
    void* fn = ProdSym("cublasStrsv");
    ASSERT_TRUE(fn != nullptr);
    ((StrsvV1Fn)fn)('l', 'n', 'n', n, (const float*)DPc(ab.ptr), lda, (float*)DPw(xb.ptr), 1);
    SyncDefault();
    std::vector<char> xback((size_t)n * 4, 0);
    ASSERT_TRUE(xb.Get(xback.data(), xback.size()));
    std::vector<double> got;
    DecodeRealD(kST, xback, n, &got);
    const double e = RelErrReal(got, ref);
    if (!(e <= 1e-5)) { ++failures; std::fprintf(stderr, "    [v1 S] e=%.3e\n", e); }
  }
  // D('u','t','n') 上三角回代（trans=T）。
  {
    std::vector<double> A, b;
    GenTriRealD(n, lda, 1, 7100, &A);
    GenRhsD(n, 7101, &b);
    std::vector<double> ref = SolveRefReal(n, lda, 1, 1, 0, A, b);
    TrsvData pa = PackRealD(kDT, A), pb = PackRealD(kDT, b);
    DevBuf ab, xb;
    ASSERT_TRUE(ab.Put(pa.bytes.data(), pa.bytes.size()));
    ASSERT_TRUE(xb.Put(pb.bytes.data(), pb.bytes.size()));
    void* fn = ProdSym("cublasDtrsv");
    ASSERT_TRUE(fn != nullptr);
    ((DtrsvV1Fn)fn)('u', 't', 'n', n, (const double*)DPc(ab.ptr), lda, (double*)DPw(xb.ptr), 1);
    SyncDefault();
    std::vector<char> xback((size_t)n * 8, 0);
    ASSERT_TRUE(xb.Get(xback.data(), xback.size()));
    std::vector<double> got;
    DecodeRealD(kDT, xback, n, &got);
    const double e = RelErrReal(got, ref);
    if (!(e <= 1e-10)) { ++failures; std::fprintf(stderr, "    [v1 D] e=%.3e\n", e); }
  }
  // C('l','n','n') 下三角前代（复数）。
  {
    std::vector<std::complex<double>> A, b;
    GenTriCplxD(n, lda, 0, 7200, &A);
    GenRhsCplxD(n, 7201, &b);
    std::vector<std::complex<double>> ref = SolveRefCplx(n, lda, 0, 0, 0, A, b, 1);
    TrsvData pa = PackCplxD(kCT, A), pb = PackCplxD(kCT, b);
    DevBuf ab, xb;
    ASSERT_TRUE(ab.Put(pa.bytes.data(), pa.bytes.size()));
    ASSERT_TRUE(xb.Put(pb.bytes.data(), pb.bytes.size()));
    void* fn = ProdSym("cublasCtrsv");
    ASSERT_TRUE(fn != nullptr);
    ((CtrsvV1Fn)fn)('l', 'n', 'n', n, (const cuComplex*)DPc(ab.ptr), lda, (cuComplex*)DPw(xb.ptr), 1);
    SyncDefault();
    std::vector<char> xback((size_t)n * 8, 0);
    ASSERT_TRUE(xb.Get(xback.data(), xback.size()));
    std::vector<std::complex<double>> got;
    DecodeCplxD(kCT, xback, n, &got);
    const double e = RelErrCplx(got, ref);
    if (!(e <= 1e-5)) { ++failures; std::fprintf(stderr, "    [v1 C] e=%.3e\n", e); }
  }
  // Z('u','c','n') 上三角共轭转置（复数 trans=C）。
  {
    std::vector<std::complex<double>> A, b;
    GenTriCplxD(n, lda, 1, 7300, &A);
    GenRhsCplxD(n, 7301, &b);
    std::vector<std::complex<double>> ref = SolveRefCplx(n, lda, 1, 2, 0, A, b, 1);
    TrsvData pa = PackCplxD(kZT, A), pb = PackCplxD(kZT, b);
    DevBuf ab, xb;
    ASSERT_TRUE(ab.Put(pa.bytes.data(), pa.bytes.size()));
    ASSERT_TRUE(xb.Put(pb.bytes.data(), pb.bytes.size()));
    void* fn = ProdSym("cublasZtrsv");
    ASSERT_TRUE(fn != nullptr);
    ((ZtrsvV1Fn)fn)('u', 'c', 'n', n, (const cuDoubleComplex*)DPc(ab.ptr), lda, (cuDoubleComplex*)DPw(xb.ptr), 1);
    SyncDefault();
    std::vector<char> xback((size_t)n * 16, 0);
    ASSERT_TRUE(xb.Get(xback.data(), xback.size()));
    std::vector<std::complex<double>> got;
    DecodeCplxD(kZT, xback, n, &got);
    const double e = RelErrCplx(got, ref);
    if (!(e <= 1e-10)) { ++failures; std::fprintf(stderr, "    [v1 Z] e=%.3e\n", e); }
  }
  // 钩子 Δ：4 次 local（s/d/c/z 各 1）。
  const TrsvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 4 || snap.s != 1 || snap.d != 1 || snap.c != 1 || snap.z != 1) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 4/1/1/1/1）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 6：binding（12 符号在产物 .dynsym 全部 STB_GLOBAL + defined —— W→T 证明）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsvFamily, BindingAll12AreGlobal) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  const std::string path = ProductPath();
  static const char* const kNames[12] = {
      "cublasStrsv", "cublasStrsv_v2", "cublasStrsv_v2_64",
      "cublasDtrsv", "cublasDtrsv_v2", "cublasDtrsv_v2_64",
      "cublasCtrsv", "cublasCtrsv_v2", "cublasCtrsv_v2_64",
      "cublasZtrsv", "cublasZtrsv_v2", "cublasZtrsv_v2_64",
  };
  int global_defined = 0;
  for (const char* name : kNames) {
    const auto info = QueryDynamicSymbol(path, name);
    if (info.binding == SymbolBinding::kGlobal && info.defined) ++global_defined;
  }
  EXPECT_EQ(global_defined, 12);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 7：reset 全清零
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsvFamily, ResetZeroesAllCounters) {
  TrsvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  // 制造计数：1 次 local（S 合法）+ 1 次拒绝（n=0）。
  const int n = 3, lda = 4;
  std::vector<float> hA((size_t)lda * n, 1.0f), hx(n, 1.0f);
  DevBuf ab, xb;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(xb.Put(hx.data(), hx.size() * 4));
  void* Sv = ProdSym("cublasStrsv_v2");
  ASSERT_TRUE(Sv != nullptr);
  ((StrsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n,
                  (const float*)DPc(ab.ptr), lda, (float*)DPw(xb.ptr), 1);
  SyncDefault();
  ((StrsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 0,
                  (const float*)DPc(ab.ptr), lda, (float*)DPw(xb.ptr), 1);
  SyncDefault();
  TrsvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 1 || snap.s != 1 || snap.reject[kTrsvRejectShapeNonPositive] != 1) {
    ++failures;
    std::fprintf(stderr, "    [reset 前] local=%llu s=%llu shape=%llu（期望 1/1/1）\n", snap.local,
                 snap.s, snap.reject[kTrsvRejectShapeNonPositive]);
  }

  hooks.reset();
  snap = SnapshotHooks(hooks);
  bool all_zero = (snap.local == 0 && snap.s == 0 && snap.d == 0 && snap.c == 0 && snap.z == 0);
  for (int i = 0; i < kTrsvReasonCount; ++i) {
    if (snap.reject[static_cast<size_t>(i)] != 0) all_zero = false;
  }
  if (!all_zero) {
    ++failures;
    std::fprintf(stderr, "    [reset 后] 有计数未清零\n");
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 8：枚举契约（11 条名字 + 顺序钉死；越界防御）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsvFamily, ReasonEnumLayoutIsStable) {
  TrsvHooks hooks;
  std::string err;
  if (!ResolveTrsvHooks(&hooks, &err)) SKIP_TEST(err);
  static const char* const kExpect[kTrsvReasonCount] = {
      "null_handle",
      "null_pointer",
      "uplo_invalid",
      "trans_invalid",
      "diag_invalid",
      "shape_nonpositive",
      "inc_not_one",
      "leading_dim",
      "dim_too_large",
      "stream",
      "driver_launch",
  };
  int failures = 0;
  for (int i = 0; i < kTrsvReasonCount; ++i) {
    if (std::strcmp(opencuda::cublas::TrsvRejectReasonName(i), kExpect[i]) != 0) {
      ++failures;
      std::fprintf(stderr, "    [enum] #%d = %s（期望 %s）\n", i,
                   opencuda::cublas::TrsvRejectReasonName(i), kExpect[i]);
    }
  }
  if (hooks.reject(-1) != 0 || hooks.reject(kTrsvReasonCount) != 0) {
    ++failures;
    std::fprintf(stderr, "    [enum] 越界计数非 0\n");
  }
  EXPECT_EQ(failures, 0);
}
