// OpenCuda · 单元测试 · LU/QR batched 族（(S|D|C|Z){getrf,getri,getrs}Batched · SA-0125）
//
// 任务：T-cublas-v1-lu-qr-batched · SA-0125（阶段 3 攻坚难尾第二批：12 符号 W→T）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   SA-0125 给 12 个 W 符号加强定义（本地 = 新内核 lu_batched_kernel.cu，一矩阵一
//   线程 grid-stride；矩阵内串行递推）。
//   → 数值容差：getrf（LU+P+info vs CPU 参照 + vs 官方 + 跨运行逐位）；getri（链式
//     逆 vs CPU 参照 + 模型 A@Ainv≈I）；getrs（链式解 trans=N/T/C vs CPU 参照 + 模型
//     A^(T/H)@X=B）。容差（探针标定）：fp32（S/C）rtol=1e-5 / fp64（D/Z）rtol=1e-10。
//   → **getrs info = host 标量**（info[0]=0；info[1] 保持初值 —— 钉死标量契约）。
//   → **getri C==A 混叠 → 转发**（aliasing 计数 +1，local 不动，rc 一致）。
//   → 退化路由（官方健康 → 转发 + 计数 + rc 一致 + local 不动）：n0/nNeg/ldasmall/
//     batch0/batchNeg/nullA/nullInfo/trans7/nrhs0。
//   → binding：12 符号在产物 .dynsym 全部 STB_GLOBAL + defined（W→T 证明）。
//   → 计数行为：reset 全清零；11 条枚举名字 + 顺序钉死（含越界防御）。
//
// ── 排除出共享套件的路径（§9.2.1#3 + 红线 D；探针证据在 ~/sa0125/out/）────────
//   * getrs device info（官方段错误 —— min_getrs CONFIG=0/1/2 实证）→ 不进共享套件；
//   * NULL 条目 / 奇异 inf/nan 值断言（无意义）→ 只断言 rc + 计数；
//   * 官方会崩的路径（getrs device info）一进程一 case 隔离探针，不进本文件。
//
// ── 硬规矩对照（§9.2.1 + SA-0124 十坑）──────────────────────────────────────────
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁；
//   * BLAS 向量永远设备缓冲；batched 指针数组 = 设备数组（设备指针）；
//   * 读回缓冲 ≤ 分配宽度（坑#3）；复数用对生成器/打包（坑#4）；
//   * **良态对角占优矩阵**（保证非奇异；κ 温和）—— LU 病态 κ·eps 放大会假红；
//   * getrs info = host 标量（本文件核心契约之一）。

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
#include "libcudart/cublas/cublas_luqr_stats.h"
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

constexpr int kLuqrReasonCount = opencuda::cublas::kLuqrRejectReasonCount;
using opencuda::cublas::kLuqrRejectNullHandle;
using opencuda::cublas::kLuqrRejectShapeNonPositive;
using opencuda::cublas::kLuqrRejectLeadingDim;
using opencuda::cublas::kLuqrRejectBatchNonPositive;
using opencuda::cublas::kLuqrRejectNullPointer;
using opencuda::cublas::kLuqrRejectTransInvalid;
using opencuda::cublas::kLuqrRejectNrhsNonPositive;
using opencuda::cublas::kLuqrRejectStream;
using opencuda::cublas::kLuqrRejectDeviceArray;
using opencuda::cublas::kLuqrRejectAliasing;
using opencuda::cublas::kLuqrRejectDriverLaunch;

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

struct LuqrHooks {
  CountFn reject = nullptr;
  TotalFn local = nullptr;
  TotalFn s = nullptr, d = nullptr, c = nullptr, z = nullptr;
  ResetFn reset = nullptr;
};
struct LuqrSnapshot {
  unsigned long long local = 0;
  unsigned long long s = 0, d = 0, c = 0, z = 0;
  std::vector<unsigned long long> reject;
};

bool ResolveLuqrHooks(LuqrHooks* h, std::string* err) {
  h->reject = (CountFn)ProdSym("opencuda_cublas_luqr_reject_count");
  h->local = (TotalFn)ProdSym("opencuda_cublas_luqr_local_count");
  h->s = (TotalFn)ProdSym("opencuda_cublas_luqr_s_local_count");
  h->d = (TotalFn)ProdSym("opencuda_cublas_luqr_d_local_count");
  h->c = (TotalFn)ProdSym("opencuda_cublas_luqr_c_local_count");
  h->z = (TotalFn)ProdSym("opencuda_cublas_luqr_z_local_count");
  h->reset = (ResetFn)ProdSym("opencuda_cublas_luqr_admit_reset_stats");
  if (!h->reject || !h->local || !h->s || !h->d || !h->c || !h->z || !h->reset) {
    *err = "产物里缺少 LU/QR batched 族强定义或钩子";
    return false;
  }
  return true;
}

LuqrSnapshot SnapshotHooks(const LuqrHooks& h) {
  LuqrSnapshot snap;
  snap.local = h.local();
  snap.s = h.s();
  snap.d = h.d();
  snap.c = h.c();
  snap.z = h.z();
  snap.reject.resize(static_cast<size_t>(kLuqrReasonCount), 0);
  for (int i = 0; i < kLuqrReasonCount; ++i) {
    snap.reject[static_cast<size_t>(i)] = h.reject(i);
  }
  return snap;
}

// 场景 A/B 双验的 guard：产物 / 改名副本 / 上下文 / 钩子任一缺失 → SKIP（不 FAIL）。
bool GpuPrerequisites(LuqrHooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveLuqrHooks(h, err);
}

// ── 设备缓冲 RAII（DriverApi；Get 拒绝超量读回 —— 坑#3）──────────────────────────
struct DevBuf {
  CUdeviceptr ptr = 0;
  size_t bytes = 0;
  bool Alloc(size_t n) {
    Free();
    if (GetDriver().mem_alloc_v2(&ptr, n) != CUDA_SUCCESS) return false;
    bytes = n;
    return true;
  }
  bool Put(const void* host, size_t n) {
    Free();
    if (GetDriver().mem_alloc_v2(&ptr, n) != CUDA_SUCCESS) return false;
    bytes = n;
    return GetDriver().memcpy_htod_v2(ptr, host, n) == CUDA_SUCCESS;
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

// ── 类型标签（0=S / 1=D / 2=C / 3=Z）──────────────────────────────────────────────
enum LuqrTestType { kST = 0, kDT = 1, kCT = 2, kZT = 3 };
inline int TypeElemSize(LuqrTestType t) {
  return (t == kST) ? 4 : (t == kDT) ? 8 : (t == kCT) ? 8 : 16;
}
inline bool TypeIsCplx(LuqrTestType t) { return t == kCT || t == kZT; }
inline double TypeRtol(LuqrTestType t) { return (t == kDT || t == kZT) ? 1e-10 : 1e-5; }
inline const char* TypeName(LuqrTestType t) {
  return (t == kST) ? "S" : (t == kDT) ? "D" : (t == kCT) ? "C" : "Z";
}
inline int TypeFam(LuqrTestType t) {
  return t == kST ? opencuda::cublas::kLuqrTS
       : t == kDT ? opencuda::cublas::kLuqrTD
       : t == kCT ? opencuda::cublas::kLuqrTC
                  : opencuda::cublas::kLuqrTZ;
}

// ── 良态对角占优生成（保证非奇异；κ 温和；固定种子）────────────────────────────────
inline void GenDiagDomReal(int n, int lda, uint64_t seed, std::vector<double>* A) {
  A->assign((size_t)lda * n, 0.0);
  Rng rng(seed);
  for (int j = 0; j < n; ++j) {
    double sum_off = 0.0;
    for (int i = 0; i < n; ++i) {
      if (i == j) continue;
      const double v = rng.Uniform(-0.25, 0.25);
      (*A)[i + (size_t)j * lda] = v;
      sum_off += std::fabs(v);
    }
    (*A)[j + (size_t)j * lda] = sum_off + rng.Uniform(1.0, 2.0);
  }
}
inline void GenDiagDomCplx(int n, int lda, uint64_t seed, std::vector<std::complex<double>>* A) {
  A->assign((size_t)lda * n, std::complex<double>(0.0, 0.0));
  Rng rng(seed);
  for (int j = 0; j < n; ++j) {
    double sum_off = 0.0;
    for (int i = 0; i < n; ++i) {
      if (i == j) continue;
      const std::complex<double> v(rng.Uniform(-0.25, 0.25), rng.Uniform(-0.25, 0.25));
      (*A)[i + (size_t)j * lda] = v;
      sum_off += std::abs(v);
    }
    (*A)[j + (size_t)j * lda] =
        std::complex<double>(sum_off + rng.Uniform(1.0, 2.0), rng.Uniform(-0.1, 0.1));
  }
}
inline void GenRhsReal(int n, int nrhs, int ldb, uint64_t seed, std::vector<double>* B) {
  B->assign((size_t)ldb * nrhs, 0.0);
  Rng rng(seed);
  for (int c = 0; c < nrhs; ++c)
    for (int i = 0; i < n; ++i) (*B)[i + (size_t)c * ldb] = rng.Uniform(-1.0, 1.0);
}
inline void GenRhsCplx(int n, int nrhs, int ldb, uint64_t seed,
                       std::vector<std::complex<double>>* B) {
  B->assign((size_t)ldb * nrhs, std::complex<double>(0.0, 0.0));
  Rng rng(seed);
  for (int c = 0; c < nrhs; ++c)
    for (int i = 0; i < n; ++i)
      (*B)[i + (size_t)c * ldb] =
          std::complex<double>(rng.Uniform(-1.0, 1.0), rng.Uniform(-1.0, 1.0));
}

// ── CPU 参照（fp64；LAPACK 惯例：部分主元 LU，PA=LU，ipiv 1-based，第一最大 |a|）──
inline int RefLuReal(int n, int lda, std::vector<double>* A, std::vector<int>* ipiv) {
  ipiv->assign(n, 0);
  for (int k = 0; k < n; ++k) {
    int p = k;
    double best = std::fabs((*A)[k + (size_t)k * lda]);
    for (int i = k + 1; i < n; ++i) {
      const double v = std::fabs((*A)[i + (size_t)k * lda]);
      if (v > best) { best = v; p = i; }
    }
    if (best == 0.0) { return k + 1; }
    (*ipiv)[k] = p + 1;
    if (p != k)
      for (int j = 0; j < n; ++j) std::swap((*A)[k + (size_t)j * lda], (*A)[p + (size_t)j * lda]);
    const double inv = 1.0 / (*A)[k + (size_t)k * lda];
    for (int i = k + 1; i < n; ++i) {
      (*A)[i + (size_t)k * lda] *= inv;
      const double f = (*A)[i + (size_t)k * lda];
      for (int j = k + 1; j < n; ++j)
        (*A)[i + (size_t)j * lda] -= f * (*A)[k + (size_t)j * lda];
    }
  }
  return 0;
}
inline int RefLuCplx(int n, int lda, std::vector<std::complex<double>>* A, std::vector<int>* ipiv) {
  ipiv->assign(n, 0);
  for (int k = 0; k < n; ++k) {
    int p = k;
    double best = std::abs((*A)[k + (size_t)k * lda]);
    for (int i = k + 1; i < n; ++i) {
      const double v = std::abs((*A)[i + (size_t)k * lda]);
      if (v > best) { best = v; p = i; }
    }
    if (best == 0.0) { return k + 1; }
    (*ipiv)[k] = p + 1;
    if (p != k)
      for (int j = 0; j < n; ++j) std::swap((*A)[k + (size_t)j * lda], (*A)[p + (size_t)j * lda]);
    const std::complex<double> inv = 1.0 / (*A)[k + (size_t)k * lda];
    for (int i = k + 1; i < n; ++i) {
      (*A)[i + (size_t)k * lda] *= inv;
      const std::complex<double> f = (*A)[i + (size_t)k * lda];
      for (int j = k + 1; j < n; ++j)
        (*A)[i + (size_t)j * lda] -= f * (*A)[k + (size_t)j * lda];
    }
  }
  return 0;
}
inline void RefInverseFromLuReal(int n, int lda, const std::vector<double>& lu,
                                 const std::vector<int>& ipiv, std::vector<double>* C) {
  C->assign((size_t)lda * n, 0.0);
  for (int j = 0; j < n; ++j) {
    std::vector<double> col(n, 0.0);
    col[j] = 1.0;
    for (int k = 0; k < n; ++k) std::swap(col[k], col[ipiv[k] - 1]);
    for (int i = 1; i < n; ++i) {
      double s = col[i];
      for (int m = 0; m < i; ++m) s -= lu[i + (size_t)m * lda] * col[m];
      col[i] = s;
    }
    for (int i = n - 1; i >= 0; --i) {
      double s = col[i];
      for (int m = i + 1; m < n; ++m) s -= lu[i + (size_t)m * lda] * col[m];
      col[i] = s / lu[i + (size_t)i * lda];
    }
    for (int i = 0; i < n; ++i) (*C)[i + (size_t)j * lda] = col[i];
  }
}
inline void RefInverseFromLuCplx(int n, int lda, const std::vector<std::complex<double>>& lu,
                                 const std::vector<int>& ipiv,
                                 std::vector<std::complex<double>>* C) {
  C->assign((size_t)lda * n, std::complex<double>(0.0, 0.0));
  for (int j = 0; j < n; ++j) {
    std::vector<std::complex<double>> col(n, std::complex<double>(0.0, 0.0));
    col[j] = std::complex<double>(1.0, 0.0);
    for (int k = 0; k < n; ++k) std::swap(col[k], col[ipiv[k] - 1]);
    for (int i = 1; i < n; ++i) {
      std::complex<double> s = col[i];
      for (int m = 0; m < i; ++m) s -= lu[i + (size_t)m * lda] * col[m];
      col[i] = s;
    }
    for (int i = n - 1; i >= 0; --i) {
      std::complex<double> s = col[i];
      for (int m = i + 1; m < n; ++m) s -= lu[i + (size_t)m * lda] * col[m];
      col[i] = s / lu[i + (size_t)i * lda];
    }
    for (int i = 0; i < n; ++i) (*C)[i + (size_t)j * lda] = col[i];
  }
}
inline void RefSolveFromLuReal(int n, int nrhs, int ldaLu, int ldb, int trans,
                               const std::vector<double>& lu, const std::vector<int>& ipiv,
                               std::vector<double>* B) {
  auto elt = [&](int i, int j) { return lu[i + (size_t)j * ldaLu]; };
  auto apply_p = [&](std::vector<double>& v, bool inv) {
    if (inv) { for (int k = n - 1; k >= 0; --k) std::swap(v[k], v[ipiv[k] - 1]); }
    else { for (int k = 0; k < n; ++k) std::swap(v[k], v[ipiv[k] - 1]); }
  };
  for (int c = 0; c < nrhs; ++c) {
    std::vector<double> col(n);
    for (int i = 0; i < n; ++i) col[i] = (*B)[i + (size_t)c * ldb];
    if (trans == 0) {
      apply_p(col, false);
      for (int i = 1; i < n; ++i) {
        double s = col[i];
        for (int m = 0; m < i; ++m) s -= elt(i, m) * col[m];
        col[i] = s;
      }
      for (int i = n - 1; i >= 0; --i) {
        double s = col[i];
        for (int m = i + 1; m < n; ++m) s -= elt(i, m) * col[m];
        col[i] = s / elt(i, i);
      }
    } else {
      std::vector<double> w(n), z(n);
      for (int i = 0; i < n; ++i) {
        double s = col[i];
        for (int m = 0; m < i; ++m) s -= elt(m, i) * w[m];
        w[i] = s / elt(i, i);
      }
      for (int i = n - 1; i >= 0; --i) {
        double s = w[i];
        for (int m = i + 1; m < n; ++m) s -= elt(m, i) * z[m];
        z[i] = s;
      }
      apply_p(z, true);
      col = z;
    }
    for (int i = 0; i < n; ++i) (*B)[i + (size_t)c * ldb] = col[i];
  }
}
inline void RefSolveFromLuCplx(int n, int nrhs, int ldaLu, int ldb, int trans,
                               const std::vector<std::complex<double>>& lu,
                               const std::vector<int>& ipiv,
                               std::vector<std::complex<double>>* B) {
  auto elt = [&](int i, int j) { return lu[i + (size_t)j * ldaLu]; };
  auto apply_p = [&](std::vector<std::complex<double>>& v, bool inv) {
    if (inv) { for (int k = n - 1; k >= 0; --k) std::swap(v[k], v[ipiv[k] - 1]); }
    else { for (int k = 0; k < n; ++k) std::swap(v[k], v[ipiv[k] - 1]); }
  };
  for (int c = 0; c < nrhs; ++c) {
    std::vector<std::complex<double>> col(n);
    for (int i = 0; i < n; ++i) col[i] = (*B)[i + (size_t)c * ldb];
    if (trans == 0) {
      apply_p(col, false);
      for (int i = 1; i < n; ++i) {
        std::complex<double> s = col[i];
        for (int m = 0; m < i; ++m) s -= elt(i, m) * col[m];
        col[i] = s;
      }
      for (int i = n - 1; i >= 0; --i) {
        std::complex<double> s = col[i];
        for (int m = i + 1; m < n; ++m) s -= elt(i, m) * col[m];
        col[i] = s / elt(i, i);
      }
    } else {
      const bool conj = (trans == 2);
      std::vector<std::complex<double>> w(n), z(n);
      for (int i = 0; i < n; ++i) {
        std::complex<double> s = col[i];
        for (int m = 0; m < i; ++m) {
          std::complex<double> u = elt(m, i);
          if (conj) u = std::conj(u);
          s -= u * w[m];
        }
        std::complex<double> d = elt(i, i);
        if (conj) d = std::conj(d);
        w[i] = s / d;
      }
      for (int i = n - 1; i >= 0; --i) {
        std::complex<double> s = w[i];
        for (int m = i + 1; m < n; ++m) {
          std::complex<double> l = elt(m, i);
          if (conj) l = std::conj(l);
          s -= l * z[m];
        }
        z[i] = s;
      }
      apply_p(z, true);
      col = z;
    }
    for (int i = 0; i < n; ++i) (*B)[i + (size_t)c * ldb] = col[i];
  }
}

// ── 误差度量 ───────────────────────────────────────────────────────────────────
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

// ── 存储打包/解码（源值 → 存储字节；设备回读 → double/complex<double>）───────────
template <typename T>
std::vector<char> PackVec(const std::vector<T>& v) {
  const char* b = reinterpret_cast<const char*>(v.data());
  return std::vector<char>(b, b + v.size() * sizeof(T));
}
inline std::vector<char> PackReal(LuqrTestType t, const std::vector<double>& src) {
  if (t == kST) {
    std::vector<float> v(src.size());
    for (size_t i = 0; i < src.size(); ++i) v[i] = (float)src[i];
    return PackVec(v);
  }
  return PackVec(src);
}
inline std::vector<char> PackCplx(LuqrTestType t, const std::vector<std::complex<double>>& src) {
  if (t == kCT) {
    std::vector<cuComplex> v(src.size());
    for (size_t i = 0; i < src.size(); ++i) v[i] = CF((float)src[i].real(), (float)src[i].imag());
    return PackVec(v);
  }
  std::vector<cuDoubleComplex> v(src.size());
  for (size_t i = 0; i < src.size(); ++i) v[i] = CZ(src[i].real(), src[i].imag());
  return PackVec(v);
}
inline void DecodeReal(LuqrTestType t, const std::vector<char>& bytes, int count,
                       std::vector<double>* out) {
  out->assign(count, 0.0);
  if (t == kST) {
    const float* p = reinterpret_cast<const float*>(bytes.data());
    for (int i = 0; i < count; ++i) (*out)[i] = p[i];
  } else {
    const double* p = reinterpret_cast<const double*>(bytes.data());
    for (int i = 0; i < count; ++i) (*out)[i] = p[i];
  }
}
inline void DecodeCplx(LuqrTestType t, const std::vector<char>& bytes, int count,
                       std::vector<std::complex<double>>* out) {
  out->assign(count, std::complex<double>(0.0, 0.0));
  if (t == kCT) {
    const cuComplex* p = reinterpret_cast<const cuComplex*>(bytes.data());
    for (int i = 0; i < count; ++i) (*out)[i] = std::complex<double>(p[i].x, p[i].y);
  } else {
    const cuDoubleComplex* p = reinterpret_cast<const cuDoubleComplex*>(bytes.data());
    for (int i = 0; i < count; ++i) (*out)[i] = std::complex<double>(p[i].x, p[i].y);
  }
}

// ── batched 装置：batch 个 n×n（lda）矩阵连续设备缓冲 + 设备指针数组 ──────────────
struct BatchRig {
  int n = 0, lda = 0, batch = 0, es = 0;
  std::vector<char> src;        // host 源（batch*lda*n 元素打包）
  DevBuf aBuf;                  // 设备矩阵区
  DevBuf ptrArr;                // 设备指针数组（batch 个设备指针）
  DevBuf pBuf;                  // 设备 int[batch*n]（pivot；初值 999）
  DevBuf infoBuf;               // 设备 int[batch]（getrf/getri info；初值 999）
  std::vector<uintptr_t> ptrs;  // host 指针值

  bool Setup(LuqrTestType t, int n_, int lda_, int batch_, const std::vector<char>& src_) {
    n = n_; lda = lda_; batch = batch_; es = TypeElemSize(t);
    src = src_;
    if (!aBuf.Put(src.data(), src.size())) return false;
    ptrs.assign(batch, 0);
    for (int b = 0; b < batch; ++b)
      ptrs[b] = static_cast<uintptr_t>(aBuf.ptr) + (size_t)b * lda * n * es;
    if (!ptrArr.Put(ptrs.data(), (size_t)batch * sizeof(uintptr_t))) return false;
    std::vector<int> pinit((size_t)batch * n, 999), iinit(batch, 999);
    if (!pBuf.Put(pinit.data(), pinit.size() * sizeof(int))) return false;
    if (!infoBuf.Put(iinit.data(), iinit.size() * sizeof(int))) return false;
    return true;
  }
  void ResetA() {
    aBuf.Put(src.data(), src.size());
    std::vector<int> pinit((size_t)batch * n, 999), iinit(batch, 999);
    pBuf.Put(pinit.data(), pinit.size() * sizeof(int));
    infoBuf.Put(iinit.data(), iinit.size() * sizeof(int));
  }
  std::vector<char> ReadA() const {
    std::vector<char> out((size_t)batch * lda * n * es, 0);
    aBuf.Get(out.data(), out.size());
    return out;
  }
  std::vector<int> ReadP() const {
    std::vector<int> out((size_t)batch * n, -1);
    pBuf.Get(out.data(), out.size() * sizeof(int));
    return out;
  }
  std::vector<int> ReadInfo() const {
    std::vector<int> out(batch, -1);
    infoBuf.Get(out.data(), out.size() * sizeof(int));
    return out;
  }
};

// ── 被测符号函数指针 typedef（⚠ `(*)args` 不带外层括号 —— SA-0119 坑#5）──────────
#define LUQR_GETRF(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, int, T* const*, int, int*, int*, int);
LUQR_GETRF(Sgetrf, float) LUQR_GETRF(Dgetrf, double)
LUQR_GETRF(Cgetrf, cuComplex) LUQR_GETRF(Zgetrf, cuDoubleComplex)
#undef LUQR_GETRF
#define LUQR_GETRI(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, int, const T* const*, int, const int*, T* const*, int, int*, int);
LUQR_GETRI(Sgetri, float) LUQR_GETRI(Dgetri, double)
LUQR_GETRI(Cgetri, cuComplex) LUQR_GETRI(Zgetri, cuDoubleComplex)
#undef LUQR_GETRI
#define LUQR_GETRS(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const T* const*, int, const int*, T* const*, int, int*, int);
LUQR_GETRS(Sgetrs, float) LUQR_GETRS(Dgetrs, double)
LUQR_GETRS(Cgetrs, cuComplex) LUQR_GETRS(Zgetrs, cuDoubleComplex)
#undef LUQR_GETRS

inline cublasOperation_t OpOf(int t) {
  return t == 0 ? CUBLAS_OP_N : (t == 1 ? CUBLAS_OP_T : CUBLAS_OP_C);
}

// ── 调用分派（fn = ProdSym/OffSym 的 void*；按类型 cast）─────────────────────────
inline cublasStatus_t CallGetrf(LuqrTestType t, void* fn, cublasHandle_t h, int n,
                                const void* Aarray, int lda, void* P, void* info, int batch) {
  switch (t) {
    case kST: return ((SgetrfFn)fn)(h, n, (float* const*)Aarray, lda, (int*)P, (int*)info, batch);
    case kDT: return ((DgetrfFn)fn)(h, n, (double* const*)Aarray, lda, (int*)P, (int*)info, batch);
    case kCT: return ((CgetrfFn)fn)(h, n, (cuComplex* const*)Aarray, lda, (int*)P, (int*)info, batch);
    default:  return ((ZgetrfFn)fn)(h, n, (cuDoubleComplex* const*)Aarray, lda, (int*)P, (int*)info, batch);
  }
}
inline cublasStatus_t CallGetri(LuqrTestType t, void* fn, cublasHandle_t h, int n,
                                const void* Aarray, int lda, const void* P, void* Carray, int ldc,
                                void* info, int batch) {
  switch (t) {
    case kST: return ((SgetriFn)fn)(h, n, (const float* const*)Aarray, lda, (const int*)P, (float* const*)Carray, ldc, (int*)info, batch);
    case kDT: return ((DgetriFn)fn)(h, n, (const double* const*)Aarray, lda, (const int*)P, (double* const*)Carray, ldc, (int*)info, batch);
    case kCT: return ((CgetriFn)fn)(h, n, (const cuComplex* const*)Aarray, lda, (const int*)P, (cuComplex* const*)Carray, ldc, (int*)info, batch);
    default:  return ((ZgetriFn)fn)(h, n, (const cuDoubleComplex* const*)Aarray, lda, (const int*)P, (cuDoubleComplex* const*)Carray, ldc, (int*)info, batch);
  }
}
inline cublasStatus_t CallGetrs(LuqrTestType t, void* fn, cublasHandle_t h,
                                cublasOperation_t trans, int n, int nrhs, const void* Aarray,
                                int lda, const void* ipiv, void* Barray, int ldb, void* info,
                                int batch) {
  switch (t) {
    case kST: return ((SgetrsFn)fn)(h, trans, n, nrhs, (const float* const*)Aarray, lda, (const int*)ipiv, (float* const*)Barray, ldb, (int*)info, batch);
    case kDT: return ((DgetrsFn)fn)(h, trans, n, nrhs, (const double* const*)Aarray, lda, (const int*)ipiv, (double* const*)Barray, ldb, (int*)info, batch);
    case kCT: return ((CgetrsFn)fn)(h, trans, n, nrhs, (const cuComplex* const*)Aarray, lda, (const int*)ipiv, (cuComplex* const*)Barray, ldb, (int*)info, batch);
    default:  return ((ZgetrsFn)fn)(h, trans, n, nrhs, (const cuDoubleComplex* const*)Aarray, lda, (const int*)ipiv, (cuDoubleComplex* const*)Barray, ldb, (int*)info, batch);
  }
}

std::string SymName(LuqrTestType t, const char* op) {
  return std::string("cublas") + TypeName(t) + op;
}

// ── 退化路由小工具：产物/官方同输入 → rc 一致 + 指定原因计数 +1 + local 不动 ────
void RunRoute(const LuqrHooks& hooks, const char* name, int reason,
              const std::function<cublasStatus_t()>& prod_call,
              const std::function<cublasStatus_t()>& off_call, int* failures) {
  const LuqrSnapshot before = SnapshotHooks(hooks);
  const cublasStatus_t rc_p = prod_call();
  const cublasStatus_t rc_o = off_call();
  const LuqrSnapshot after = SnapshotHooks(hooks);
  if (rc_p != rc_o) {
    ++*failures;
    std::fprintf(stderr, "    [route %s] rc 不一致：产物=%d 官方=%d\n", name, (int)rc_p, (int)rc_o);
  }
  const unsigned long long d =
      after.reject[static_cast<size_t>(reason)] - before.reject[static_cast<size_t>(reason)];
  if (d != 1) {
    ++*failures;
    std::fprintf(stderr, "    [route %s] reason=%d 计数 Δ=%llu（期望 1）\n", name, reason, d);
  }
  if (after.local != before.local) {
    ++*failures;
    std::fprintf(stderr, "    [route %s] local 动了（%llu → %llu）\n", name, before.local,
                 after.local);
  }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 用例 1：getrf 容差（4 类型 × n × batch；产物 vs CPU 参照 LU/P + vs 官方 + 逐位自洽）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasLuqrFamily, GetrfTolerance) {
  LuqrHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  const int ns[2] = {4, 6};
  for (int t = 0; t < 4; ++t) {
    const LuqrTestType tt = static_cast<LuqrTestType>(t);
    for (int ni = 0; ni < 2; ++ni) {
      const int n = ns[ni], lda = n + 1, batch = 2;
      // 生成 batch 个良态矩阵。
      std::vector<double> srcD;
      std::vector<std::complex<double>> srcC;
      for (int b = 0; b < batch; ++b) {
        if (TypeIsCplx(tt)) {
          std::vector<std::complex<double>> one;
          GenDiagDomCplx(n, lda, 100 + t * 10 + ni, &one);
          srcC.insert(srcC.end(), one.begin(), one.end());
        } else {
          std::vector<double> one;
          GenDiagDomReal(n, lda, 100 + t * 10 + ni, &one);
          srcD.insert(srcD.end(), one.begin(), one.end());
        }
      }
      std::vector<char> src = TypeIsCplx(tt) ? PackCplx(tt, srcC) : PackReal(tt, srcD);
      BatchRig rig;
      if (!rig.Setup(tt, n, lda, batch, src)) { ++failures; continue; }
      const std::string sname = SymName(tt, "getrfBatched");
      void* prod = ProdSym(sname.c_str());
      void* off = OffSym(sname.c_str());
      if (!prod || !off) { ++failures; continue; }
      // 产物 getrf。
      const cublasStatus_t rc_p =
          CallGetrf(tt, prod, h, n, DPc(rig.ptrArr.ptr), lda, DPw(rig.pBuf.ptr), DPw(rig.infoBuf.ptr), batch);
      SyncDefault();
      std::vector<char> luP = rig.ReadA();
      std::vector<int> PP = rig.ReadP();
      std::vector<int> infP = rig.ReadInfo();
      // 官方 getrf（独立缓冲：重传 A）。
      rig.ResetA();
      const cublasStatus_t rc_o =
          CallGetrf(tt, off, h, n, DPc(rig.ptrArr.ptr), lda, DPw(rig.pBuf.ptr), DPw(rig.infoBuf.ptr), batch);
      SyncDefault();
      std::vector<char> luO = rig.ReadA();
      std::vector<int> PO = rig.ReadP();
      std::vector<int> infO = rig.ReadInfo();
      ++prod_calls;
      // vs CPU 参照（逐矩阵 LU + P）+ vs 官方（LU + P 逐位/容差）+ info。
      const double rtol = TypeRtol(tt);
      for (int b = 0; b < batch; ++b) {
        if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
        if (infP[b] != 0 || infO[b] != 0) {
          ++failures;
          std::fprintf(stderr, "    [getrf %s n%d b%d] info 产物=%d 官方=%d（期望 0,0）\n",
                       TypeName(tt), n, b, infP[b], infO[b]);
        }
        // P 逐位（良态无平手 → pivot 应逐位一致）。
        for (int k = 0; k < n; ++k) {
          if (PP[(size_t)b * n + k] != PO[(size_t)b * n + k]) {
            ++failures;
            std::fprintf(stderr, "    [getrf %s n%d b%d k%d] P 产物=%d 官方=%d\n", TypeName(tt), n,
                         b, k, PP[(size_t)b * n + k], PO[(size_t)b * n + k]);
          }
        }
        // LU vs CPU 参照（容差）+ vs 官方（容差）。
        if (TypeIsCplx(tt)) {
          std::vector<std::complex<double>> refA(
              srcC.begin() + (size_t)b * lda * n, srcC.begin() + (size_t)(b + 1) * lda * n);
          std::vector<std::complex<double>> refl = refA;
          std::vector<int> refp;
          RefLuCplx(n, lda, &refl, &refp);
          std::vector<std::complex<double>> gotP, gotO;
          { std::vector<std::complex<double>> all; DecodeCplx(tt, luP, (b + 1) * lda * n, &all);
            gotP.assign(all.begin() + (size_t)b * lda * n, all.end()); }
          { std::vector<std::complex<double>> all; DecodeCplx(tt, luO, (b + 1) * lda * n, &all);
            gotO.assign(all.begin() + (size_t)b * lda * n, all.end()); }
          const double e_ref = RelErrCplx(gotP, refl);
          const double e_off = RelErrCplx(gotP, gotO);
          if (!(e_ref <= rtol)) { ++failures; std::fprintf(stderr, "    [getrf %s n%d b%d vs ref] e=%.3e\n", TypeName(tt), n, b, e_ref); }
          if (!(e_off <= rtol)) { ++failures; std::fprintf(stderr, "    [getrf %s n%d b%d vs off] e=%.3e\n", TypeName(tt), n, b, e_off); }
          for (int k = 0; k < n; ++k)
            if (PP[(size_t)b * n + k] != refp[k]) { ++failures; std::fprintf(stderr, "    [getrf %s n%d b%d k%d] P vs ref %d!=%d\n", TypeName(tt), n, b, k, PP[(size_t)b*n+k], refp[k]); }
        } else {
          std::vector<double> refA(
              srcD.begin() + (size_t)b * lda * n, srcD.begin() + (size_t)(b + 1) * lda * n);
          std::vector<double> refl = refA;
          std::vector<int> refp;
          RefLuReal(n, lda, &refl, &refp);
          std::vector<double> gotP, gotO;
          { std::vector<double> all; DecodeReal(tt, luP, (b + 1) * lda * n, &all);
            gotP.assign(all.begin() + (size_t)b * lda * n, all.end()); }
          { std::vector<double> all; DecodeReal(tt, luO, (b + 1) * lda * n, &all);
            gotO.assign(all.begin() + (size_t)b * lda * n, all.end()); }
          const double e_ref = RelErrReal(gotP, refl);
          const double e_off = RelErrReal(gotP, gotO);
          if (!(e_ref <= rtol)) { ++failures; std::fprintf(stderr, "    [getrf %s n%d b%d vs ref] e=%.3e\n", TypeName(tt), n, b, e_ref); }
          if (!(e_off <= rtol)) { ++failures; std::fprintf(stderr, "    [getrf %s n%d b%d vs off] e=%.3e\n", TypeName(tt), n, b, e_off); }
          for (int k = 0; k < n; ++k)
            if (PP[(size_t)b * n + k] != refp[k]) { ++failures; std::fprintf(stderr, "    [getrf %s n%d b%d k%d] P vs ref %d!=%d\n", TypeName(tt), n, b, k, PP[(size_t)b*n+k], refp[k]); }
        }
      }
      // 跨运行逐位自洽（重传 A → 再调产物 → LU/P 逐位一致）。
      rig.ResetA();
      CallGetrf(tt, prod, h, n, DPc(rig.ptrArr.ptr), lda, DPw(rig.pBuf.ptr), DPw(rig.infoBuf.ptr), batch);
      SyncDefault();
      std::vector<char> luP2 = rig.ReadA();
      std::vector<int> PP2 = rig.ReadP();
      ++prod_calls;
      if (luP != luP2 || PP != PP2) {
        ++failures;
        std::fprintf(stderr, "    [getrf %s n%d] 跨运行自洽失败\n", TypeName(tt), n);
      }
    }
  }
  // 钩子 Δ：8 case（4 类型 × 2 n）× 2 产物调用（数值 + 自洽）= 16 local。分类型各 4。
  const LuqrSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 16 || snap.s != 4 || snap.d != 4 || snap.c != 4 || snap.z != 4) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 16/4/4/4/4）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 2：getri 容差（链式 getrf→getri；vs CPU 参照逆 + 模型 A@Ainv≈I + vs 官方）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasLuqrFamily, GetriTolerance) {
  LuqrHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  const int n = 5, lda = n, ldc = n;
  for (int t = 0; t < 4; ++t) {
    const LuqrTestType tt = static_cast<LuqrTestType>(t);
    std::vector<double> srcD;
    std::vector<std::complex<double>> srcC;
    if (TypeIsCplx(tt)) GenDiagDomCplx(n, lda, 900 + t, &srcC);
    else GenDiagDomReal(n, lda, 900 + t, &srcD);
    std::vector<char> src = TypeIsCplx(tt) ? PackCplx(tt, srcC) : PackReal(tt, srcD);
    BatchRig rig;
    if (!rig.Setup(tt, n, lda, 1, src)) { ++failures; continue; }
    // C 缓冲（独立于 A —— 非混叠）。
    DevBuf cBuf;
    std::vector<char> cZero((size_t)lda * n * TypeElemSize(tt), 0);
    if (!cBuf.Put(cZero.data(), cZero.size())) { ++failures; continue; }
    std::vector<uintptr_t> cp = {static_cast<uintptr_t>(cBuf.ptr)};
    DevBuf cArr;
    if (!cArr.Put(cp.data(), cp.size() * sizeof(uintptr_t))) { ++failures; continue; }
    const std::string gname = SymName(tt, "getrfBatched");
    const std::string rname = SymName(tt, "getriBatched");
    void* gprod = ProdSym(gname.c_str());
    void* rprod = ProdSym(rname.c_str());
    void* roff = OffSym(rname.c_str());
    if (!gprod || !rprod || !roff) { ++failures; continue; }
    // 产物 getrf → 产物 getri。
    CallGetrf(tt, gprod, h, n, DPc(rig.ptrArr.ptr), lda, DPw(rig.pBuf.ptr), DPw(rig.infoBuf.ptr), 1);
    SyncDefault();
    const cublasStatus_t rc =
        CallGetri(tt, rprod, h, n, DPc(rig.ptrArr.ptr), lda, DPc(rig.pBuf.ptr), DPw(cArr.ptr), ldc,
                  DPw(rig.infoBuf.ptr), 1);
    SyncDefault();
    std::vector<char> cBack((size_t)lda * n * TypeElemSize(tt), 0);
    cBuf.Get(cBack.data(), cBack.size());
    std::vector<int> infBack(1, -1);
    rig.infoBuf.Get(infBack.data(), infBack.size() * sizeof(int));
    if (rc != CUBLAS_STATUS_SUCCESS || infBack[0] != 0) { ++failures; continue; }
    const double rtol = TypeRtol(tt);
    if (TypeIsCplx(tt)) {
      std::vector<std::complex<double>> C;
      DecodeCplx(tt, cBack, lda * n, &C);
      // 模型 A@Ainv≈I。
      double model = 0.0;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
          std::complex<double> s(0.0, 0.0);
          for (int m = 0; m < n; ++m) s += srcC[i + (size_t)m * lda] * C[m + (size_t)j * lda];
          model = std::max(model, std::abs(s - std::complex<double>((i == j) ? 1.0 : 0.0, 0.0)));
        }
      if (!(model <= rtol)) { ++failures; std::fprintf(stderr, "    [getri %s 模型 A@Ainv] %.3e\n", TypeName(tt), model); }
      // vs CPU 参照逆。
      std::vector<std::complex<double>> refl = srcC;
      std::vector<int> refp;
      RefLuCplx(n, lda, &refl, &refp);
      std::vector<std::complex<double>> refInv;
      RefInverseFromLuCplx(n, lda, refl, refp, &refInv);
      const double e = RelErrCplx(C, refInv);
      if (!(e <= rtol)) { ++failures; std::fprintf(stderr, "    [getri %s vs ref] e=%.3e\n", TypeName(tt), e); }
    } else {
      std::vector<double> C;
      DecodeReal(tt, cBack, lda * n, &C);
      double model = 0.0;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
          double s = 0.0;
          for (int m = 0; m < n; ++m) s += srcD[i + (size_t)m * lda] * C[m + (size_t)j * lda];
          model = std::max(model, std::fabs(s - ((i == j) ? 1.0 : 0.0)));
        }
      if (!(model <= rtol)) { ++failures; std::fprintf(stderr, "    [getri %s 模型 A@Ainv] %.3e\n", TypeName(tt), model); }
      std::vector<double> refl = srcD;
      std::vector<int> refp;
      RefLuReal(n, lda, &refl, &refp);
      std::vector<double> refInv;
      RefInverseFromLuReal(n, lda, refl, refp, &refInv);
      const double e = RelErrReal(C, refInv);
      if (!(e <= rtol)) { ++failures; std::fprintf(stderr, "    [getri %s vs ref] e=%.3e\n", TypeName(tt), e); }
    }
  }
  // 钩子 Δ：4 类型 ×（getrf 1 + getri 1）= 8 local（s/d/c/z 各 2）。
  const LuqrSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 8 || snap.s != 2 || snap.d != 2 || snap.c != 2 || snap.z != 2) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu（期望 8）s=%llu d=%llu c=%llu z=%llu\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 3：getrs 容差（链式 getrf→getrs trans=N/T/C；vs CPU 参照 + 模型 + info=host）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasLuqrFamily, GetrsTolerance) {
  LuqrHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  const int n = 5, lda = n, nrhs = 2, ldb = n;
  for (int t = 0; t < 4; ++t) {
    const LuqrTestType tt = static_cast<LuqrTestType>(t);
    std::vector<double> srcD, bD;
    std::vector<std::complex<double>> srcC, bC;
    if (TypeIsCplx(tt)) { GenDiagDomCplx(n, lda, 800 + t, &srcC); GenRhsCplx(n, nrhs, ldb, 850 + t, &bC); }
    else { GenDiagDomReal(n, lda, 800 + t, &srcD); GenRhsReal(n, nrhs, ldb, 850 + t, &bD); }
    std::vector<char> src = TypeIsCplx(tt) ? PackCplx(tt, srcC) : PackReal(tt, srcD);
    std::vector<char> bSrc = TypeIsCplx(tt) ? PackCplx(tt, bC) : PackReal(tt, bD);
    const int ntrans = TypeIsCplx(tt) ? 3 : 2;  // 实数 N/T（C=转置另测）；复数 N/T/C
    for (int tr = 0; tr < ntrans; ++tr) {
      BatchRig rig;
      if (!rig.Setup(tt, n, lda, 1, src)) { ++failures; continue; }
      DevBuf bBuf;
      if (!bBuf.Put(bSrc.data(), bSrc.size())) { ++failures; continue; }
      std::vector<uintptr_t> bp = {static_cast<uintptr_t>(bBuf.ptr)};
      DevBuf bArr;
      if (!bArr.Put(bp.data(), bp.size() * sizeof(uintptr_t))) { ++failures; continue; }
      const std::string gname = SymName(tt, "getrfBatched");
      const std::string sname = SymName(tt, "getrsBatched");
      void* gprod = ProdSym(gname.c_str());
      void* sprod = ProdSym(sname.c_str());
      if (!gprod || !sprod) { ++failures; continue; }
      CallGetrf(tt, gprod, h, n, DPc(rig.ptrArr.ptr), lda, DPw(rig.pBuf.ptr), DPw(rig.infoBuf.ptr), 1);
      SyncDefault();
      // getrs info = **host 标量**（初值 999）。
      int infoHost = 999;
      const cublasStatus_t rc =
          CallGetrs(tt, sprod, h, OpOf(tr), n, nrhs, DPc(rig.ptrArr.ptr), lda, DPc(rig.pBuf.ptr),
                    DPw(bArr.ptr), ldb, &infoHost, 1);
      SyncDefault();
      if (rc != CUBLAS_STATUS_SUCCESS || infoHost != 0) {
        ++failures;
        std::fprintf(stderr, "    [getrs %s tr%d] rc=%d info=%d（期望 0,0）\n", TypeName(tt), tr,
                     (int)rc, infoHost);
        continue;
      }
      std::vector<char> bBack(bSrc.size(), 0);
      bBuf.Get(bBack.data(), bBack.size());
      const double rtol = TypeRtol(tt);
      if (TypeIsCplx(tt)) {
        std::vector<std::complex<double>> X;
        DecodeCplx(tt, bBack, ldb * nrhs, &X);
        // 模型：tr=0 A@X=B；tr=1 A^T@X=B；tr=2 A^H@X=B。
        double model = 0.0;
        for (int c = 0; c < nrhs; ++c)
          for (int i = 0; i < n; ++i) {
            std::complex<double> s(0.0, 0.0);
            for (int m = 0; m < n; ++m) {
              if (tr == 0) s += srcC[i + (size_t)m * lda] * X[m + (size_t)c * ldb];
              else if (tr == 1) s += srcC[m + (size_t)i * lda] * X[m + (size_t)c * ldb];
              else s += std::conj(srcC[m + (size_t)i * lda]) * X[m + (size_t)c * ldb];
            }
            model = std::max(model, std::abs(s - bC[i + (size_t)c * ldb]));
          }
        if (!(model <= rtol)) { ++failures; std::fprintf(stderr, "    [getrs %s tr%d 模型] %.3e\n", TypeName(tt), tr, model); }
        std::vector<std::complex<double>> refl = srcC;
        std::vector<int> refp;
        RefLuCplx(n, lda, &refl, &refp);
        std::vector<std::complex<double>> refB = bC;
        RefSolveFromLuCplx(n, nrhs, lda, ldb, tr, refl, refp, &refB);
        const double e = RelErrCplx(X, refB);
        if (!(e <= rtol)) { ++failures; std::fprintf(stderr, "    [getrs %s tr%d vs ref] e=%.3e\n", TypeName(tt), tr, e); }
      } else {
        std::vector<double> X;
        DecodeReal(tt, bBack, ldb * nrhs, &X);
        double model = 0.0;
        for (int c = 0; c < nrhs; ++c)
          for (int i = 0; i < n; ++i) {
            double s = 0.0;
            for (int m = 0; m < n; ++m) {
              if (tr == 0) s += srcD[i + (size_t)m * lda] * X[m + (size_t)c * ldb];
              else s += srcD[m + (size_t)i * lda] * X[m + (size_t)c * ldb];  // T/C 实数=转置
            }
            model = std::max(model, std::fabs(s - bD[i + (size_t)c * ldb]));
          }
        if (!(model <= rtol)) { ++failures; std::fprintf(stderr, "    [getrs %s tr%d 模型] %.3e\n", TypeName(tt), tr, model); }
        std::vector<double> refl = srcD;
        std::vector<int> refp;
        RefLuReal(n, lda, &refl, &refp);
        std::vector<double> refB = bD;
        RefSolveFromLuReal(n, nrhs, lda, ldb, tr, refl, refp, &refB);
        const double e = RelErrReal(X, refB);
        if (!(e <= rtol)) { ++failures; std::fprintf(stderr, "    [getrs %s tr%d vs ref] e=%.3e\n", TypeName(tt), tr, e); }
      }
    }
  }
  // 钩子 Δ：S/D 各 2 trans ×（getrf+getrs）= 4；C/Z 各 3 trans × 2 = 6。总 = 4+4+6+6=20。
  //   分类型：s=4, d=4, c=6, z=6。
  const LuqrSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 20 || snap.s != 4 || snap.d != 4 || snap.c != 6 || snap.z != 6) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 20/4/4/6/6）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 4：getrs info = host 标量契约（batch=2 → 只 info[0] 写 0，info[1] 保持初值）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasLuqrFamily, GetrsInfoHostScalar) {
  LuqrHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  const int n = 4, lda = n, nrhs = 1, ldb = n, batch = 2;
  for (int t = 0; t < 4; ++t) {
    const LuqrTestType tt = static_cast<LuqrTestType>(t);
    std::vector<double> srcD;
    std::vector<std::complex<double>> srcC;
    std::vector<double> bD;
    std::vector<std::complex<double>> bC;
    for (int b = 0; b < batch; ++b) {
      if (TypeIsCplx(tt)) {
        std::vector<std::complex<double>> one, rhs;
        GenDiagDomCplx(n, lda, 700 + t * 10 + b, &one);
        GenRhsCplx(n, nrhs, ldb, 750 + t * 10 + b, &rhs);
        srcC.insert(srcC.end(), one.begin(), one.end());
        bC.insert(bC.end(), rhs.begin(), rhs.end());
      } else {
        std::vector<double> one, rhs;
        GenDiagDomReal(n, lda, 700 + t * 10 + b, &one);
        GenRhsReal(n, nrhs, ldb, 750 + t * 10 + b, &rhs);
        srcD.insert(srcD.end(), one.begin(), one.end());
        bD.insert(bD.end(), rhs.begin(), rhs.end());
      }
    }
    std::vector<char> src = TypeIsCplx(tt) ? PackCplx(tt, srcC) : PackReal(tt, srcD);
    std::vector<char> bSrc = TypeIsCplx(tt) ? PackCplx(tt, bC) : PackReal(tt, bD);
    BatchRig rig;
    if (!rig.Setup(tt, n, lda, batch, src)) { ++failures; continue; }
    DevBuf bBuf;
    if (!bBuf.Put(bSrc.data(), bSrc.size())) { ++failures; continue; }
    std::vector<uintptr_t> bp(batch, 0);
    for (int b = 0; b < batch; ++b)
      bp[b] = static_cast<uintptr_t>(bBuf.ptr) + (size_t)b * n * nrhs * TypeElemSize(tt);
    DevBuf bArr;
    if (!bArr.Put(bp.data(), bp.size() * sizeof(uintptr_t))) { ++failures; continue; }
    const std::string gname = SymName(tt, "getrfBatched");
    const std::string sname = SymName(tt, "getrsBatched");
    void* gprod = ProdSym(gname.c_str());
    void* sprod = ProdSym(sname.c_str());
    if (!gprod || !sprod) { ++failures; continue; }
    CallGetrf(tt, gprod, h, n, DPc(rig.ptrArr.ptr), lda, DPw(rig.pBuf.ptr), DPw(rig.infoBuf.ptr), batch);
    SyncDefault();
    // info = host 数组[batch]，初值 999 → getrs 只应写 info[0]（标量契约）。
    std::vector<int> infoHost(batch, 999);
    const cublasStatus_t rc =
        CallGetrs(tt, sprod, h, CUBLAS_OP_N, n, nrhs, DPc(rig.ptrArr.ptr), lda, DPc(rig.pBuf.ptr),
                  DPw(bArr.ptr), ldb, infoHost.data(), batch);
    SyncDefault();
    if (rc != CUBLAS_STATUS_SUCCESS || infoHost[0] != 0) {
      ++failures;
      std::fprintf(stderr, "    [info %s] rc=%d info[0]=%d（期望 0,0）\n", TypeName(tt), (int)rc,
                   infoHost[0]);
    }
    // 钉死标量契约：info[1] 保持初值 999（getrs info 非数组）。
    if (infoHost[1] != 999) {
      ++failures;
      std::fprintf(stderr, "    [info %s] info[1]=%d（期望 999 —— getrs info 是 host 标量非数组）\n",
                   TypeName(tt), infoHost[1]);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 5：getri C==A 混叠 → 转发（aliasing 计数 +1，local 不动，rc 一致）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasLuqrFamily, GetriAliasingForward) {
  LuqrHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  if (OffSym("cublasSgetriBatched") == nullptr) SKIP_TEST("官方 SgetriBatched 缺失");
  hooks.reset();
  int failures = 0;
  const int n = 3, lda = n;
  std::vector<double> hA((size_t)lda * n, 1.0);
  // 良态对角占优（避免奇异干扰）。
  GenDiagDomReal(n, lda, 4242, &hA);
  std::vector<char> src = PackReal(kST, hA);
  BatchRig rig;
  if (!rig.Setup(kST, n, lda, 1, src)) { ++failures; }
  // 先 getrf（产物）得 LU + P（设备）。
  void* gprod = ProdSym("cublasSgetrfBatched");
  ASSERT_TRUE(gprod != nullptr);
  CallGetrf(kST, gprod, h, n, DPc(rig.ptrArr.ptr), lda, DPw(rig.pBuf.ptr), DPw(rig.infoBuf.ptr), 1);
  SyncDefault();
  // C 指针数组 == A 指针数组（混叠）。
  std::vector<uintptr_t> alias = rig.ptrs;
  DevBuf aliasArr;
  ASSERT_TRUE(aliasArr.Put(alias.data(), alias.size() * sizeof(uintptr_t)));
  void* rprod = ProdSym("cublasSgetriBatched");
  void* roff = OffSym("cublasSgetriBatched");
  ASSERT_TRUE(rprod && roff);
  std::vector<int> infoDev(1, 999);
  DevBuf infoBuf;
  ASSERT_TRUE(infoBuf.Put(infoDev.data(), infoDev.size() * sizeof(int)));
  RunRoute(hooks, "aliasing", kLuqrRejectAliasing,
           [&] { return CallGetri(kST, rprod, h, n, DPc(rig.ptrArr.ptr), lda, DPc(rig.pBuf.ptr),
                                  DPw(aliasArr.ptr), lda, DPw(infoBuf.ptr), 1); },
           [&] {
             // 官方混叠（in-place 求逆；info=设备数组）。
             std::vector<int> i2(1, 999);
             DevBuf ib;
             ib.Put(i2.data(), i2.size() * sizeof(int));
             const cublasStatus_t rc = CallGetri(kST, roff, h, n, DPc(rig.ptrArr.ptr), lda, DPc(rig.pBuf.ptr),
                              DPw(rig.ptrArr.ptr), lda, DPw(ib.ptr), 1);
              SyncDefault();  // 等内核完成再析构 ib（防 use-after-free 污染上下文 —— 测试 8 假败根因）
              return rc;
           },
           &failures);
  // getrf（前置，local+1）+ getri 混叠转发（aliasing+1，local 不动 —— RunRoute 已验）。
  const LuqrSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 1 || snap.reject[kLuqrRejectAliasing] != 1) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu aliasing=%llu（期望 1/1）\n", snap.local,
                 snap.reject[kLuqrRejectAliasing]);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 6：退化路由（官方健康 → 转发 + 计数 + rc 一致 + local 不动）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasLuqrFamily, ForwardDegenerateRouting) {
  LuqrHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  if (OffSym("cublasSgetrfBatched") == nullptr || OffSym("cublasSgetrsBatched") == nullptr)
    SKIP_TEST("官方符号缺失");
  hooks.reset();
  int failures = 0;
  const int n = 3, lda = 4;
  std::vector<double> hA((size_t)lda * n, 1.0);
  GenDiagDomReal(n, lda, 1234, &hA);
  std::vector<char> src = PackReal(kST, hA);
  BatchRig rig;
  ASSERT_TRUE(rig.Setup(kST, n, lda, 1, src));
  void* gprod = ProdSym("cublasSgetrfBatched");
  void* goff = OffSym("cublasSgetrfBatched");
  void* sprod = ProdSym("cublasSgetrsBatched");
  void* soff = OffSym("cublasSgetrsBatched");
  ASSERT_TRUE(gprod && goff && sprod && soff);
  const void* A = DPc(rig.ptrArr.ptr);
  void* P = DPw(rig.pBuf.ptr);
  void* Info = DPw(rig.infoBuf.ptr);
  // getrs 的 B（设备）+ info（host）。
  std::vector<float> hB(n, 1.0f);
  DevBuf bBuf;
  ASSERT_TRUE(bBuf.Put(hB.data(), hB.size() * 4));
  std::vector<uintptr_t> bp = {static_cast<uintptr_t>(bBuf.ptr)};
  DevBuf bArr;
  ASSERT_TRUE(bArr.Put(bp.data(), bp.size() * sizeof(uintptr_t)));

  // ① n=0（shape_nonpositive；官方 getrf rc=0 no-op）。
  RunRoute(hooks, "n0", kLuqrRejectShapeNonPositive,
           [&] { return CallGetrf(kST, gprod, h, 0, A, lda, P, Info, 1); },
           [&] { return CallGetrf(kST, goff, h, 0, A, lda, P, Info, 1); }, &failures);
  // ② n=-1（shape_nonpositive；官方 rc=7）。
  RunRoute(hooks, "nNeg", kLuqrRejectShapeNonPositive,
           [&] { return CallGetrf(kST, gprod, h, -1, A, lda, P, Info, 1); },
           [&] { return CallGetrf(kST, goff, h, -1, A, lda, P, Info, 1); }, &failures);
  // ③ lda=2 < n=3（leading_dim；官方 rc=7）。
  RunRoute(hooks, "ldaSmall", kLuqrRejectLeadingDim,
           [&] { return CallGetrf(kST, gprod, h, n, A, 2, P, Info, 1); },
           [&] { return CallGetrf(kST, goff, h, n, A, 2, P, Info, 1); }, &failures);
  // ④ batchSize=0（batch_nonpositive；官方 getrf rc=0）。
  RunRoute(hooks, "batch0", kLuqrRejectBatchNonPositive,
           [&] { return CallGetrf(kST, gprod, h, n, A, lda, P, Info, 0); },
           [&] { return CallGetrf(kST, goff, h, n, A, lda, P, Info, 0); }, &failures);
  // ⑤ batchSize=-1（batch_nonpositive；官方 rc=7）。
  RunRoute(hooks, "batchNeg", kLuqrRejectBatchNonPositive,
           [&] { return CallGetrf(kST, gprod, h, n, A, lda, P, Info, -1); },
           [&] { return CallGetrf(kST, goff, h, n, A, lda, P, Info, -1); }, &failures);
  // ⑥ ~~Aarray=NULL（null_pointer）~~ **移除**：官方 getrf Aarray=NULL → **异步
  //   illegal address fault（rc=700，§9.2.1#3 官方崩路径）** —— 不进共享套件
  //   （会污染上下文 → 后续测试假败）。null_pointer 准入路径改由**代码评审 + 隔离探针
  //   deg_nullA/P/Info**（~/sa0125/out/，记录官方 rc=0 + 异步 fault）覆盖（沿 gemm_batched
  //   「NULL alpha 官方段错误 → 删除测试 + 代码评审」先例）。
  // ⑦ NULL handle（null_handle；官方 rc=1，**安全** —— handle 校验先于内核，无 fault）。
  RunRoute(hooks, "nullHandle", kLuqrRejectNullHandle,
           [&] { return CallGetrf(kST, gprod, nullptr, n, A, lda, P, Info, 1); },
           [&] { return CallGetrf(kST, goff, nullptr, n, A, lda, P, Info, 1); }, &failures);
  // ⑧ getrs trans=7（trans_invalid；官方 rc=7 info=-1）。
  int infoH = 999;
  RunRoute(hooks, "trans7", kLuqrRejectTransInvalid,
           [&] { return CallGetrs(kST, sprod, h, (cublasOperation_t)7, n, 1, A, lda, P, DPw(bArr.ptr), n, &infoH, 1); },
           [&] { int ih = 999; return CallGetrs(kST, soff, h, (cublasOperation_t)7, n, 1, A, lda, P, DPw(bArr.ptr), n, &ih, 1); },
           &failures);
  // ⑨ getrs nrhs=0（nrhs_nonpositive；官方 rc=0 no-op）。
  RunRoute(hooks, "nrhs0", kLuqrRejectNrhsNonPositive,
           [&] { int ih = 999; return CallGetrs(kST, sprod, h, CUBLAS_OP_N, n, 0, A, lda, P, DPw(bArr.ptr), n, &ih, 1); },
           [&] { int ih = 999; return CallGetrs(kST, soff, h, CUBLAS_OP_N, n, 0, A, lda, P, DPw(bArr.ptr), n, &ih, 1); },
           &failures);

  // 钩子 Δ：local 不动；shape×2 + leading×1 + batch×2 + null_handle×1
  //   + trans×1 + nrhs×1（null_pointer 移除 —— 官方崩路径，代码评审覆盖）。
  const LuqrSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu（期望 0 —— 全部转发）\n", snap.local);
  }
  const unsigned long long expect[kLuqrReasonCount] = {
      1,  // null_handle
      2,  // shape_nonpositive（n0 + nNeg）
      1,  // leading_dim
      2,  // batch_nonpositive（batch0 + batchNeg）
      0,  // null_pointer（移除 —— 官方 NULL 指针数组异步 fault，代码评审覆盖）
      1,  // trans_invalid
      1,  // nrhs_nonpositive
      0,  // stream
      0,  // device_array
      0,  // aliasing
      0}; // driver_launch
  for (int i = 0; i < kLuqrReasonCount; ++i) {
    if (snap.reject[static_cast<size_t>(i)] != expect[i]) {
      ++failures;
      std::fprintf(stderr, "    [hooks] reject[%s]=%llu（期望 %llu）\n",
                   opencuda::cublas::LuqrRejectReasonName(i),
                   snap.reject[static_cast<size_t>(i)], expect[i]);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 7：binding（12 符号在产物 .dynsym 全部 STB_GLOBAL + defined —— W→T 证明）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasLuqrFamily, BindingAll12AreGlobal) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  const std::string path = ProductPath();
  static const char* const kNames[12] = {
      "cublasSgetrfBatched", "cublasDgetrfBatched", "cublasCgetrfBatched", "cublasZgetrfBatched",
      "cublasSgetriBatched", "cublasDgetriBatched", "cublasCgetriBatched", "cublasZgetriBatched",
      "cublasSgetrsBatched", "cublasDgetrsBatched", "cublasCgetrsBatched", "cublasZgetrsBatched",
  };
  int global_defined = 0;
  for (const char* name : kNames) {
    const auto info = QueryDynamicSymbol(path, name);
    if (info.binding == SymbolBinding::kGlobal && info.defined) ++global_defined;
  }
  EXPECT_EQ(global_defined, 12);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 8：reset 全清零
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasLuqrFamily, ResetZeroesAllCounters) {
  LuqrHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  // 触发一个转发（null handle）使某计数非零，再 reset 验证全清零。
  const int n = 3, lda = 4;
  std::vector<double> hA((size_t)lda * n, 1.0);
  std::vector<char> src = PackReal(kST, hA);
  BatchRig rig;
  ASSERT_TRUE(rig.Setup(kST, n, lda, 1, src));
  void* gprod = ProdSym("cublasSgetrfBatched");
  ASSERT_TRUE(gprod != nullptr);
  CallGetrf(kST, gprod, nullptr, 0, DPc(rig.ptrArr.ptr), lda, DPw(rig.pBuf.ptr),
            DPw(rig.infoBuf.ptr), 1);  // null handle → 转发 → null_handle 计数
  hooks.reset();
  const LuqrSnapshot snap = SnapshotHooks(hooks);
  EXPECT_EQ(snap.local, 0u);
  for (int i = 0; i < kLuqrReasonCount; ++i) EXPECT_EQ(snap.reject[static_cast<size_t>(i)], 0u);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 9：枚举契约（11 条名字 + 顺序钉死 + 越界防御）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasLuqrFamily, ReasonEnumLayoutIsStable) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  CountFn reject = (CountFn)ProdSym("opencuda_cublas_luqr_reject_count");
  ASSERT_TRUE(reject != nullptr);
  static const char* const kNames[kLuqrReasonCount] = {
      "null_handle", "shape_nonpositive", "leading_dim", "batch_nonpositive", "null_pointer",
      "trans_invalid", "nrhs_nonpositive", "stream", "device_array", "aliasing", "driver_launch"};
  for (int i = 0; i < kLuqrReasonCount; ++i) {
    EXPECT_STR_EQ(opencuda::cublas::LuqrRejectReasonName(i), kNames[i]);
  }
  // 越界防御：reject_count(-1) / reject_count(kCount) 返回 0（不崩）。
  EXPECT_EQ(reject(-1), 0ull);
  EXPECT_EQ(reject(kLuqrReasonCount), 0ull);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 10：奇异矩阵 rc+info 对照（验证矩阵 #3「奇异」侧；**不断言 inf/nan 值** ——
//   奇异 → getri C / getrs B 含 inf/nan，值比对无意义；只对照 rc + info 逐操作一致）
//   奇异阵：行 0==行 1（秩 2）→ getrf info=2（1-based 步 1，sing_S 探针钉死）；
//   getri 奇异输入 → rc=0 + info=奇异索引；getrs → rc=0 + info=0（host 标量不报逐矩阵）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasLuqrFamily, SingularRcInfoMatch) {
  LuqrHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  const int n = 3, lda = 3;
  for (int t = 0; t < 4; ++t) {
    const LuqrTestType tt = static_cast<LuqrTestType>(t);
    // 奇异阵（行 0==行 1）+ B（全 1）。
    std::vector<char> src, bSrc;
    if (TypeIsCplx(tt)) {
      std::vector<std::complex<double>> mA(lda * n, {0.0, 0.0});
      // 行 0 = [1,2,3]；行 1 = 行 0；行 2 = [0,0,1]。（列主序 mA[i + j*lda]）
      mA[0 + 0 * lda] = {1, 0}; mA[0 + 1 * lda] = {2, 0}; mA[0 + 2 * lda] = {3, 0};
      mA[1 + 0 * lda] = {1, 0}; mA[1 + 1 * lda] = {2, 0}; mA[1 + 2 * lda] = {3, 0};
      mA[2 + 2 * lda] = {1, 0};
      std::vector<std::complex<double>> b(n, {1.0, 0.0});
      src = PackCplx(tt, mA);
      bSrc = PackCplx(tt, b);
    } else {
      std::vector<double> mA(lda * n, 0.0);
      mA[0 + 0 * lda] = 1.0; mA[0 + 1 * lda] = 2.0; mA[0 + 2 * lda] = 3.0;
      mA[1 + 0 * lda] = 1.0; mA[1 + 1 * lda] = 2.0; mA[1 + 2 * lda] = 3.0;
      mA[2 + 2 * lda] = 1.0;
      std::vector<double> b(n, 1.0);
      src = PackReal(tt, mA);
      bSrc = PackReal(tt, b);
    }
    const std::string gname = SymName(tt, "getrfBatched");
    const std::string rname = SymName(tt, "getriBatched");
    const std::string sname = SymName(tt, "getrsBatched");
    void* gprod = ProdSym(gname.c_str());
    void* goff = OffSym(gname.c_str());
    void* rprod = ProdSym(rname.c_str());
    void* roff = OffSym(rname.c_str());
    void* sprod = ProdSym(sname.c_str());
    void* soff = OffSym(sname.c_str());
    if (!gprod || !goff || !rprod || !roff || !sprod || !soff) { ++failures; continue; }

    // 产物 / 官方各自 getrf（独立 rig，同奇异阵）。
    BatchRig rigP, rigO;
    if (!rigP.Setup(tt, n, lda, 1, src) || !rigO.Setup(tt, n, lda, 1, src)) { ++failures; continue; }
    const cublasStatus_t rcGP =
        CallGetrf(tt, gprod, h, n, DPc(rigP.ptrArr.ptr), lda, DPw(rigP.pBuf.ptr), DPw(rigP.infoBuf.ptr), 1);
    SyncDefault();
    const cublasStatus_t rcGO =
        CallGetrf(tt, goff, h, n, DPc(rigO.ptrArr.ptr), lda, DPw(rigO.pBuf.ptr), DPw(rigO.infoBuf.ptr), 1);
    SyncDefault();
    const std::vector<int> infP = rigP.ReadInfo();
    const std::vector<int> infO = rigO.ReadInfo();
    if (rcGP != rcGO || infP[0] != infO[0]) {
      ++failures;
      std::fprintf(stderr, "    [sing %s getrf] rc 产物=%d 官方=%d info 产物=%d 官方=%d\n",
                   TypeName(tt), (int)rcGP, (int)rcGO, infP[0], infO[0]);
    }
    // 奇异索引应为 2（行 0==1 → 步 1 奇异；1-based）。信息性断言（官方实测锚点）。
    if (infP[0] != 2) {
      ++failures;
      std::fprintf(stderr, "    [sing %s getrf] info=%d（期望 2 —— 行重复步 1 奇异）\n",
                   TypeName(tt), infP[0]);
    }
    // getri（消费产物 getrf 的 LU+P；A 只读 → 产物/官方可共用 rigP）。C 独立缓冲。
    DevBuf cP, cO, cArrP, cArrO;
    std::vector<char> cZero((size_t)lda * n * TypeElemSize(tt), 0);
    if (cP.Put(cZero.data(), cZero.size()) && cO.Put(cZero.data(), cZero.size())) {
      std::vector<uintptr_t> cpP = {static_cast<uintptr_t>(cP.ptr)};
      std::vector<uintptr_t> cpO = {static_cast<uintptr_t>(cO.ptr)};
      if (cArrP.Put(cpP.data(), 8) && cArrO.Put(cpO.data(), 8)) {
        std::vector<int> i2(1, 999);
        DevBuf iBP, iBO;
        if (iBP.Put(i2.data(), 4) && iBO.Put(i2.data(), 4)) {
          const cublasStatus_t rcRP =
              CallGetri(tt, rprod, h, n, DPc(rigP.ptrArr.ptr), lda, DPc(rigP.pBuf.ptr),
                        DPw(cArrP.ptr), lda, DPw(iBP.ptr), 1);
          SyncDefault();
          const cublasStatus_t rcRO =
              CallGetri(tt, roff, h, n, DPc(rigP.ptrArr.ptr), lda, DPc(rigP.pBuf.ptr),
                        DPw(cArrO.ptr), lda, DPw(iBO.ptr), 1);
          SyncDefault();
          std::vector<int> iBPb(1, -1), iBOb(1, -1);
          iBP.Get(iBPb.data(), 4);
          iBO.Get(iBOb.data(), 4);
          if (rcRP != rcRO || iBPb[0] != iBOb[0]) {
            ++failures;
            std::fprintf(stderr, "    [sing %s getri] rc 产物=%d 官方=%d info 产物=%d 官方=%d\n",
                         TypeName(tt), (int)rcRP, (int)rcRO, iBPb[0], iBOb[0]);
          }
        }
      }
    }
    // getrs（消费产物 getrf 的 LU+P；B 原地 → 产物/官方各独立 B）。info=host 标量。
    DevBuf bP, bO, bArrP, bArrO;
    if (bP.Put(bSrc.data(), bSrc.size()) && bO.Put(bSrc.data(), bSrc.size())) {
      std::vector<uintptr_t> bpP = {static_cast<uintptr_t>(bP.ptr)};
      std::vector<uintptr_t> bpO = {static_cast<uintptr_t>(bO.ptr)};
      if (bArrP.Put(bpP.data(), 8) && bArrO.Put(bpO.data(), 8)) {
        int infoHP = 999, infoHO = 999;
        const cublasStatus_t rcSP =
            CallGetrs(tt, sprod, h, CUBLAS_OP_N, n, 1, DPc(rigP.ptrArr.ptr), lda,
                      DPc(rigP.pBuf.ptr), DPw(bArrP.ptr), n, &infoHP, 1);
        SyncDefault();
        const cublasStatus_t rcSO =
            CallGetrs(tt, soff, h, CUBLAS_OP_N, n, 1, DPc(rigP.ptrArr.ptr), lda,
                      DPc(rigP.pBuf.ptr), DPw(bArrO.ptr), n, &infoHO, 1);
        SyncDefault();
        if (rcSP != rcSO || infoHP != infoHO) {
          ++failures;
          std::fprintf(stderr, "    [sing %s getrs] rc 产物=%d 官方=%d info 产物=%d 官方=%d\n",
                       TypeName(tt), (int)rcSP, (int)rcSO, infoHP, infoHO);
        }
        // getrs info=0（host 标量不报逐矩阵奇异；奇异 → B 含 inf/nan，不断言）。
        if (infoHP != 0) {
          ++failures;
          std::fprintf(stderr, "    [sing %s getrs] info=%d（期望 0）\n", TypeName(tt), infoHP);
        }
      }
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}