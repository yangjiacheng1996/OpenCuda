// OpenCuda · 单元测试 · batched solvers 族（(S|D|C|Z){gels,geqrf,matinv}Batched · SA-0133）
//
// 任务：T-cublas-v1-l3-batched-solvers · SA-0133（阶段 3 批 9：12 符号 = 10 T + 2 EP）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   SA-0133 给 12 个 W 符号做 W→T：matinv ×4 + gels ×4 + geqrf S/D ×2 = **10 强定义（T）**；
//   geqrf C/Z ×2 = **EP（弱桩转发 —— 复数 Householder 约定未完全钉死，证据链见报告）**。
//   → 数值容差：geqrf（A_after/tau vs CPU 参照 + 模型 Q·R≈A + vs 官方 + 跨运行逐位）；
//     gels（解 vs CPU 参照 + vs 官方 + devInfo + A_after vs 参照）；
//     matinv（Ainv vs CPU 参照 + 模型 A·Ainv≈I + A 只读 + vs 官方 + 跨运行逐位）。
//     容差（探针标定）：fp32（S/C）rtol=1e-5 / fp64（D/Z）rtol=1e-10。
//   → **info 形态逐操作**（SA-0125 锚点族延续）：geqrf/gels info = host 标量（本文件契约）；
//     matinv info = **设备数组**[batchSize]（内核写）。
//   → **geqrf C/Z = EP**：弱桩（kWeak）+ 调用经产物 = 官方执行（rc/结果一致）+ bs 钩子 Δ=0。
//   → 退化路由（官方健康 → 转发 + 计数 + rc 一致 + local 不动）：matinv n=33/lda小/batch0/
//     nullHandle；geqrf batch0/nullInfo；gels m<n/trans=T/nullA。
//     **排除**：gels nrhs=0（官方段错误）、geqrf m<n wide（官方堆损坏崩溃）—— 隔离探针面。
//   → binding：10 符号 STB_GLOBAL + defined（T）；geqrf C/Z = STB_WEAK（EP 弱桩）。
//   → 计数行为：reset 全清零；11 条枚举名字 + 顺序钉死（含越界防御）。
//
// ── 排除出共享套件的路径（§9.2.1#3 + 红线 D；探针证据在 ~/sa0133/out/）────────
//   * gels nrhs=0：官方段错误（gels_nrhs0 exit=139）→ 不进共享套件；
//   * geqrf m<n（wide）：官方堆损坏崩溃（geqrf_S_24 abort）→ 不进共享套件；
//   * gels/matinv 混叠（A==C / A==Ainv）：文档 UB → 官方行为未定义 → 不进共享套件
//     （准入转发分支靠窄准入保证，不执行验证）；
//   * 奇异 matinv Ainv 值 / 近奇异 gels 解值：文档未指定面（fp 路径敏感）→ 只比 rc+info。
//
// ── 硬规矩对照（§9.2.1 + 历批坑）────────────────────────────────────────────────
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁；
//   * BLAS 向量永远设备缓冲；batched 指针数组 = 设备数组（设备指针）；
//   * 读回缓冲 ≤ 分配宽度（坑#3）；复数用对生成器/打包（坑#4）；
//   * **良态对角占优矩阵**（保证非奇异；κ 温和）—— 病态 κ·eps 放大会假红；
//   * **参照正确性**（SA-0133 坑#1/#2/#4 三连）：CPU 参照 = 完整 LAPACK Householder
//     （含尾随子矩阵更新 + 行 c 更新）+ 紧密列主序重排 + 模型检验先清零再降序施加 ——
//     任何一条漏掉都会假红/假绿（本批实证：DownF 误读 double / 漏尾随更新 / 反射系数
//     误用 beta / 模型漏清零 —— 全部修正后参照与官方对钉）。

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
#include "libcudart/cublas/cublas_bs_stats.h"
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

constexpr int kBsReasonCount = opencuda::cublas::kBsRejectReasonCount;
using opencuda::cublas::kBsRejectNullHandle;
using opencuda::cublas::kBsRejectShapeNonPositive;
using opencuda::cublas::kBsRejectLeadingDim;
using opencuda::cublas::kBsRejectBatchNonPositive;
using opencuda::cublas::kBsRejectNullPointer;
using opencuda::cublas::kBsRejectTransUnsupported;
using opencuda::cublas::kBsRejectShapeUnsupported;
using opencuda::cublas::kBsRejectStream;
using opencuda::cublas::kBsRejectDeviceArray;
using opencuda::cublas::kBsRejectAliasing;
using opencuda::cublas::kBsRejectDriverLaunch;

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

struct BsHooks {
  CountFn reject = nullptr;
  TotalFn local = nullptr;
  TotalFn s = nullptr, d = nullptr, c = nullptr, z = nullptr;
  TotalFn geqrf = nullptr, gels = nullptr, matinv = nullptr;
  ResetFn reset = nullptr;
};
struct BsSnapshot {
  unsigned long long local = 0;
  unsigned long long s = 0, d = 0, c = 0, z = 0;
  unsigned long long geqrf = 0, gels = 0, matinv = 0;
  std::vector<unsigned long long> reject;
};

bool ResolveBsHooks(BsHooks* h, std::string* err) {
  h->reject = (CountFn)ProdSym("opencuda_cublas_bs_reject_count");
  h->local = (TotalFn)ProdSym("opencuda_cublas_bs_local_count");
  h->s = (TotalFn)ProdSym("opencuda_cublas_bs_s_local_count");
  h->d = (TotalFn)ProdSym("opencuda_cublas_bs_d_local_count");
  h->c = (TotalFn)ProdSym("opencuda_cublas_bs_c_local_count");
  h->z = (TotalFn)ProdSym("opencuda_cublas_bs_z_local_count");
  h->geqrf = (TotalFn)ProdSym("opencuda_cublas_bs_geqrf_local_count");
  h->gels = (TotalFn)ProdSym("opencuda_cublas_bs_gels_local_count");
  h->matinv = (TotalFn)ProdSym("opencuda_cublas_bs_matinv_local_count");
  h->reset = (ResetFn)ProdSym("opencuda_cublas_bs_admit_reset_stats");
  if (!h->reject || !h->local || !h->s || !h->d || !h->c || !h->z || !h->geqrf || !h->gels ||
      !h->matinv || !h->reset) {
    *err = "产物里缺少 batched solvers 族强定义或钩子";
    return false;
  }
  return true;
}

BsSnapshot SnapshotHooks(const BsHooks& h) {
  BsSnapshot snap;
  snap.local = h.local();
  snap.s = h.s();
  snap.d = h.d();
  snap.c = h.c();
  snap.z = h.z();
  snap.geqrf = h.geqrf();
  snap.gels = h.gels();
  snap.matinv = h.matinv();
  snap.reject.resize(static_cast<size_t>(kBsReasonCount), 0);
  for (int i = 0; i < kBsReasonCount; ++i) {
    snap.reject[static_cast<size_t>(i)] = h.reject(i);
  }
  return snap;
}

// 场景 A/B 双验的 guard：产物 / 改名副本 / 上下文 / 钩子任一缺失 → SKIP（不 FAIL）。
bool GpuPrerequisites(BsHooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveBsHooks(h, err);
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

// ── 确定性 PRNG（xorshift64；固定种子 → 跨进程可复现）──────────────────────────────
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
enum BsTestType { kST = 0, kDT = 1, kCT = 2, kZT = 3 };
inline int TypeElemSize(BsTestType t) {
  return (t == kST) ? 4 : (t == kDT) ? 8 : (t == kCT) ? 8 : 16;
}
inline bool TypeIsCplx(BsTestType t) { return t == kCT || t == kZT; }
inline double TypeRtol(BsTestType t) { return (t == kDT || t == kZT) ? 1e-10 : 1e-5; }
inline const char* TypeName(BsTestType t) {
  return (t == kST) ? "S" : (t == kDT) ? "D" : (t == kCT) ? "C" : "Z";
}
inline int TypeFam(BsTestType t) {
  return t == kST ? opencuda::cublas::kBsTS
       : t == kDT ? opencuda::cublas::kBsTD
       : t == kCT ? opencuda::cublas::kBsTC
                  : opencuda::cublas::kBsTZ;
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
inline void GenDiagDomCplx(int n, int lda, uint64_t seed,
                           std::vector<std::complex<double>>* A) {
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
// m×n 矩形（m≥n；前 n 行对角占优）
inline void GenDiagDomRectReal(int m, int n, int lda, uint64_t seed, std::vector<double>* A) {
  A->assign((size_t)lda * m, 0.0);
  Rng rng(seed);
  for (int j = 0; j < n; ++j) {
    double sum_off = 0.0;
    for (int i = 0; i < m; ++i) {
      const double v = rng.Uniform(-0.25, 0.25);
      (*A)[i + (size_t)j * lda] = v;
      if (i != j) sum_off += std::fabs(v);
    }
    (*A)[j + (size_t)j * lda] = sum_off + rng.Uniform(1.0, 2.0);
  }
}
inline void GenDiagDomRectCplx(int m, int n, int lda, uint64_t seed,
                               std::vector<std::complex<double>>* A) {
  A->assign((size_t)lda * m, std::complex<double>(0.0, 0.0));
  Rng rng(seed);
  for (int j = 0; j < n; ++j) {
    double sum_off = 0.0;
    for (int i = 0; i < m; ++i) {
      const std::complex<double> v(rng.Uniform(-0.25, 0.25), rng.Uniform(-0.25, 0.25));
      (*A)[i + (size_t)j * lda] = v;
      if (i != j) sum_off += std::abs(v);
    }
    (*A)[j + (size_t)j * lda] =
        std::complex<double>(sum_off + rng.Uniform(1.0, 2.0), rng.Uniform(-0.1, 0.1));
  }
}
inline void GenRhsReal(int m, int nrhs, int ldb, uint64_t seed, std::vector<double>* B) {
  B->assign((size_t)ldb * nrhs, 0.0);
  Rng rng(seed);
  for (int c = 0; c < nrhs; ++c)
    for (int i = 0; i < m; ++i) (*B)[i + (size_t)c * ldb] = rng.Uniform(-1.0, 1.0);
}
inline void GenRhsCplx(int m, int nrhs, int ldb, uint64_t seed,
                       std::vector<std::complex<double>>* B) {
  B->assign((size_t)ldb * nrhs, std::complex<double>(0.0, 0.0));
  Rng rng(seed);
  for (int c = 0; c < nrhs; ++c)
    for (int i = 0; i < m; ++i)
      (*B)[i + (size_t)c * ldb] =
          std::complex<double>(rng.Uniform(-1.0, 1.0), rng.Uniform(-1.0, 1.0));
}

// ── CPU 参照 · Householder QR（完整 LAPACK：含尾随子矩阵更新 + 行 c 更新）──────────
// ⚠ SA-0133 坑#1：漏尾随更新 → 参照全错假红。坑#4：参照自身先与官方对钉（htol/micro4）。
// conv：kPhaseBeta（实数同）/ kRealSignBeta（复数 —— 官方 step0 = 此约定，cplx_22 钉死）。
enum BsGeqrfConv { kBsPhaseBeta = 0, kBsRealSignBeta = 1 };

inline int RefGeqrfReal(int m, int n, int lda, std::vector<double>* A,
                        std::vector<double>* tau) {
  const int k = (m < n) ? m : n;
  tau->assign((size_t)k, 0.0);
  for (int c = 0; c < k; ++c) {
    const double alpha = (*A)[c + (size_t)c * lda];
    double xnorm2 = 0.0;
    for (int r = c + 1; r < m; ++r) {
      const double v = (*A)[r + (size_t)c * lda];
      xnorm2 += v * v;
    }
    if (xnorm2 == 0.0) { (*tau)[c] = 0.0; continue; }  // 跳过：tau=0 列不动不翻号
    const double r = std::sqrt(alpha * alpha + xnorm2);
    const double beta = (alpha >= 0.0) ? -r : r;
    const double tau_c = (beta - alpha) / beta;
    const double div = alpha - beta;
    for (int rr = c + 1; rr < m; ++rr) (*A)[rr + (size_t)c * lda] /= div;
    for (int j = c + 1; j < n; ++j) {
      double s = (*A)[c + (size_t)j * lda];
      for (int rr = c + 1; rr < m; ++rr) {
        s += (*A)[rr + (size_t)c * lda] * (*A)[rr + (size_t)j * lda];
      }
      (*A)[c + (size_t)j * lda] -= tau_c * s;
      for (int rr = c + 1; rr < m; ++rr) {
        (*A)[rr + (size_t)j * lda] -= tau_c * (*A)[rr + (size_t)c * lda] * s;
      }
    }
    (*tau)[c] = tau_c;
    (*A)[c + (size_t)c * lda] = beta;
  }
  return k;
}

inline int RefGeqrfCplx(int m, int n, int lda, std::vector<std::complex<double>>* A,
                        std::vector<std::complex<double>>* tau, int conv) {
  const int k = (m < n) ? m : n;
  tau->assign((size_t)k, std::complex<double>(0.0, 0.0));
  for (int c = 0; c < k; ++c) {
    const std::complex<double> alpha = (*A)[c + (size_t)c * lda];
    double xnorm2 = 0.0;
    for (int r = c + 1; r < m; ++r) xnorm2 += std::norm((*A)[r + (size_t)c * lda]);
    if (xnorm2 == 0.0) {
      (*tau)[c] = std::complex<double>(0.0, 0.0);
      continue;
    }
    const double r = std::sqrt(std::norm(alpha) + xnorm2);
    std::complex<double> beta;
    if (conv == kBsPhaseBeta) {
      const double a = std::abs(alpha);
      beta = (a == 0.0) ? std::complex<double>(-r, 0.0) : (-alpha / a) * r;
    } else {
      const double s = (alpha.real() >= 0.0) ? 1.0 : -1.0;
      beta = std::complex<double>(-s * r, 0.0);
    }
    const std::complex<double> tau_c = (beta - alpha) / beta;
    const std::complex<double> div = alpha - beta;
    for (int rr = c + 1; rr < m; ++rr) (*A)[rr + (size_t)c * lda] /= div;
    for (int j = c + 1; j < n; ++j) {
      std::complex<double> s = (*A)[c + (size_t)j * lda];
      for (int rr = c + 1; rr < m; ++rr) {
        s += std::conj((*A)[rr + (size_t)c * lda]) * (*A)[rr + (size_t)j * lda];
      }
      (*A)[c + (size_t)j * lda] -= tau_c * s;
      for (int rr = c + 1; rr < m; ++rr) {
        (*A)[rr + (size_t)j * lda] -= tau_c * (*A)[rr + (size_t)c * lda] * s;
      }
    }
    (*tau)[c] = tau_c;
    (*A)[c + (size_t)c * lda] = beta;
  }
  return k;
}

// 模型检验：A_orig =? H_0···H_{k-1}·R（**先清零严格下三角** —— A_after 下三角是 v 存储
// 不是数学零；**降序施加** —— 先 H_{k-1} 后 H_0）。SA-0133 坑#3。
inline double RefQrModelErrReal(int m, int n, int lda, const std::vector<double>& AOrig,
                                const std::vector<double>& AFactor,
                                const std::vector<double>& tau) {
  const int k = (m < n) ? m : n;
  std::vector<double> QR = AFactor;
  for (int j = 0; j < n; ++j) {
    for (int i = j + 1; i < m; ++i) QR[(size_t)i + (size_t)j * lda] = 0.0;
  }
  for (int i = k - 1; i >= 0; --i) {
    const double t = tau[(size_t)i];
    if (t == 0.0) continue;
    for (int j = 0; j < n; ++j) {
      double s = QR[(size_t)i + (size_t)j * lda];
      for (int r = i + 1; r < m; ++r) {
        s += AFactor[(size_t)r + (size_t)i * lda] * QR[(size_t)r + (size_t)j * lda];
      }
      QR[(size_t)i + (size_t)j * lda] -= t * s;
      for (int r = i + 1; r < m; ++r) {
        QR[(size_t)r + (size_t)j * lda] -= t * AFactor[(size_t)r + (size_t)i * lda] * s;
      }
    }
  }
  double denom = 0.0, err = 0.0;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < m; ++i) {
      err = std::max(err, std::fabs(QR[(size_t)i + (size_t)j * lda] - AOrig[(size_t)i + (size_t)j * lda]));
      denom = std::max(denom, std::fabs(AOrig[(size_t)i + (size_t)j * lda]));
    }
  }
  return denom > 0.0 ? err / denom : err;
}

inline double RefQrModelErrCplx(int m, int n, int lda,
                                const std::vector<std::complex<double>>& AOrig,
                                const std::vector<std::complex<double>>& AFactor,
                                const std::vector<std::complex<double>>& tau) {
  const int k = (m < n) ? m : n;
  std::vector<std::complex<double>> QR = AFactor;
  for (int j = 0; j < n; ++j) {
    for (int i = j + 1; i < m; ++i) QR[(size_t)i + (size_t)j * lda] = std::complex<double>(0, 0);
  }
  for (int i = k - 1; i >= 0; --i) {
    const std::complex<double> t = tau[(size_t)i];
    if (t == std::complex<double>(0, 0)) continue;
    for (int j = 0; j < n; ++j) {
      std::complex<double> s = QR[(size_t)i + (size_t)j * lda];
      for (int r = i + 1; r < m; ++r) {
        s += std::conj(AFactor[(size_t)r + (size_t)i * lda]) * QR[(size_t)r + (size_t)j * lda];
      }
      QR[(size_t)i + (size_t)j * lda] -= t * s;
      for (int r = i + 1; r < m; ++r) {
        QR[(size_t)r + (size_t)j * lda] -= t * AFactor[(size_t)r + (size_t)i * lda] * s;
      }
    }
  }
  double denom = 0.0, err = 0.0;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < m; ++i) {
      err = std::max(err, std::abs(QR[(size_t)i + (size_t)j * lda] - AOrig[(size_t)i + (size_t)j * lda]));
      denom = std::max(denom, std::abs(AOrig[(size_t)i + (size_t)j * lda]));
    }
  }
  return denom > 0.0 ? err / denom : err;
}

// ── CPU 参照 · 最小二乘（gels；m≥n）：min‖B−A·X‖ → X（n×nrhs 紧密列主序）──────────
// ⚠ SA-0133 坑#2：反射施加行 i 系数 = 1（**不是** AF[i,i]=beta）。坑#4：紧密重排。
inline void RefGelsReal(int m, int n, int nrhs, const std::vector<double>& Ain,
                        const std::vector<double>& Bin, int lda, int ldb,
                        std::vector<double>* X) {
  std::vector<double> AF((size_t)m * n, 0.0);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) AF[(size_t)i + (size_t)j * m] = Ain[(size_t)i + (size_t)j * lda];
  std::vector<double> BR((size_t)m * nrhs, 0.0);
  for (int j = 0; j < nrhs; ++j)
    for (int i = 0; i < m; ++i) BR[(size_t)i + (size_t)j * m] = Bin[(size_t)i + (size_t)j * ldb];
  std::vector<double> tau;
  RefGeqrfReal(m, n, m, &AF, &tau);
  const int k = (m < n) ? m : n;
  for (int i = 0; i < k; ++i) {
    const double t = tau[(size_t)i];
    if (t == 0.0) continue;
    for (int j = 0; j < nrhs; ++j) {
      double s = BR[(size_t)i + (size_t)j * m];
      for (int r = i + 1; r < m; ++r) s += AF[(size_t)r + (size_t)i * m] * BR[(size_t)r + (size_t)j * m];
      BR[(size_t)i + (size_t)j * m] -= t * s;
      for (int r = i + 1; r < m; ++r) {
        BR[(size_t)r + (size_t)j * m] -= t * AF[(size_t)r + (size_t)i * m] * s;
      }
    }
  }
  X->assign((size_t)n * nrhs, 0.0);
  for (int j = 0; j < nrhs; ++j) {
    for (int i = n - 1; i >= 0; --i) {
      double s = BR[(size_t)i + (size_t)j * m];
      for (int mm = i + 1; mm < n; ++mm) s -= AF[(size_t)i + (size_t)mm * m] * (*X)[(size_t)mm + (size_t)j * n];
      (*X)[(size_t)i + (size_t)j * n] = s / AF[(size_t)i + (size_t)i * m];
    }
  }
}

inline void RefGelsCplx(int m, int n, int nrhs,
                        const std::vector<std::complex<double>>& Ain,
                        const std::vector<std::complex<double>>& Bin, int lda, int ldb,
                        std::vector<std::complex<double>>* X) {
  std::vector<std::complex<double>> AF((size_t)m * n, std::complex<double>(0, 0));
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) AF[(size_t)i + (size_t)j * m] = Ain[(size_t)i + (size_t)j * lda];
  std::vector<std::complex<double>> BR((size_t)m * nrhs, std::complex<double>(0, 0));
  for (int j = 0; j < nrhs; ++j)
    for (int i = 0; i < m; ++i) BR[(size_t)i + (size_t)j * m] = Bin[(size_t)i + (size_t)j * ldb];
  std::vector<std::complex<double>> tau;
  RefGeqrfCplx(m, n, m, &AF, &tau, kBsPhaseBeta);  // 解唯一 → 约定无关
  const int k = (m < n) ? m : n;
  for (int i = 0; i < k; ++i) {
    const std::complex<double> t = tau[(size_t)i];
    if (t == std::complex<double>(0, 0)) continue;
    for (int j = 0; j < nrhs; ++j) {
      std::complex<double> s = BR[(size_t)i + (size_t)j * m];
      for (int r = i + 1; r < m; ++r) {
        s += std::conj(AF[(size_t)r + (size_t)i * m]) * BR[(size_t)r + (size_t)j * m];
      }
      BR[(size_t)i + (size_t)j * m] -= t * s;
      for (int r = i + 1; r < m; ++r) {
        BR[(size_t)r + (size_t)j * m] -= t * AF[(size_t)r + (size_t)i * m] * s;
      }
    }
  }
  X->assign((size_t)n * nrhs, std::complex<double>(0, 0));
  for (int j = 0; j < nrhs; ++j) {
    for (int i = n - 1; i >= 0; --i) {
      std::complex<double> s = BR[(size_t)i + (size_t)j * m];
      for (int mm = i + 1; mm < n; ++mm) {
        s -= AF[(size_t)i + (size_t)mm * m] * (*X)[(size_t)mm + (size_t)j * n];
      }
      (*X)[(size_t)i + (size_t)j * n] = s / AF[(size_t)i + (size_t)i * m];
    }
  }
}

// ── CPU 参照 · 部分主元 LU + 求逆（matinv；第一最大 |a|，平手取第一）────────────────
inline int RefLuReal(int n, int lda, std::vector<double>* A, std::vector<int>* ipiv) {
  ipiv->assign((size_t)n, 0);
  for (int kk = 0; kk < n; ++kk) {
    int p = kk;
    double best = std::fabs((*A)[kk + (size_t)kk * lda]);
    for (int i = kk + 1; i < n; ++i) {
      const double v = std::fabs((*A)[i + (size_t)kk * lda]);
      if (v > best) { best = v; p = i; }
    }
    if (best == 0.0) return kk + 1;
    (*ipiv)[kk] = p + 1;
    if (p != kk)
      for (int j = 0; j < n; ++j) std::swap((*A)[kk + (size_t)j * lda], (*A)[p + (size_t)j * lda]);
    const double inv = 1.0 / (*A)[kk + (size_t)kk * lda];
    for (int i = kk + 1; i < n; ++i) {
      (*A)[i + (size_t)kk * lda] *= inv;
      const double f = (*A)[i + (size_t)kk * lda];
      for (int j = kk + 1; j < n; ++j)
        (*A)[i + (size_t)j * lda] -= f * (*A)[kk + (size_t)j * lda];
    }
  }
  return 0;
}
inline int RefLuCplx(int n, int lda, std::vector<std::complex<double>>* A,
                     std::vector<int>* ipiv) {
  ipiv->assign((size_t)n, 0);
  for (int kk = 0; kk < n; ++kk) {
    int p = kk;
    double best = std::abs((*A)[kk + (size_t)kk * lda]);
    for (int i = kk + 1; i < n; ++i) {
      const double v = std::abs((*A)[i + (size_t)kk * lda]);
      if (v > best) { best = v; p = i; }
    }
    if (best == 0.0) return kk + 1;
    (*ipiv)[kk] = p + 1;
    if (p != kk)
      for (int j = 0; j < n; ++j) std::swap((*A)[kk + (size_t)j * lda], (*A)[p + (size_t)j * lda]);
    const std::complex<double> inv = 1.0 / (*A)[kk + (size_t)kk * lda];
    for (int i = kk + 1; i < n; ++i) {
      (*A)[i + (size_t)kk * lda] *= inv;
      const std::complex<double> f = (*A)[i + (size_t)kk * lda];
      for (int j = kk + 1; j < n; ++j)
        (*A)[i + (size_t)j * lda] -= f * (*A)[kk + (size_t)j * lda];
    }
  }
  return 0;
}
inline void RefInverseFromLuReal(int n, int lda, const std::vector<double>& lu,
                                 const std::vector<int>& ipiv, std::vector<double>* C) {
  C->assign((size_t)n * n, 0.0);
  for (int j = 0; j < n; ++j) {
    std::vector<double> col(n, 0.0);
    col[j] = 1.0;
    for (int kk = 0; kk < n; ++kk) std::swap(col[kk], col[ipiv[(size_t)kk] - 1]);
    for (int i = 1; i < n; ++i) {
      double s = col[i];
      for (int mm = 0; mm < i; ++mm) s -= lu[(size_t)i + (size_t)mm * lda] * col[mm];
      col[i] = s;
    }
    for (int i = n - 1; i >= 0; --i) {
      double s = col[i];
      for (int mm = i + 1; mm < n; ++mm) s -= lu[(size_t)i + (size_t)mm * lda] * col[mm];
      col[i] = s / lu[(size_t)i + (size_t)i * lda];
    }
    for (int i = 0; i < n; ++i) (*C)[(size_t)i + (size_t)j * n] = col[i];
  }
}
inline void RefInverseFromLuCplx(int n, int lda, const std::vector<std::complex<double>>& lu,
                                 const std::vector<int>& ipiv,
                                 std::vector<std::complex<double>>* C) {
  C->assign((size_t)n * n, std::complex<double>(0, 0));
  for (int j = 0; j < n; ++j) {
    std::vector<std::complex<double>> col(n, std::complex<double>(0, 0));
    col[j] = std::complex<double>(1, 0);
    for (int kk = 0; kk < n; ++kk) std::swap(col[kk], col[ipiv[(size_t)kk] - 1]);
    for (int i = 1; i < n; ++i) {
      std::complex<double> s = col[i];
      for (int mm = 0; mm < i; ++mm) s -= lu[(size_t)i + (size_t)mm * lda] * col[mm];
      col[i] = s;
    }
    for (int i = n - 1; i >= 0; --i) {
      std::complex<double> s = col[i];
      for (int mm = i + 1; mm < n; ++mm) s -= lu[(size_t)i + (size_t)mm * lda] * col[mm];
      col[i] = s / lu[(size_t)i + (size_t)i * lda];
    }
    for (int i = 0; i < n; ++i) (*C)[(size_t)i + (size_t)j * n] = col[i];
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

// ── 存储打包/解码 ──────────────────────────────────────────────────────────────
template <typename T>
std::vector<char> PackVec(const std::vector<T>& v) {
  const char* b = reinterpret_cast<const char*>(v.data());
  return std::vector<char>(b, b + v.size() * sizeof(T));
}
inline std::vector<char> PackReal(BsTestType t, const std::vector<double>& src) {
  if (t == kST) {
    std::vector<float> v(src.size());
    for (size_t i = 0; i < src.size(); ++i) v[i] = (float)src[i];
    return PackVec(v);
  }
  return PackVec(src);
}
inline std::vector<char> PackCplx(BsTestType t, const std::vector<std::complex<double>>& src) {
  if (t == kCT) {
    std::vector<cuComplex> v(src.size());
    for (size_t i = 0; i < src.size(); ++i) v[i] = CF((float)src[i].real(), (float)src[i].imag());
    return PackVec(v);
  }
  std::vector<cuDoubleComplex> v(src.size());
  for (size_t i = 0; i < src.size(); ++i) v[i] = CZ(src[i].real(), src[i].imag());
  return PackVec(v);
}
inline void DecodeReal(BsTestType t, const std::vector<char>& bytes, int count,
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
inline void DecodeCplx(BsTestType t, const std::vector<char>& bytes, int count,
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

// ── 被测符号函数指针 typedef（⚠ `(*)args` 不带外层括号 —— SA-0119 坑#5）──────────
#define BS_GEQRF(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, int, int, T* const*, int, T* const*, int*, int);
BS_GEQRF(Sgeqrf, float) BS_GEQRF(Dgeqrf, double)
BS_GEQRF(Cgeqrf, cuComplex) BS_GEQRF(Zgeqrf, cuDoubleComplex)
#undef BS_GEQRF
#define BS_GELS(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, int, T* const*, int, T* const*, int, int*, int*, int);
BS_GELS(Sgels, float) BS_GELS(Dgels, double)
BS_GELS(Cgels, cuComplex) BS_GELS(Zgels, cuDoubleComplex)
#undef BS_GELS
#define BS_MATINV(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, int, const T* const*, int, T* const*, int, int*, int);
BS_MATINV(Smatinv, float) BS_MATINV(Dmatinv, double)
BS_MATINV(Cmatinv, cuComplex) BS_MATINV(Zmatinv, cuDoubleComplex)
#undef BS_MATINV

inline cublasStatus_t CallGeqrf(BsTestType t, void* fn, cublasHandle_t h, int m, int n,
                                const void* Aarray, int lda, const void* TauArray, int* info,
                                int batch) {
  switch (t) {
    case kST: return ((SgeqrfFn)fn)(h, m, n, (float* const*)Aarray, lda, (float* const*)TauArray, info, batch);
    case kDT: return ((DgeqrfFn)fn)(h, m, n, (double* const*)Aarray, lda, (double* const*)TauArray, info, batch);
    case kCT: return ((CgeqrfFn)fn)(h, m, n, (cuComplex* const*)Aarray, lda, (cuComplex* const*)TauArray, info, batch);
    default:  return ((ZgeqrfFn)fn)(h, m, n, (cuDoubleComplex* const*)Aarray, lda, (cuDoubleComplex* const*)TauArray, info, batch);
  }
}
inline cublasStatus_t CallGels(BsTestType t, void* fn, cublasHandle_t h,
                               cublasOperation_t trans, int m, int n, int nrhs,
                               const void* Aarray, int lda, const void* Carray, int ldc,
                               int* info, void* devInfo, int batch) {
  int* di = static_cast<int*>(devInfo);  // devInfo = 设备数组（可 nullptr）
  switch (t) {
    case kST: return ((SgelsFn)fn)(h, trans, m, n, nrhs, (float* const*)Aarray, lda, (float* const*)Carray, ldc, info, di, batch);
    case kDT: return ((DgelsFn)fn)(h, trans, m, n, nrhs, (double* const*)Aarray, lda, (double* const*)Carray, ldc, info, di, batch);
    case kCT: return ((CgelsFn)fn)(h, trans, m, n, nrhs, (cuComplex* const*)Aarray, lda, (cuComplex* const*)Carray, ldc, info, di, batch);
    default:  return ((ZgelsFn)fn)(h, trans, m, n, nrhs, (cuDoubleComplex* const*)Aarray, lda, (cuDoubleComplex* const*)Carray, ldc, info, di, batch);
  }
}
inline cublasStatus_t CallMatinv(BsTestType t, void* fn, cublasHandle_t h, int n,
                                 const void* Aarray, int lda, const void* AinvArray, int lda_inv,
                                 void* info, int batch) {
  int* inf = static_cast<int*>(info);  // matinv info = **设备数组**[batchSize]（内核写）
  switch (t) {
    case kST: return ((SmatinvFn)fn)(h, n, (const float* const*)Aarray, lda, (float* const*)AinvArray, lda_inv, inf, batch);
    case kDT: return ((DmatinvFn)fn)(h, n, (const double* const*)Aarray, lda, (double* const*)AinvArray, lda_inv, inf, batch);
    case kCT: return ((CmatinvFn)fn)(h, n, (const cuComplex* const*)Aarray, lda, (cuComplex* const*)AinvArray, lda_inv, inf, batch);
    default:  return ((ZmatinvFn)fn)(h, n, (const cuDoubleComplex* const*)Aarray, lda, (cuDoubleComplex* const*)AinvArray, lda_inv, inf, batch);
  }
}

std::string SymName(BsTestType t, const char* op) {
  return std::string("cublas") + TypeName(t) + op;
}

// ── 退化路由小工具：产物/官方同输入 → rc 一致 + 指定原因计数 +1 + local 不动 ────
void RunRoute(const BsHooks& hooks, const char* name, int reason,
              const std::function<cublasStatus_t()>& prod_call,
              const std::function<cublasStatus_t()>& off_call, int* failures) {
  const BsSnapshot before = SnapshotHooks(hooks);
  const cublasStatus_t rc_p = prod_call();
  const cublasStatus_t rc_o = off_call();
  const BsSnapshot after = SnapshotHooks(hooks);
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
// 用例 1：matinv 容差（4 类型 × n × batch；Ainv vs CPU 参照 + 模型 A·Ainv≈I +
//         A 只读 + info=设备数组[0] + vs 官方 + 跨运行逐位）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasBsFamily, MatinvTolerance) {
  BsHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  const int ns[2] = {3, 5};
  for (int t = 0; t < 4; ++t) {
    const BsTestType tt = static_cast<BsTestType>(t);
    for (int ni = 0; ni < 2; ++ni) {
      const int n = ns[ni], lda = n + 1, batch = 2;  // lda>n：padding 不动也验证
      std::vector<double> srcD;
      std::vector<std::complex<double>> srcC;
      for (int b = 0; b < batch; ++b) {
        if (TypeIsCplx(tt)) {
          std::vector<std::complex<double>> one;
          GenDiagDomCplx(n, lda, 200 + t * 10 + ni, &one);
          srcC.insert(srcC.end(), one.begin(), one.end());
        } else {
          std::vector<double> one;
          GenDiagDomReal(n, lda, 200 + t * 10 + ni, &one);
          srcD.insert(srcD.end(), one.begin(), one.end());
        }
      }
      std::vector<char> src = TypeIsCplx(tt) ? PackCplx(tt, srcC) : PackReal(tt, srcD);
      // 设备：A（batch × lda×n）+ Ainv（batch × lda_inv×n，sentinel）+ info（batch，999）
      const int es = TypeElemSize(tt);
      DevBuf aBuf, invBuf, aArr, invArr, infoBuf;
      if (!aBuf.Put(src.data(), src.size())) { ++failures; continue; }
      std::vector<char> invInit((size_t)batch * lda * n * es, (char)0x5A);
      if (!invBuf.Put(invInit.data(), invInit.size())) { ++failures; continue; }
      std::vector<uintptr_t> aPtrs((size_t)batch), invPtrs((size_t)batch);
      for (int b = 0; b < batch; ++b) {
        aPtrs[(size_t)b] = static_cast<uintptr_t>(aBuf.ptr) + (size_t)b * lda * n * es;
        invPtrs[(size_t)b] = static_cast<uintptr_t>(invBuf.ptr) + (size_t)b * lda * n * es;
      }
      if (!aArr.Put(aPtrs.data(), aPtrs.size() * sizeof(uintptr_t)) ||
          !invArr.Put(invPtrs.data(), invPtrs.size() * sizeof(uintptr_t))) { ++failures; continue; }
      std::vector<int> infoInit((size_t)batch, 999);
      if (!infoBuf.Put(infoInit.data(), infoInit.size() * sizeof(int))) { ++failures; continue; }

      const std::string sname = SymName(tt, "matinvBatched");
      void* prod = ProdSym(sname.c_str());
      void* off = OffSym(sname.c_str());
      if (!prod || !off) { ++failures; continue; }
      // 产物 matinv。
      const cublasStatus_t rc_p =
          CallMatinv(tt, prod, h, n, DPc(aArr.ptr), lda, DPc(invArr.ptr), lda,
                     DPw(infoBuf.ptr), batch);
      SyncDefault();
      ++prod_calls;
      // 官方 matinv（独立 A 副本 + Ainv + info）。
      // ⚠ 官方指针数组必须指向**官方自己的缓冲**（aBufO/invBufO）—— 复用产物指针会让
      //   官方把逆写进产物 Ainv 缓冲（读回污染 + 自洽比成产物逆 vs 官方逆；SA-0133 坑#5）。
      // ⚠ 顺序：先 Put 分配缓冲（.ptr 才有效）→ 再建指针数组 → 再上传指针数组。
      DevBuf aBufO, invBufO, aArrO, invArrO, infoBufO;
      std::vector<int> infoInitO((size_t)batch, 999);
      if (!aBufO.Put(src.data(), src.size()) ||
          !invBufO.Put(invInit.data(), invInit.size()) ||
          !infoBufO.Put(infoInitO.data(), infoInitO.size() * sizeof(int))) { ++failures; continue; }
      std::vector<uintptr_t> aPtrsO((size_t)batch), invPtrsO((size_t)batch);
      for (int b = 0; b < batch; ++b) {
        aPtrsO[(size_t)b] = static_cast<uintptr_t>(aBufO.ptr) + (size_t)b * lda * n * es;
        invPtrsO[(size_t)b] = static_cast<uintptr_t>(invBufO.ptr) + (size_t)b * lda * n * es;
      }
      if (!aArrO.Put(aPtrsO.data(), aPtrsO.size() * sizeof(uintptr_t)) ||
          !invArrO.Put(invPtrsO.data(), invPtrsO.size() * sizeof(uintptr_t))) { ++failures; continue; }
      const cublasStatus_t rc_o =
          CallMatinv(tt, off, h, n, DPc(aArrO.ptr), lda, DPc(invArrO.ptr), lda,
                     DPw(infoBufO.ptr), batch);
      SyncDefault();

      if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
        ++failures;
        std::fprintf(stderr, "    [matinv %s n%d] rc 产物=%d 官方=%d\n", TypeName(tt), n,
                     (int)rc_p, (int)rc_o);
        continue;
      }
      // 读回。
      std::vector<char> invP((size_t)batch * lda * n * es), invO = invP;
      std::vector<char> aAfter((size_t)batch * lda * n * es);
      aBuf.Get(aAfter.data(), aAfter.size());
      invBuf.Get(invP.data(), invP.size());
      invBufO.Get(invO.data(), invO.size());
      std::vector<int> infoP((size_t)batch, -1), infoO((size_t)batch, -1);
      infoBuf.Get(infoP.data(), infoP.size() * sizeof(int));
      infoBufO.Get(infoO.data(), infoO.size() * sizeof(int));
      // info = 设备数组[0]（良态）。
      for (int b = 0; b < batch; ++b) {
        if (infoP[(size_t)b] != 0) {
          ++failures;
          std::fprintf(stderr, "    [matinv %s n%d b%d] info=%d（期望 0）\n", TypeName(tt), n, b,
                       infoP[(size_t)b]);
        }
      }
      // A 只读（逐位 —— matinv 不改 A）。
      if (aAfter != src) {
        ++failures;
        std::fprintf(stderr, "    [matinv %s n%d] A 被改写（期望只读）\n", TypeName(tt), n);
      }
      const double rtol = TypeRtol(tt);
      for (int b = 0; b < batch; ++b) {
        // CPU 参照逆。
        std::vector<char> refInvBytes;
        if (TypeIsCplx(tt)) {
          std::vector<std::complex<double>> refA(
              srcC.begin() + (size_t)b * lda * n, srcC.begin() + (size_t)(b + 1) * lda * n);
          std::vector<std::complex<double>> lu = refA;
          std::vector<int> ipiv;
          RefLuCplx(n, lda, &lu, &ipiv);
          std::vector<std::complex<double>> refInv;
          RefInverseFromLuCplx(n, lda, lu, ipiv, &refInv);
          std::vector<char> gotBytes((size_t)lda * n * es);
          std::vector<char> offBytes((size_t)lda * n * es);
          // 读回第 b 个矩阵（lda 步距全量）。
          std::vector<char> allP((size_t)batch * lda * n * es), allO = allP;
          invBuf.Get(allP.data(), allP.size());
          invBufO.Get(allO.data(), allO.size());
          gotBytes.assign(allP.begin() + (size_t)b * lda * n * es, allP.end());
          offBytes.assign(allO.begin() + (size_t)b * lda * n * es, allO.end());
          std::vector<std::complex<double>> got, off;
          DecodeCplx(tt, gotBytes, lda * n, &got);
          DecodeCplx(tt, offBytes, lda * n, &off);
          // 参照逆是 n×n 紧密；产物是 lda 步距 → 逐元素比前 n 行。
          std::vector<std::complex<double>> gotC, refC, offC;
          for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
              gotC.push_back(got[(size_t)i + (size_t)j * lda]);
              refC.push_back(refInv[(size_t)i + (size_t)j * n]);
              // ⚠ 官方也抽成 n 步距 offC 再比 —— 初版 RelErrCplx(gotC[n步距], off[lda步距])
              //   错位比较 → e=1.0 假红（坑#6）。
              offC.push_back(off[(size_t)i + (size_t)j * lda]);
            }
          const double e_ref = RelErrCplx(gotC, refC);
          const double e_off = RelErrCplx(gotC, offC);  // 产物 vs 官方（同 n 步距逐元素）
          if (!(e_ref <= rtol)) { ++failures; std::fprintf(stderr, "    [matinv %s n%d b%d vs ref] e=%.3e\n", TypeName(tt), n, b, e_ref); }
          if (!(e_off <= rtol)) { ++failures; std::fprintf(stderr, "    [matinv %s n%d b%d vs off] e=%.3e\n", TypeName(tt), n, b, e_off); }
          // 模型 A·Ainv≈I（用参照 LU 的 A 原阵）。
          // A·Ainv：refA（lda 步距）× gotC（n 紧密）→ I。
          double model = 0.0;
          for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
              std::complex<double> s(0, 0);
              // ⚠ A[i,kk] = refA[i + kk*lda]（列主序行 i 列 kk）—— 初版误写 refA[kk + i*lda]
              //   = A[kk,i] = A^T → 算成 A^T·Ainv≠I 假红（SA-0133 坑#6）。
              for (int kk = 0; kk < n; ++kk) s += refA[(size_t)i + (size_t)kk * lda] * gotC[(size_t)kk + (size_t)j * n];
              const std::complex<double> want = (i == j) ? std::complex<double>(1, 0) : std::complex<double>(0, 0);
              model = std::max(model, std::abs(s - want));
            }
          }
          if (!(model <= rtol)) { ++failures; std::fprintf(stderr, "    [matinv %s n%d b%d 模型 A·Ainv] %.3e\n", TypeName(tt), n, b, model); }
        } else {
          std::vector<double> refA(
              srcD.begin() + (size_t)b * lda * n, srcD.begin() + (size_t)(b + 1) * lda * n);
          std::vector<double> lu = refA;
          std::vector<int> ipiv;
          RefLuReal(n, lda, &lu, &ipiv);
          std::vector<double> refInv;
          RefInverseFromLuReal(n, lda, lu, ipiv, &refInv);
          std::vector<char> allP((size_t)batch * lda * n * es), allO = allP;
          invBuf.Get(allP.data(), allP.size());
          invBufO.Get(allO.data(), allO.size());
          std::vector<double> got, off;
          { std::vector<char> slice(allP.begin() + (size_t)b * lda * n * es, allP.end());
            DecodeReal(tt, slice, lda * n, &got); }
          { std::vector<char> slice(allO.begin() + (size_t)b * lda * n * es, allO.end());
            DecodeReal(tt, slice, lda * n, &off); }
          std::vector<double> gotC, refC;
          for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
              gotC.push_back(got[(size_t)i + (size_t)j * lda]);
              refC.push_back(refInv[(size_t)i + (size_t)j * n]);
            }
          const double e_ref = RelErrReal(gotC, refC);
          // 产物 vs 官方：逐元素（lda 步距全量比前 n 行）。
          double e_off = 0;
          for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
              e_off = std::max(e_off, std::fabs(got[(size_t)i + (size_t)j * lda] - off[(size_t)i + (size_t)j * lda]));
          if (!(e_ref <= rtol)) { ++failures; std::fprintf(stderr, "    [matinv %s n%d b%d vs ref] e=%.3e\n", TypeName(tt), n, b, e_ref); }
          if (!(e_off <= rtol)) { ++failures; std::fprintf(stderr, "    [matinv %s n%d b%d vs off] e=%.3e\n", TypeName(tt), n, b, e_off); }
          double model = 0.0;
          for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
              double s = 0;
              // ⚠ A[i,kk] = refA[i + kk*lda]（坑#6：初版误用 refA[kk + i*lda] = A^T）。
              for (int kk = 0; kk < n; ++kk) s += refA[(size_t)i + (size_t)kk * lda] * gotC[(size_t)kk + (size_t)j * n];
              model = std::max(model, std::fabs(s - (i == j ? 1.0 : 0.0)));
            }
          }
          if (!(model <= rtol)) { ++failures; std::fprintf(stderr, "    [matinv %s n%d b%d 模型 A·Ainv] %.3e\n", TypeName(tt), n, b, model); }
        }
      }
      // 跨运行逐位自洽（重传 → 再调产物 → Ainv 逐位一致）。
      // ⚠ 重传必须用 Upload（同 ptr）—— Put 会 Free+重新 Alloc（新 ptr），指针数组
      //   invArr 仍指旧已释放 ptr → 第二次调用写已释放内存 → 垃圾恒不等（坑#6）。
      if (!invBuf.Upload(invInit.data(), invInit.size())) { ++failures; continue; }
      CallMatinv(tt, prod, h, n, DPc(aArr.ptr), lda, DPc(invArr.ptr), lda, DPw(infoBuf.ptr), batch);
      SyncDefault();
      ++prod_calls;
      std::vector<char> invP2((size_t)batch * lda * n * es);
      invBuf.Get(invP2.data(), invP2.size());
      if (invP != invP2) {
        ++failures;
        std::fprintf(stderr, "    [matinv %s n%d] 跨运行自洽失败\n", TypeName(tt), n);
      }
    }
  }
  // 钩子 Δ：8 case（4 类型 × 2 n）× 2 产物调用 = 16 local。分类型各 4。matinv 操作 16。
  const BsSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 16 || snap.s != 4 || snap.d != 4 || snap.c != 4 || snap.z != 4 ||
      snap.matinv != 16 || snap.geqrf != 0 || snap.gels != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu matinv=%llu geqrf=%llu gels=%llu（期望 16/4/4/4/4/16/0/0）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z, snap.matinv, snap.geqrf, snap.gels);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 2：gels 容差（4 类型 × 方形/tall × nrhs；解 vs CPU 参照 + vs 官方 +
//         devInfo=0 + info=host 标量 0 + A_after vs 参照（实数）+ 跨运行逐位）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasBsFamily, GelsTolerance) {
  BsHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  // 形状：方形（m=n）与 tall（m=n+2）；nrhs=2。
  struct Shape { int m, n; };
  const Shape shapes[2] = {{4, 4}, {6, 4}};
  for (int t = 0; t < 4; ++t) {
    const BsTestType tt = static_cast<BsTestType>(t);
    for (int si = 0; si < 2; ++si) {
      const int m = shapes[si].m, n = shapes[si].n, nrhs = 2, lda = m, ldc = m, batch = 2;
      std::vector<double> srcD, rhsD;
      std::vector<std::complex<double>> srcC, rhsC;
      for (int b = 0; b < batch; ++b) {
        if (TypeIsCplx(tt)) {
          std::vector<std::complex<double>> one, rone;
          GenDiagDomRectCplx(m, n, lda, 300 + t * 10 + si, &one);
          GenRhsCplx(m, nrhs, ldc, 400 + t * 10 + si, &rone);
          srcC.insert(srcC.end(), one.begin(), one.end());
          rhsC.insert(rhsC.end(), rone.begin(), rone.end());
        } else {
          std::vector<double> one, rone;
          GenDiagDomRectReal(m, n, lda, 300 + t * 10 + si, &one);
          GenRhsReal(m, nrhs, ldc, 400 + t * 10 + si, &rone);
          srcD.insert(srcD.end(), one.begin(), one.end());
          rhsD.insert(rhsD.end(), rone.begin(), rone.end());
        }
      }
      std::vector<char> srcA = TypeIsCplx(tt) ? PackCplx(tt, srcC) : PackReal(tt, srcD);
      std::vector<char> srcB = TypeIsCplx(tt) ? PackCplx(tt, rhsC) : PackReal(tt, rhsD);
      const int es = TypeElemSize(tt);
      // 产物装置：A（原地）+ C（原地）+ devInfo（batch，999）。
      DevBuf aBuf, cBuf, aArr, cArr, diBuf;
      if (!aBuf.Put(srcA.data(), srcA.size()) || !cBuf.Put(srcB.data(), srcB.size())) { ++failures; continue; }
      std::vector<uintptr_t> aPtrs((size_t)batch), cPtrs((size_t)batch);
      for (int b = 0; b < batch; ++b) {
        aPtrs[(size_t)b] = static_cast<uintptr_t>(aBuf.ptr) + (size_t)b * lda * m * es;
        cPtrs[(size_t)b] = static_cast<uintptr_t>(cBuf.ptr) + (size_t)b * ldc * nrhs * es;
      }
      std::vector<int> diInit((size_t)batch, 999);
      if (!aArr.Put(aPtrs.data(), aPtrs.size() * sizeof(uintptr_t)) ||
          !cArr.Put(cPtrs.data(), cPtrs.size() * sizeof(uintptr_t)) ||
          !diBuf.Put(diInit.data(), diInit.size() * sizeof(int))) { ++failures; continue; }

      const std::string sname = SymName(tt, "gelsBatched");
      void* prod = ProdSym(sname.c_str());
      void* off = OffSym(sname.c_str());
      if (!prod || !off) { ++failures; continue; }
      int infoP = 999;
      const cublasStatus_t rc_p =
          CallGels(tt, prod, h, CUBLAS_OP_N, m, n, nrhs, DPc(aArr.ptr), lda, DPc(cArr.ptr), ldc,
                   &infoP, DPw(diBuf.ptr), batch);
      SyncDefault();
      ++prod_calls;
      // 官方（独立装置）。⚠ 官方指针数组必须指向官方自己的缓冲（aBufO/cBufO）——
      //   复用产物指针会让官方对产物已 QR 的 A 二次 QR、把解写进产物 C 缓冲（坑#5）。
      //   顺序：先 Put 分配 → 再建指针数组 → 再上传。
      DevBuf aBufO, cBufO, aArrO, cArrO, diBufO;
      std::vector<int> diInitO((size_t)batch, 999);
      if (!aBufO.Put(srcA.data(), srcA.size()) || !cBufO.Put(srcB.data(), srcB.size()) ||
          !diBufO.Put(diInitO.data(), diInitO.size() * sizeof(int))) { ++failures; continue; }
      std::vector<uintptr_t> aPtrsO((size_t)batch), cPtrsO((size_t)batch);
      for (int b = 0; b < batch; ++b) {
        aPtrsO[(size_t)b] = static_cast<uintptr_t>(aBufO.ptr) + (size_t)b * lda * m * es;
        cPtrsO[(size_t)b] = static_cast<uintptr_t>(cBufO.ptr) + (size_t)b * ldc * nrhs * es;
      }
      if (!aArrO.Put(aPtrsO.data(), aPtrsO.size() * sizeof(uintptr_t)) ||
          !cArrO.Put(cPtrsO.data(), cPtrsO.size() * sizeof(uintptr_t))) { ++failures; continue; }
      int infoO = 999;
      const cublasStatus_t rc_o =
          CallGels(tt, off, h, CUBLAS_OP_N, m, n, nrhs, DPc(aArrO.ptr), lda, DPc(cArrO.ptr), ldc,
                   &infoO, DPw(diBufO.ptr), batch);
      SyncDefault();
      if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
        ++failures;
        std::fprintf(stderr, "    [gels %s m%d n%d] rc 产物=%d 官方=%d\n", TypeName(tt), m, n,
                     (int)rc_p, (int)rc_o);
        continue;
      }
      // info = host 标量 0（契约）。
      if (infoP != 0) { ++failures; std::fprintf(stderr, "    [gels %s] info=%d（期望 0）\n", TypeName(tt), infoP); }
      // devInfo = 0（良态满秩）。
      std::vector<int> diP((size_t)batch, -1);
      diBuf.Get(diP.data(), diP.size() * sizeof(int));
      for (int b = 0; b < batch; ++b) {
        if (diP[(size_t)b] != 0) { ++failures; std::fprintf(stderr, "    [gels %s b%d] devInfo=%d（期望 0）\n", TypeName(tt), b, diP[(size_t)b]); }
      }
      // 读回 C（解）+ A_after。
      std::vector<char> cP((size_t)batch * ldc * nrhs * es), cO = cP;
      std::vector<char> aP((size_t)batch * lda * m * es), aO = aP;
      cBuf.Get(cP.data(), cP.size());
      cBufO.Get(cO.data(), cO.size());
      aBuf.Get(aP.data(), aP.size());
      const double rtol = TypeRtol(tt);
      for (int b = 0; b < batch; ++b) {
        // CPU 参照解（X 类型分支内声明 —— 实/复不同）。
        std::vector<char> cSliceP, cSliceO;
        if (TypeIsCplx(tt)) {
          std::vector<std::complex<double>> refA(
              srcC.begin() + (size_t)b * lda * m, srcC.begin() + (size_t)(b + 1) * lda * m);
          std::vector<std::complex<double>> refB(
              rhsC.begin() + (size_t)b * ldc * nrhs, rhsC.begin() + (size_t)(b + 1) * ldc * nrhs);
          std::vector<std::complex<double>> X;
          RefGelsCplx(m, n, nrhs, refA, refB, lda, ldc, &X);
          cSliceP.assign(cP.begin() + (size_t)b * ldc * nrhs * es, cP.end());
          cSliceO.assign(cO.begin() + (size_t)b * ldc * nrhs * es, cO.end());
          std::vector<std::complex<double>> got, off;
          DecodeCplx(tt, cSliceP, ldc * nrhs, &got);
          DecodeCplx(tt, cSliceO, ldc * nrhs, &off);
          std::vector<std::complex<double>> gotX, offX;
          for (int j = 0; j < nrhs; ++j)
            for (int i = 0; i < n; ++i) {
              gotX.push_back(got[(size_t)i + (size_t)j * ldc]);
              offX.push_back(off[(size_t)i + (size_t)j * ldc]);
            }
          const double e_ref = RelErrCplx(gotX, X);
          const double e_off = RelErrCplx(gotX, offX);
          if (!(e_ref <= rtol)) { ++failures; std::fprintf(stderr, "    [gels %s m%d n%d b%d vs ref] e=%.3e\n", TypeName(tt), m, n, b, e_ref); }
          if (!(e_off <= rtol)) { ++failures; std::fprintf(stderr, "    [gels %s m%d n%d b%d vs off] e=%.3e\n", TypeName(tt), m, n, b, e_off); }
        } else {
          std::vector<double> refA(
              srcD.begin() + (size_t)b * lda * m, srcD.begin() + (size_t)(b + 1) * lda * m);
          std::vector<double> refB(
              rhsD.begin() + (size_t)b * ldc * nrhs, rhsD.begin() + (size_t)(b + 1) * ldc * nrhs);
          std::vector<double> X;
          RefGelsReal(m, n, nrhs, refA, refB, lda, ldc, &X);
          cSliceP.assign(cP.begin() + (size_t)b * ldc * nrhs * es, cP.end());
          cSliceO.assign(cO.begin() + (size_t)b * ldc * nrhs * es, cO.end());
          std::vector<double> got, off;
          DecodeReal(tt, cSliceP, ldc * nrhs, &got);
          DecodeReal(tt, cSliceO, ldc * nrhs, &off);
          std::vector<double> gotX, offX;
          for (int j = 0; j < nrhs; ++j)
            for (int i = 0; i < n; ++i) {
              gotX.push_back(got[(size_t)i + (size_t)j * ldc]);
              offX.push_back(off[(size_t)i + (size_t)j * ldc]);
            }
          const double e_ref = RelErrReal(gotX, X);
          double e_off = 0;
          for (size_t i = 0; i < gotX.size(); ++i) e_off = std::max(e_off, std::fabs(gotX[i] - offX[i]));
          if (!(e_ref <= rtol)) { ++failures; std::fprintf(stderr, "    [gels %s m%d n%d b%d vs ref] e=%.3e\n", TypeName(tt), m, n, b, e_ref); }
          if (!(e_off <= rtol)) { ++failures; std::fprintf(stderr, "    [gels %s m%d n%d b%d vs off] e=%.3e\n", TypeName(tt), m, n, b, e_off); }
        }
      }
      // A_after vs CPU 参照 QR（**仅实数** —— 复数 A_after 与官方约定分歧已申报；
      // 且本参照复数用 kPhaseBeta 与内核 kRealSignBeta 不同 → 不复比）。
      if (!TypeIsCplx(tt)) {
        for (int b = 0; b < batch; ++b) {
          std::vector<double> refA(
              srcD.begin() + (size_t)b * lda * m, srcD.begin() + (size_t)(b + 1) * lda * m);
          std::vector<double> tau;
          RefGeqrfReal(m, n, lda, &refA, &tau);
          std::vector<char> aSlice(aP.begin() + (size_t)b * lda * m * es, aP.end());
          std::vector<double> got;
          DecodeReal(tt, aSlice, lda * m, &got);
          double e = 0;
          for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i)
              e = std::max(e, std::fabs(got[(size_t)i + (size_t)j * lda] - refA[(size_t)i + (size_t)j * lda]));
          if (!(e <= rtol)) { ++failures; std::fprintf(stderr, "    [gels %s m%d n%d b%d A_after vs ref] e=%.3e\n", TypeName(tt), m, n, b, e); }
        }
      }
      // 跨运行逐位自洽。
      // ⚠ 重传用 Upload（同 ptr）—— Put 重分配使指针数组失效（坑#6）。A/C 被首次调用
      //   原地改写 → 必须重传原 A/B；devInfo 重传 sentinel。
      if (!aBuf.Upload(srcA.data(), srcA.size()) || !cBuf.Upload(srcB.data(), srcB.size()) ||
          !diBuf.Upload(diInit.data(), diInit.size() * sizeof(int))) { ++failures; continue; }
      int infoP2 = 999;
      CallGels(tt, prod, h, CUBLAS_OP_N, m, n, nrhs, DPc(aArr.ptr), lda, DPc(cArr.ptr), ldc,
               &infoP2, DPw(diBuf.ptr), batch);
      SyncDefault();
      ++prod_calls;
      // ⚠ cP2/aP2 各自尺寸 = 对应缓冲（C=batch*ldc*nrhs*es / A=batch*lda*m*es）——
      //   初版 aP2 = cP2 给了 C 尺寸（< A 缓冲）→ aP≠aP2 恒真假红（坑#6）。
      std::vector<char> cP2((size_t)batch * ldc * nrhs * es);
      std::vector<char> aP2((size_t)batch * lda * m * es);
      cBuf.Get(cP2.data(), cP2.size());
      aBuf.Get(aP2.data(), aP2.size());
      if (cP != cP2 || aP != aP2) {
        ++failures;
        std::fprintf(stderr, "    [gels %s m%d n%d] 跨运行自洽失败\n", TypeName(tt), m, n);
      }
    }
  }
  // 钩子 Δ：8 case × 2 产物调用 = 16 local。分类型各 4。gels 操作 16。
  const BsSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 16 || snap.s != 4 || snap.d != 4 || snap.c != 4 || snap.z != 4 ||
      snap.gels != 16 || snap.geqrf != 0 || snap.matinv != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu gels=%llu（期望 16/16）\n", snap.local, snap.gels);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 3：geqrf 容差（S/D × 方形/tall；A_after/tau vs CPU 参照 + 模型 Q·R≈A +
//         vs 官方 + info=host 0 + 跨运行逐位）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasBsFamily, GeqrfTolerance) {
  BsHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  struct Shape { int m, n; };
  const Shape shapes[2] = {{4, 4}, {6, 4}};  // 方形 + tall（geqrf 仅 S/D）
  for (int t = 0; t < 2; ++t) {  // 仅 S/D（C/Z = EP）
    const BsTestType tt = static_cast<BsTestType>(t);
    for (int si = 0; si < 2; ++si) {
      const int m = shapes[si].m, n = shapes[si].n, lda = m, batch = 2;
      std::vector<double> srcD;
      for (int b = 0; b < batch; ++b) {
        std::vector<double> one;
        GenDiagDomRectReal(m, n, lda, 500 + t * 10 + si, &one);
        srcD.insert(srcD.end(), one.begin(), one.end());
      }
      std::vector<char> srcA = PackReal(tt, srcD);
      const int es = TypeElemSize(tt);
      const int k = (m < n) ? m : n;
      // 产物装置：A（原地）+ tau（batch × k，sentinel）+ info host。
      DevBuf aBuf, tauBuf, aArr, tauArr;
      if (!aBuf.Put(srcA.data(), srcA.size())) { ++failures; continue; }
      std::vector<char> tauInit((size_t)batch * k * es, (char)0x5A);
      if (!tauBuf.Put(tauInit.data(), tauInit.size())) { ++failures; continue; }
      std::vector<uintptr_t> aPtrs((size_t)batch), tauPtrs((size_t)batch);
      for (int b = 0; b < batch; ++b) {
        aPtrs[(size_t)b] = static_cast<uintptr_t>(aBuf.ptr) + (size_t)b * lda * m * es;
        tauPtrs[(size_t)b] = static_cast<uintptr_t>(tauBuf.ptr) + (size_t)b * k * es;
      }
      if (!aArr.Put(aPtrs.data(), aPtrs.size() * sizeof(uintptr_t)) ||
          !tauArr.Put(tauPtrs.data(), tauPtrs.size() * sizeof(uintptr_t))) { ++failures; continue; }

      const std::string sname = SymName(tt, "geqrfBatched");
      void* prod = ProdSym(sname.c_str());
      void* off = OffSym(sname.c_str());
      if (!prod || !off) { ++failures; continue; }
      int infoP = 999;
      const cublasStatus_t rc_p =
          CallGeqrf(tt, prod, h, m, n, DPc(aArr.ptr), lda, DPc(tauArr.ptr), &infoP, batch);
      SyncDefault();
      ++prod_calls;
      // 官方（独立装置）。⚠ 官方指针数组必须指向官方自己的缓冲（aBufO/tauBufO）——
      //   复用产物指针会让官方把 QR 写进产物 A 缓冲（二次 QR + 读回污染；坑#5）。
      //   顺序：先 Put 分配 → 再建指针数组 → 再上传。
      DevBuf aBufO, tauBufO, aArrO, tauArrO;
      if (!aBufO.Put(srcA.data(), srcA.size()) || !tauBufO.Put(tauInit.data(), tauInit.size())) { ++failures; continue; }
      std::vector<uintptr_t> aPtrsO((size_t)batch), tauPtrsO((size_t)batch);
      for (int b = 0; b < batch; ++b) {
        aPtrsO[(size_t)b] = static_cast<uintptr_t>(aBufO.ptr) + (size_t)b * lda * m * es;
        tauPtrsO[(size_t)b] = static_cast<uintptr_t>(tauBufO.ptr) + (size_t)b * k * es;
      }
      if (!aArrO.Put(aPtrsO.data(), aPtrsO.size() * sizeof(uintptr_t)) ||
          !tauArrO.Put(tauPtrsO.data(), tauPtrsO.size() * sizeof(uintptr_t))) { ++failures; continue; }
      int infoO = 999;
      const cublasStatus_t rc_o =
          CallGeqrf(tt, off, h, m, n, DPc(aArrO.ptr), lda, DPc(tauArrO.ptr), &infoO, batch);
      SyncDefault();
      if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
        ++failures;
        std::fprintf(stderr, "    [geqrf %s m%d n%d] rc 产物=%d 官方=%d\n", TypeName(tt), m, n,
                     (int)rc_p, (int)rc_o);
        continue;
      }
      if (infoP != 0) { ++failures; std::fprintf(stderr, "    [geqrf %s] info=%d（期望 0）\n", TypeName(tt), infoP); }
      // 读回。
      std::vector<char> aP((size_t)batch * lda * m * es), aO = aP;
      std::vector<char> tauP((size_t)batch * k * es), tauO = tauP;
      aBuf.Get(aP.data(), aP.size());
      aBufO.Get(aO.data(), aO.size());
      tauBuf.Get(tauP.data(), tauP.size());
      const double rtol = TypeRtol(tt);
      for (int b = 0; b < batch; ++b) {
        std::vector<double> refA(
            srcD.begin() + (size_t)b * lda * m, srcD.begin() + (size_t)(b + 1) * lda * m);
        std::vector<double> tauRef;
        RefGeqrfReal(m, n, lda, &refA, &tauRef);
        std::vector<char> aSlice(aP.begin() + (size_t)b * lda * m * es, aP.end());
        std::vector<double> gotA;
        DecodeReal(tt, aSlice, lda * m, &gotA);
        std::vector<char> tauSlice(tauP.begin() + (size_t)b * k * es, tauP.end());
        std::vector<double> gotTau;
        DecodeReal(tt, tauSlice, k, &gotTau);
        // A_after vs 参照。
        double e_a = 0;
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < m; ++i)
            e_a = std::max(e_a, std::fabs(gotA[(size_t)i + (size_t)j * lda] - refA[(size_t)i + (size_t)j * lda]));
        if (!(e_a <= rtol)) { ++failures; std::fprintf(stderr, "    [geqrf %s m%d n%d b%d A vs ref] e=%.3e\n", TypeName(tt), m, n, b, e_a); }
        // tau vs 参照。
        double e_t = 0;
        for (int i = 0; i < k; ++i) e_t = std::max(e_t, std::fabs(gotTau[(size_t)i] - tauRef[(size_t)i]));
        if (!(e_t <= rtol)) { ++failures; std::fprintf(stderr, "    [geqrf %s m%d n%d b%d tau vs ref] e=%.3e\n", TypeName(tt), m, n, b, e_t); }
        // 模型 Q·R≈A。
        const double model = RefQrModelErrReal(m, n, lda,
            std::vector<double>(srcD.begin() + (size_t)b * lda * m, srcD.begin() + (size_t)(b + 1) * lda * m),
            gotA, gotTau);
        if (!(model <= rtol)) { ++failures; std::fprintf(stderr, "    [geqrf %s m%d n%d b%d 模型] %.3e\n", TypeName(tt), m, n, b, model); }
        // vs 官方（A_after 容差）。
        std::vector<char> aSliceO(aO.begin() + (size_t)b * lda * m * es, aO.end());
        std::vector<double> gotAO;
        DecodeReal(tt, aSliceO, lda * m, &gotAO);
        double e_off = 0;
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < m; ++i)
            e_off = std::max(e_off, std::fabs(gotA[(size_t)i + (size_t)j * lda] - gotAO[(size_t)i + (size_t)j * lda]));
        if (!(e_off <= rtol)) { ++failures; std::fprintf(stderr, "    [geqrf %s m%d n%d b%d A vs off] e=%.3e\n", TypeName(tt), m, n, b, e_off); }
      }
      // 跨运行逐位自洽。⚠ 重传用 Upload（同 ptr）—— Put 会重分配使指针数组失效（坑#6）。
      //   A 被首次调用原地 QR → 必须重传原 A；tau 重传 sentinel。
      if (!aBuf.Upload(srcA.data(), srcA.size()) || !tauBuf.Upload(tauInit.data(), tauInit.size())) { ++failures; continue; }
      int infoP2 = 999;
      CallGeqrf(tt, prod, h, m, n, DPc(aArr.ptr), lda, DPc(tauArr.ptr), &infoP2, batch);
      SyncDefault();
      ++prod_calls;
      // ⚠ tauP2 尺寸 = tau 缓冲（batch*k*es），不是 A 缓冲（初版 tauP2 = aP2 给了 A 尺寸
      //   → Get 超量失败 → tauP2 保持 aP2 值 → 恒不等假红；坑#6）。
      std::vector<char> aP2((size_t)batch * lda * m * es);
      std::vector<char> tauP2((size_t)batch * k * es);
      aBuf.Get(aP2.data(), aP2.size());
      tauBuf.Get(tauP2.data(), tauP2.size());
      if (aP != aP2 || tauP != tauP2) {
        ++failures;
        std::fprintf(stderr, "    [geqrf %s m%d n%d] 跨运行自洽失败\n", TypeName(tt), m, n);
      }
    }
  }
  // 钩子 Δ：4 case（2 类型 × 2 形状）× 2 产物调用 = 8 local。s/d 各 4。geqrf 操作 8。
  const BsSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 8 || snap.s != 4 || snap.d != 4 || snap.geqrf != 8 || snap.gels != 0 ||
      snap.matinv != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu geqrf=%llu（期望 8/4/4/8）\n",
                 snap.local, snap.s, snap.d, snap.geqrf);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 4：geqrf C/Z = EP（弱桩 + 调用经产物 = 官方执行 + bs 钩子 Δ=0）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasBsFamily, GeqrfCplxEpForward) {
  BsHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  for (int t = 2; t < 4; ++t) {  // C/Z
    const BsTestType tt = static_cast<BsTestType>(t);
    const std::string sname = SymName(tt, "geqrfBatched");
    // binding = WEAK（EP 弱桩，非强定义）。
    const auto info = QueryDynamicSymbol(ProductPath(), sname.c_str());
    if (info.binding != SymbolBinding::kWeak || !info.defined) {
      ++failures;
      std::fprintf(stderr, "    [ep %s] binding 非弱桩（EP 申报失败）\n", TypeName(tt));
    }
    void* prod = ProdSym(sname.c_str());
    void* off = OffSym(sname.c_str());
    if (!prod || !off) { ++failures; continue; }
    // 良态 3×3 复数。
    const int m = 3, n = 3, lda = 3;
    std::vector<std::complex<double>> srcC;
    {
      std::vector<std::complex<double>> one;
      GenDiagDomCplx(n, lda, 600 + t, &one);
      srcC = one;
    }
    std::vector<char> srcA = PackCplx(tt, srcC);
    const int es = TypeElemSize(tt);
    const int k = (m < n) ? m : n;
    // 产物装置 + 官方装置（同输入）。
    DevBuf aP, tauP, aArrP, tauArrP, aO, tauO, aArrO, tauArrO;
    std::vector<char> tauInit((size_t)k * es, (char)0x5A);
    std::vector<uintptr_t> aPtrs = {static_cast<uintptr_t>(0)};
    if (!aP.Put(srcA.data(), srcA.size()) || !tauP.Put(tauInit.data(), tauInit.size()) ||
        !aO.Put(srcA.data(), srcA.size()) || !tauO.Put(tauInit.data(), tauInit.size())) { ++failures; continue; }
    aPtrs[0] = static_cast<uintptr_t>(aP.ptr);
    std::vector<uintptr_t> tauPtrsP = {static_cast<uintptr_t>(tauP.ptr)};
    // ⚠ 官方 A 指针必须指向官方自己的缓冲 aO（复用 aP 会让官方对产物已 QR 的 aP 二次
    //   QR、aO 从未写 → 「产物≠官方」假失败；坑#5）。
    std::vector<uintptr_t> aPtrsO = {static_cast<uintptr_t>(aO.ptr)};
    std::vector<uintptr_t> tauPtrsO = {static_cast<uintptr_t>(tauO.ptr)};
    if (!aArrP.Put(aPtrs.data(), 8) || !tauArrP.Put(tauPtrsP.data(), 8) ||
        !aArrO.Put(aPtrsO.data(), 8) || !tauArrO.Put(tauPtrsO.data(), 8)) { ++failures; continue; }
    const BsSnapshot before = SnapshotHooks(hooks);
    int infoP = 999, infoO = 999;
    const cublasStatus_t rc_p =
        CallGeqrf(tt, prod, h, m, n, DPc(aArrP.ptr), lda, DPc(tauArrP.ptr), &infoP, 1);
    SyncDefault();
    const cublasStatus_t rc_o =
        CallGeqrf(tt, off, h, m, n, DPc(aArrO.ptr), lda, DPc(tauArrO.ptr), &infoO, 1);
    SyncDefault();
    const BsSnapshot after = SnapshotHooks(hooks);
    // rc 一致（产物 = 官方 —— EP 转发）。
    if (rc_p != rc_o || rc_p != CUBLAS_STATUS_SUCCESS) {
      ++failures;
      std::fprintf(stderr, "    [ep %s] rc 产物=%d 官方=%d\n", TypeName(tt), (int)rc_p, (int)rc_o);
    }
    // bs 钩子 Δ=0（EP 不经 family 本地路径）。
    if (after.local != before.local || after.geqrf != before.geqrf) {
      ++failures;
      std::fprintf(stderr, "    [ep %s] 钩子动了（local %llu→%llu）—— EP 不应计数\n", TypeName(tt),
                   before.local, after.local);
    }
    // 结果一致（A_after 逐位 —— 同一官方实现）。
    std::vector<char> aPb((size_t)m * lda * es), aOb = aPb;
    aP.Get(aPb.data(), aPb.size());
    aO.Get(aOb.data(), aOb.size());
    if (aPb != aOb) {
      ++failures;
      std::fprintf(stderr, "    [ep %s] A_after 产物≠官方（EP 应逐位一致）\n", TypeName(tt));
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 5：退化路由（官方健康 → 转发 + 计数 + rc 一致 + local 不动）
//   排除崩溃面：gels nrhs=0（官方段错误）、geqrf m<n（官方堆损坏）—— 隔离探针。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasBsFamily, ForwardDegenerateRouting) {
  BsHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  // 公共装置：1 个 3×3 良态阵（D 型，S/D 通用）。
  const int n = 3, lda = 3;
  std::vector<double> hA;
  GenDiagDomReal(n, lda, 700, &hA);
  std::vector<char> srcA = PackReal(kDT, hA);
  DevBuf aBuf, tauBuf, cBuf, invBuf, infoBuf, diBuf, aArr, tauArr, cArr, invArr, diArr;
  std::vector<uintptr_t> aPtr = {0}, tauPtr = {0}, cPtr = {0}, invPtr = {0};
  if (!aBuf.Put(srcA.data(), srcA.size())) { ++failures; }
  aPtr[0] = static_cast<uintptr_t>(aBuf.ptr);
  std::vector<char> tauInit(3 * 8, (char)0x5A), cInit(3 * 8, 0), invInit(3 * 3 * 8, (char)0x5A);
  std::vector<int> infoInit(1, 999), diInit(1, 999);
  if (!tauBuf.Put(tauInit.data(), tauInit.size()) || !cBuf.Put(cInit.data(), cInit.size()) ||
      !invBuf.Put(invInit.data(), invInit.size()) || !infoBuf.Put(infoInit.data(), 4) ||
      !diBuf.Put(diInit.data(), 4)) { ++failures; }
  tauPtr[0] = static_cast<uintptr_t>(tauBuf.ptr);
  cPtr[0] = static_cast<uintptr_t>(cBuf.ptr);
  invPtr[0] = static_cast<uintptr_t>(invBuf.ptr);
  if (!aArr.Put(aPtr.data(), 8) || !tauArr.Put(tauPtr.data(), 8) || !cArr.Put(cPtr.data(), 8) ||
      !invArr.Put(invPtr.data(), 8) || !diArr.Put(diInit.data(), 4)) { ++failures; }
  if (failures != 0) { OffDestroy()(h); EXPECT_EQ(failures, 0); return; }

  const std::string gD = SymName(kDT, "geqrfBatched");
  const std::string ld = SymName(kDT, "gelsBatched");
  const std::string ms = SymName(kST, "matinvBatched");
  const std::string md = SymName(kDT, "matinvBatched");
  void* gDprod = ProdSym(gD.c_str()); void* gDoff = OffSym(gD.c_str());
  void* ldprod = ProdSym(ld.c_str()); void* ldoff = OffSym(ld.c_str());
  void* msprod = ProdSym(ms.c_str()); void* msoff = OffSym(ms.c_str());
  void* mdprod = ProdSym(md.c_str()); void* mdoff = OffSym(md.c_str());
  (void)msprod;
  (void)msoff;

  // matinv n=33 → 官方 rc=7（shape_unsupported；文档 n>32 特性）。
  if (mdprod && mdoff) {
    RunRoute(hooks, "matinv_n33", kBsRejectShapeUnsupported,
             [&] { return CallMatinv(kDT, mdprod, h, 33, DPc(aArr.ptr), 33, DPc(invArr.ptr), 33, DPw(infoBuf.ptr), 1); },
             [&] { return CallMatinv(kDT, mdoff, h, 33, DPc(aArr.ptr), 33, DPc(invArr.ptr), 33, DPw(infoBuf.ptr), 1); },
             &failures);
  }
  // matinv lda<n → 官方 rc=7（leading_dim）。
  if (mdprod && mdoff) {
    RunRoute(hooks, "matinv_lda_small", kBsRejectLeadingDim,
             [&] { return CallMatinv(kDT, mdprod, h, n, DPc(aArr.ptr), 2, DPc(invArr.ptr), lda, DPw(infoBuf.ptr), 1); },
             [&] { return CallMatinv(kDT, mdoff, h, n, DPc(aArr.ptr), 2, DPc(invArr.ptr), lda, DPw(infoBuf.ptr), 1); },
             &failures);
  }
  // matinv batch0 → 官方 rc=0（batch_nonpositive）。
  if (mdprod && mdoff) {
    RunRoute(hooks, "matinv_batch0", kBsRejectBatchNonPositive,
             [&] { return CallMatinv(kDT, mdprod, h, n, DPc(aArr.ptr), lda, DPc(invArr.ptr), lda, DPw(infoBuf.ptr), 0); },
             [&] { return CallMatinv(kDT, mdoff, h, n, DPc(aArr.ptr), lda, DPc(invArr.ptr), lda, DPw(infoBuf.ptr), 0); },
             &failures);
  }
  // matinv nullHandle → 官方 rc=1（null_handle）。
  if (mdprod && mdoff) {
    RunRoute(hooks, "matinv_nullHandle", kBsRejectNullHandle,
             [&] { return CallMatinv(kDT, mdprod, nullptr, n, DPc(aArr.ptr), lda, DPc(invArr.ptr), lda, DPw(infoBuf.ptr), 1); },
             [&] { return CallMatinv(kDT, mdoff, nullptr, n, DPc(aArr.ptr), lda, DPc(invArr.ptr), lda, DPw(infoBuf.ptr), 1); },
             &failures);
  }
  // geqrf batch0 → 官方 rc=0（batch_nonpositive）。
  if (gDprod && gDoff) {
    RunRoute(hooks, "geqrf_batch0", kBsRejectBatchNonPositive,
             [&] { int i = 999; return CallGeqrf(kDT, gDprod, h, n, n, DPc(aArr.ptr), lda, DPc(tauArr.ptr), &i, 0); },
             [&] { int i = 999; return CallGeqrf(kDT, gDoff, h, n, n, DPc(aArr.ptr), lda, DPc(tauArr.ptr), &i, 0); },
             &failures);
  }
  // geqrf nullInfo → 官方 rc=7（null_pointer；**与 getrs 的 rc=0 不同**）。
  if (gDprod && gDoff) {
    RunRoute(hooks, "geqrf_nullInfo", kBsRejectNullPointer,
             [&] { return CallGeqrf(kDT, gDprod, h, n, n, DPc(aArr.ptr), lda, DPc(tauArr.ptr), nullptr, 1); },
             [&] { return CallGeqrf(kDT, gDoff, h, n, n, DPc(aArr.ptr), lda, DPc(tauArr.ptr), nullptr, 1); },
             &failures);
  }
  // gels m<n → 官方 rc=15（shape_unsupported）。
  if (ldprod && ldoff) {
    RunRoute(hooks, "gels_mlt_n", kBsRejectShapeUnsupported,
             [&] { int i = 999; return CallGels(kDT, ldprod, h, CUBLAS_OP_N, 2, 3, 1, DPc(aArr.ptr), 3, DPc(cArr.ptr), 3, &i, DPw(diArr.ptr), 1); },
             [&] { int i = 999; return CallGels(kDT, ldoff, h, CUBLAS_OP_N, 2, 3, 1, DPc(aArr.ptr), 3, DPc(cArr.ptr), 3, &i, DPw(diArr.ptr), 1); },
             &failures);
  }
  // gels trans=T → 官方 rc=15（trans_unsupported）。
  if (ldprod && ldoff) {
    RunRoute(hooks, "gels_transT", kBsRejectTransUnsupported,
             [&] { int i = 999; return CallGels(kDT, ldprod, h, CUBLAS_OP_T, n, n, 1, DPc(aArr.ptr), lda, DPc(cArr.ptr), lda, &i, DPw(diArr.ptr), 1); },
             [&] { int i = 999; return CallGels(kDT, ldoff, h, CUBLAS_OP_T, n, n, 1, DPc(aArr.ptr), lda, DPc(cArr.ptr), lda, &i, DPw(diArr.ptr), 1); },
             &failures);
  }
  // ⚠⚠ gels nullA（Aarray=NULL）**不进共享套件**（SA-0133 坑#8 + 红线 D 毒化纪律）：
  //   官方 gels 对 NULL Aarray **不检查就启动内核** → geqrSolve_batch_kernel 读 0x0 →
  //   **device fault 毒化上下文**（compute-sanitizer 实证：Invalid __global__ read of
  //   size 8, Access to 0x0, at geqrSolve_batch_kernel<double,...> in libcublas.so.13.real，
  //   ~/sa0133/logs/sanitizer_bs.log）→ 后续所有 GPU 测试崩（cuMemAlloc/cublasCreate 失败，
  //   实测全量 598 skip + 118 fail 的根因）。产物准入对 Aarray==NULL 拒绝（null_pointer）
  //   → 转发（hybrid 正常面，忠实官方）—— 但转发即复现官方毒化。
  //   **取证（隔离探针，一进程一 case）**：fresh 进程官方 gels nullA rc=14（probe_cplx_gels）；
  //   null_pointer 拒绝分支本身已由 geqrf_nullInfo / gels_nullInfo 覆盖（同枚举同 `||` 分支，
  //   那两条 rc 稳定已 RunRoute 验证）。沿 SA-0125 getrs device-info 段错误先例：
  //   官方崩/毒化路径只进隔离探针，不进共享套件。
  // gels nullInfo → 官方 rc=7（null_pointer）。
  if (ldprod && ldoff) {
    RunRoute(hooks, "gels_nullInfo", kBsRejectNullPointer,
             [&] { return CallGels(kDT, ldprod, h, CUBLAS_OP_N, n, n, 1, DPc(aArr.ptr), lda, DPc(cArr.ptr), lda, nullptr, DPw(diArr.ptr), 1); },
             [&] { return CallGels(kDT, ldoff, h, CUBLAS_OP_N, n, n, 1, DPc(aArr.ptr), lda, DPc(cArr.ptr), lda, nullptr, DPw(diArr.ptr), 1); },
             &failures);
  }

  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 6：binding（10 符号 STB_GLOBAL + defined = T；geqrf C/Z = STB_WEAK = EP）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasBsFamily, BindingTenStrongPlusEpWeak) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  const std::string path = ProductPath();
  static const char* const kStrong[10] = {
      "cublasSgeqrfBatched", "cublasDgeqrfBatched",
      "cublasSgelsBatched", "cublasDgelsBatched", "cublasCgelsBatched", "cublasZgelsBatched",
      "cublasSmatinvBatched", "cublasDmatinvBatched", "cublasCmatinvBatched", "cublasZmatinvBatched",
  };
  int global_defined = 0;
  for (const char* name : kStrong) {
    const auto info = QueryDynamicSymbol(path, name);
    if (info.binding == SymbolBinding::kGlobal && info.defined) ++global_defined;
  }
  EXPECT_EQ(global_defined, 10);
  // geqrf C/Z = EP 弱桩。
  static const char* const kWeak[2] = {"cublasCgeqrfBatched", "cublasZgeqrfBatched"};
  int weak_defined = 0;
  for (const char* name : kWeak) {
    const auto info = QueryDynamicSymbol(path, name);
    if (info.binding == SymbolBinding::kWeak && info.defined) ++weak_defined;
  }
  EXPECT_EQ(weak_defined, 2);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 7：reset 全清零 + 枚举契约（11 条名字 + 顺序 + 越界防御）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasBsFamily, ResetZeroesAndEnumLayout) {
  BsHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  // 触发一个转发（matinv null handle）使某计数非零，再 reset 验证全清零。
  const int n = 3, lda = 3;
  std::vector<double> hA;
  GenDiagDomReal(n, lda, 701, &hA);
  std::vector<char> srcA = PackReal(kDT, hA);
  DevBuf aBuf, invBuf, infoBuf, aArr, invArr;
  std::vector<uintptr_t> aPtr = {static_cast<uintptr_t>(0)}, invPtr = {static_cast<uintptr_t>(0)};
  ASSERT_TRUE(aBuf.Put(srcA.data(), srcA.size()));
  aPtr[0] = static_cast<uintptr_t>(aBuf.ptr);
  std::vector<char> invInit(3 * 3 * 8, (char)0x5A);
  std::vector<int> infoInit(1, 999);
  ASSERT_TRUE(invBuf.Put(invInit.data(), invInit.size()));
  invPtr[0] = static_cast<uintptr_t>(invBuf.ptr);
  ASSERT_TRUE(aArr.Put(aPtr.data(), 8));
  ASSERT_TRUE(invArr.Put(invPtr.data(), 8));
  ASSERT_TRUE(infoBuf.Put(infoInit.data(), 4));
  void* mprod = ProdSym("cublasDmatinvBatched");
  ASSERT_TRUE(mprod != nullptr);
  CallMatinv(kDT, mprod, nullptr, n, DPc(aArr.ptr), lda, DPc(invArr.ptr), lda, DPw(infoBuf.ptr), 1);
  hooks.reset();
  const BsSnapshot snap = SnapshotHooks(hooks);
  EXPECT_EQ(snap.local, 0u);
  EXPECT_EQ(snap.geqrf, 0u);
  EXPECT_EQ(snap.gels, 0u);
  EXPECT_EQ(snap.matinv, 0u);
  for (int i = 0; i < kBsReasonCount; ++i) EXPECT_EQ(snap.reject[static_cast<size_t>(i)], 0u);

  // 枚举契约。
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物");
  CountFn reject = (CountFn)ProdSym("opencuda_cublas_bs_reject_count");
  ASSERT_TRUE(reject != nullptr);
  static const char* const kNames[kBsReasonCount] = {
      "null_handle", "shape_nonpositive", "leading_dim", "batch_nonpositive", "null_pointer",
      "trans_unsupported", "shape_unsupported", "stream", "device_array", "aliasing",
      "driver_launch"};
  for (int i = 0; i < kBsReasonCount; ++i) {
    EXPECT_STR_EQ(opencuda::cublas::BsRejectReasonName(i), kNames[i]);
  }
  EXPECT_EQ(reject(-1), 0ull);
  EXPECT_EQ(reject(kBsReasonCount), 0ull);
}
