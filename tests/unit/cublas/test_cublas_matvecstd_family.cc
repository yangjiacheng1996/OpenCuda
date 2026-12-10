// OpenCuda · 单元测试 · matvec 标准格式族（SA-0120）
//
// 任务：T-cublas-v1-l2-matvec-std · SA-0120（阶段 1 批次 1/3：symv/trmv/gbmv 34 符号）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   SA-0120 给 34 个 W 符号加强定义（symv 10 / trmv 12 / gbmv 12；本地 = 新内核
//   matvec_std_kernel.cu，3 族 × 4 类型 + trmv copy ×4；block-per-output + 固定
//   树归约 → 跨运行逐位自洽）：
//   → 数值容差：symv（4 类型 × uplo L/U × {_v2, _v2_64}）/ trmv（uplo×trans×diag
//     代表组合，in-place 固有）/ gbmv（trans N/T × 4 类型 + band）：
//     产物 vs CPU 高精度参考（容差）+ 产物 vs 官方（容差）+ 跨运行逐位自洽 + 钩子 Δ。
//     容差（探针实测裕量 ≥15×）：fp32 输出（S/C）rtol=1e-5；fp64 输出（D/Z）rtol=1e-10。
//   → alpha/beta 短状态机复刻（**三族互不相同** —— 探针钉死）：symv 恒读 A/x
//     （alpha==0 也读）；gbmv (alpha==0∧beta≠0) 不读 A/x；trmv 无标量。
//     产物 observable == 官方 observable（clean 逐位 / NaN 两侧一致）。
//   → 退化路由（探针实证官方健康 → 转发 + 计数 + rc 一致 + local 不动）：
//     n0/m0（rc=0）/incx2（rc=0 no-op —— 与 gemv 的任意步长不同）/uplo7+uploFull
//     （rc=7 XERBLA —— 三族都校验）/trans7（rc=7）/diag7（rc=7）/ldaBad（rc=7）/
//     klNeg+kuNeg（rc=7）/null_x（rc=0 no-op —— 与 gemv 的 rc=7 不同）。
//   → NULL handle：三族都 rc=1 不崩（逐族探针 —— 与 SA-0119 混合 gemv 的段错误不同）。
//   → DEVICE 指针模式：symv/gbmv **设备标量缓冲**（SA-0117 坑#2）→ 转发 + 计数 +
//     恢复 HOST + sanity；trmv 无标量 → DEVICE 模式也本地（指针模式无关）。
//   → in-place（symv/gbmv x==y）→ 转发 + inplace 计数（官方正确支持 —— 探针实证；
//     本地 block-per-output 内核有跨 block 竞态 → 准入边界）。trmv in-place 固有
//     → 本地 scratch 两阶段（数值容差用例已覆盖）。
//   → binding：34 符号在产物 .dynsym 全部 STB_GLOBAL + defined（W→T 证明）。
//   → 计数行为：reset 全清零；14 条枚举名字 + 顺序钉死（含越界防御）。
//
// ── 排除出共享套件的路径（§9.2.1#3 + 红线 D；探针证据在 ~/sa0120/out/）────────
//   * 官方 v1（毒化共享堆 —— SA-0111~0117 纪律；v1 用 CPU 参照）；
//   * NULL 数据指针（官方 rc=0 no-op 但沿 SA-0117 纪律不进共享套件的**值断言** ——
//     本文件只断言 rc 一致 + 计数，不断言 y 值）；
//   * inc≠1 的 no-op quirk 的 y 值（只断言 rc + 计数）；
//   * trmv scratch 超限（n > 262144）转发路径（官方需要 n² 的 A —— 无法在测试里
//     构造合法输入；计数 + 枚举契约验证存在，无值级覆盖 —— 诚实标注报告 §8）。
//
// ── 硬规矩对照（§9.2.1 + SA-0118/0119 十坑）──────────────────────────────────
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁；DEVICE 模式跑完**恢复 HOST**；
//     官方与产物独立缓冲同输入；
//   * BLAS 向量永远设备缓冲（坑#9/SA-0117 坑#4）；DEVICE 标量永远设备缓冲（坑#2）；
//   * 读回缓冲 ≤ 分配宽度（DevBuf::Get 拒绝超量 —— 坑#3 空洞通过假绿）；
//   * **测试用本批符号**（坑#4：cublasSgemv_v2 是 SA-0021 的 T，用它会测别人家）；
//   * 参考缓冲拷贝在 Gen 之后（坑#8）；dlsym name = 真符号名（坑#9/SA-0118 坑#8）；
//   * 函数指针 typedef 宏 `(*)args` 不带外层括号（SA-0119 坑#5）。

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
#include "libcudart/cublas/cublas_matvecstd_stats.h"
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

constexpr int kMvsReasonCount = opencuda::cublas::kMatvecStdRejectReasonCount;
using opencuda::cublas::kMatvecStdRejectNullHandle;
using opencuda::cublas::kMatvecStdRejectNullPointer;
using opencuda::cublas::kMatvecStdRejectUploInvalid;
using opencuda::cublas::kMatvecStdRejectTransUnsupported;
using opencuda::cublas::kMatvecStdRejectDiagInvalid;
using opencuda::cublas::kMatvecStdRejectShapeNonPositive;
using opencuda::cublas::kMatvecStdRejectIncNotOne;
using opencuda::cublas::kMatvecStdRejectBandInvalid;
using opencuda::cublas::kMatvecStdRejectLeadingDim;
using opencuda::cublas::kMatvecStdRejectDimTooLarge;
using opencuda::cublas::kMatvecStdRejectInplace;
using opencuda::cublas::kMatvecStdRejectDeviceMode;
using opencuda::cublas::kMatvecStdRejectStream;
using opencuda::cublas::kMatvecStdRejectDriverLaunch;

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
using SetPointerModeFn = decltype(&::cublasSetPointerMode_v2);
CreateFn OffCreate() { return OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2"); }
DestroyFn OffDestroy() { return OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2"); }
SetPointerModeFn OffSetPointerMode() {
  return OfficialSymbol<SetPointerModeFn>(kCublasSoname, "cublasSetPointerMode_v2");
}

// ── 钩子 + 快照 ───────────────────────────────────────────────────────────────
using CountFn = unsigned long long (*)(int);
using TotalFn = unsigned long long (*)(void);
using ResetFn = void (*)(void);

struct MvsHooks {
  CountFn reject = nullptr;
  TotalFn local = nullptr, symv = nullptr, trmv = nullptr, gbmv = nullptr;
  TotalFn s = nullptr, d = nullptr, c = nullptr, z = nullptr;
  ResetFn reset = nullptr;
};
struct MvsSnapshot {
  unsigned long long local = 0, symv = 0, trmv = 0, gbmv = 0;
  unsigned long long s = 0, d = 0, c = 0, z = 0;
  std::vector<unsigned long long> reject;
};

bool ResolveMvsHooks(MvsHooks* h, std::string* err) {
  h->reject = (CountFn)ProdSym("opencuda_cublas_matvecstd_reject_count");
  h->local = (TotalFn)ProdSym("opencuda_cublas_matvecstd_local_count");
  h->symv = (TotalFn)ProdSym("opencuda_cublas_matvecstd_symv_local_count");
  h->trmv = (TotalFn)ProdSym("opencuda_cublas_matvecstd_trmv_local_count");
  h->gbmv = (TotalFn)ProdSym("opencuda_cublas_matvecstd_gbmv_local_count");
  h->s = (TotalFn)ProdSym("opencuda_cublas_matvecstd_s_local_count");
  h->d = (TotalFn)ProdSym("opencuda_cublas_matvecstd_d_local_count");
  h->c = (TotalFn)ProdSym("opencuda_cublas_matvecstd_c_local_count");
  h->z = (TotalFn)ProdSym("opencuda_cublas_matvecstd_z_local_count");
  h->reset = (ResetFn)ProdSym("opencuda_cublas_matvecstd_admit_reset_stats");
  if (!h->reject || !h->local || !h->symv || !h->trmv || !h->gbmv || !h->s || !h->d || !h->c ||
      !h->z || !h->reset) {
    *err = "产物里缺少 matvec 标准格式族强定义或钩子";
    return false;
  }
  return true;
}

MvsSnapshot SnapshotHooks(const MvsHooks& h) {
  MvsSnapshot snap;
  snap.local = h.local();
  snap.symv = h.symv();
  snap.trmv = h.trmv();
  snap.gbmv = h.gbmv();
  snap.s = h.s();
  snap.d = h.d();
  snap.c = h.c();
  snap.z = h.z();
  snap.reject.resize(static_cast<size_t>(kMvsReasonCount), 0);
  for (int i = 0; i < kMvsReasonCount; ++i) {
    snap.reject[static_cast<size_t>(i)] = h.reject(i);
  }
  return snap;
}

bool GpuPrerequisites(MvsHooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveMvsHooks(h, err);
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

// ── FP 工具（全尾数熵；SA-0117/0118/0119 同款）────────────────────────────────────
float GenF32(uint32_t h) {
  const uint32_t sign = (h & 1u) << 31;
  const uint32_t exp = 100u + ((h >> 1) % 31u);
  const uint32_t mant = (h >> 6) & 0x7FFFFFu;
  float f;
  const uint32_t b = sign | (exp << 23) | mant;
  std::memcpy(&f, &b, 4);
  return f;
}
float NanF() { float x = 0.0f; uint32_t b = 0x7fc00000u; std::memcpy(&x, &b, 4); return x; }
inline cuComplex CF(float re, float im) { cuComplex v; v.x = re; v.y = im; return v; }
inline cuDoubleComplex CZ(double re, double im) { cuDoubleComplex v; v.x = re; v.y = im; return v; }

// ── 类型标签（0=S fp32 / 1=D fp64 / 2=C cuComplex / 3=Z cuDoubleComplex）──────────
enum MvsType { kST = 0, kDT = 1, kCT = 2, kZT = 3 };
inline int TypeElemSize(MvsType t) {
  return (t == kST) ? 4 : (t == kDT) ? 8 : (t == kCT) ? 8 : 16;
}
inline bool TypeIsCplx(MvsType t) { return t == kCT || t == kZT; }
// 容差（探针实测裕量：S 6.1e-8 / D 1.3e-15 / C 1.6e-7 / trmv C 6.8e-7 /
// gbmv C 2.0e-7 → fp32 族 rtol=1e-5 ≥15×；fp64 族 1e-10 »1000×）。
inline double TypeRtol(MvsType t) { return (t == kDT || t == kZT) ? 1e-10 : 1e-5; }
inline const char* TypeName(MvsType t) {
  return (t == kST) ? "S" : (t == kDT) ? "D" : (t == kCT) ? "C" : "Z";
}
inline int TypeFam(MvsType t) {
  return t == kST ? opencuda::cublas::kMatvecStdTS
       : t == kDT ? opencuda::cublas::kMatvecStdTD
       : t == kCT ? opencuda::cublas::kMatvecStdTC
                  : opencuda::cublas::kMatvecStdTZ;
}

// ── 参考（host；fp64 累加；语义 = 探针钉死的官方语义）────────────────────────────
// symv 实数：S(i,j) = 存储三角元素（uplo=L → (max,min)；U → (min,max)）。
inline std::vector<double> RefSymvReal(int n, const std::vector<double>& A, int lda, int uplo,
                                       const std::vector<double>& x, double alpha,
                                       const std::vector<double>& y0, double beta) {
  std::vector<double> y(n, 0.0);
  for (int i = 0; i < n; ++i) {
    double acc = 0.0;
    for (int j = 0; j < n; ++j) {
      const int r = std::max(i, j), c = std::min(i, j);
      const int rr = (uplo == 0) ? r : c;
      const int cc = (uplo == 0) ? c : r;
      acc += A[(size_t)rr + (size_t)cc * lda] * x[(size_t)j];
    }
    y[i] = alpha * acc + beta * y0[i];
  }
  return y;
}
inline std::vector<std::complex<double>> RefSymvCplx(
    int n, const std::vector<std::complex<double>>& A, int lda, int uplo,
    const std::vector<std::complex<double>>& x, std::complex<double> alpha,
    const std::vector<std::complex<double>>& y0, std::complex<double> beta) {
  std::vector<std::complex<double>> y(n);
  for (int i = 0; i < n; ++i) {
    std::complex<double> acc(0.0, 0.0);
    for (int j = 0; j < n; ++j) {
      const int r = std::max(i, j), c = std::min(i, j);
      const int rr = (uplo == 0) ? r : c;
      const int cc = (uplo == 0) ? c : r;
      acc += A[(size_t)rr + (size_t)cc * lda] * x[(size_t)j];  // 无共轭（symv = 对称）
    }
    y[i] = alpha * acc + beta * y0[i];
  }
  return y;
}
// trmv 实数：y[i] = Σ_j M(i,j)x[j]；M = op(A)（N: A(i,j)；T: A(j,i)）；三角内才有项；
// diag=1（UNIT）→ 对角系数 1。
inline std::vector<double> RefTrmvReal(int n, const std::vector<double>& A, int lda, int uplo,
                                       int trans, int diag, const std::vector<double>& x) {
  std::vector<double> y(n, 0.0);
  for (int i = 0; i < n; ++i) {
    double acc = 0.0;
    for (int j = 0; j < n; ++j) {
      const int a = (trans == 1) ? j : i;
      const int b = (trans == 1) ? i : j;
      const bool in_tri = (uplo == 0) ? (a >= b) : (a <= b);
      if (!in_tri) continue;
      if (a == b && diag == 1) {
        acc += x[(size_t)j];
        continue;
      }
      acc += A[(size_t)a + (size_t)b * lda] * x[(size_t)j];
    }
    y[i] = acc;
  }
  return y;
}
inline std::vector<std::complex<double>> RefTrmvCplx(
    int n, const std::vector<std::complex<double>>& A, int lda, int uplo, int trans, int diag,
    const std::vector<std::complex<double>>& x) {
  std::vector<std::complex<double>> y(n);
  for (int i = 0; i < n; ++i) {
    std::complex<double> acc(0.0, 0.0);
    for (int j = 0; j < n; ++j) {
      const bool is_t = (trans == 1);
      const int a = is_t ? j : i;
      const int b = is_t ? i : j;
      const bool in_tri = (uplo == 0) ? (a >= b) : (a <= b);
      if (!in_tri) continue;
      if (a == b && diag == 1) {
        acc += x[(size_t)j];
        continue;
      }
      acc += A[(size_t)a + (size_t)b * lda] * x[(size_t)j];
    }
    y[i] = acc;
  }
  return y;
}
// gbmv 实数：A 恒 m×n 带状；slot(i,j) = ku+(i-j)+j*lda；band i-j ∈ [-ku, kl]。
// trans=N：y（长 m）[i] = alpha·Σ_j A(i,j)x[j] + beta·y0[i]。
// trans=T：y（长 n）[q] = alpha·Σ_i A(i,q)x[i] + beta·y0[q]（x 长 m）。
inline std::vector<double> RefGbmv(int m, int n, const std::vector<double>& A, int lda, int kl,
                                   int ku, int trans, const std::vector<double>& x, double alpha,
                                   const std::vector<double>& y0, double beta) {
  const int out_len = (trans == 0) ? m : n;
  std::vector<double> y(out_len, 0.0);
  for (int o = 0; o < out_len; ++o) {
    double acc = 0.0;
    if (trans == 0) {
      for (int j = 0; j < n; ++j) {
        const int d = o - j;
        if (d < -ku || d > kl) continue;
        acc += A[(size_t)(ku + d) + (size_t)j * lda] * x[(size_t)j];
      }
    } else {
      for (int i = 0; i < m; ++i) {
        const int d = i - o;
        if (d < -ku || d > kl) continue;
        acc += A[(size_t)(ku + d) + (size_t)o * lda] * x[(size_t)i];
      }
    }
    y[o] = alpha * acc + beta * y0[o];
  }
  return y;
}
inline std::vector<std::complex<double>> RefGbmvCplx(
    int m, int n, const std::vector<std::complex<double>>& A, int lda, int kl, int ku, int trans,
    const std::vector<std::complex<double>>& x, std::complex<double> alpha,
    const std::vector<std::complex<double>>& y0, std::complex<double> beta) {
  const int out_len = (trans == 0) ? m : n;
  std::vector<std::complex<double>> y(out_len);
  for (int o = 0; o < out_len; ++o) {
    std::complex<double> acc(0.0, 0.0);
    if (trans == 0) {
      for (int j = 0; j < n; ++j) {
        const int d = o - j;
        if (d < -ku || d > kl) continue;
        acc += A[(size_t)(ku + d) + (size_t)j * lda] * x[(size_t)j];
      }
    } else {
      for (int i = 0; i < m; ++i) {
        const int d = i - o;
        if (d < -ku || d > kl) continue;
        acc += A[(size_t)(ku + d) + (size_t)o * lda] * x[(size_t)i];
      }
    }
    y[o] = alpha * acc + beta * y0[o];
  }
  return y;
}

// ── 误差度量 + 状态机等价 ────────────────────────────────────────────────────────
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
// 状态机等价：两侧皆 NaN 即一致；否则逐位（clean 值）。NaN 判定 = 任一分量 NaN。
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
#define MVS_SYMV_V2(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const T*, const T*, int, const T*, int, const T*, T*, int);
MVS_SYMV_V2(SsymvV2, float)
MVS_SYMV_V2(DsymvV2, double)
MVS_SYMV_V2(CsymvV2, cuComplex)
MVS_SYMV_V2(ZsymvV2, cuDoubleComplex)
#undef MVS_SYMV_V2
#define MVS_SYMV_64(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const T*, const T*, int64_t, const T*, int64_t, const T*, T*, int64_t);
MVS_SYMV_64(Ssymv64, float)
MVS_SYMV_64(Dsymv64, double)
MVS_SYMV_64(Csymv64, cuComplex)
MVS_SYMV_64(Zsymv64, cuDoubleComplex)
#undef MVS_SYMV_64
#define MVS_TRMV_V2(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const T*, int, T*, int);
MVS_TRMV_V2(StrmvV2, float)
MVS_TRMV_V2(DtrmvV2, double)
MVS_TRMV_V2(CtrmvV2, cuComplex)
MVS_TRMV_V2(ZtrmvV2, cuDoubleComplex)
#undef MVS_TRMV_V2
#define MVS_TRMV_64(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const T*, int64_t, T*, int64_t);
MVS_TRMV_64(Strmv64, float)
MVS_TRMV_64(Ctrmv64, cuComplex)
#undef MVS_TRMV_64
#define MVS_GBMV_V2(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, int, int, const T*, const T*, int, const T*, int, const T*, T*, int);
MVS_GBMV_V2(SgbmvV2, float)
MVS_GBMV_V2(DgbmvV2, double)
MVS_GBMV_V2(CgbmvV2, cuComplex)
MVS_GBMV_V2(ZgbmvV2, cuDoubleComplex)
#undef MVS_GBMV_V2
#define MVS_GBMV_64(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, int64_t, int64_t, const T*, const T*, int64_t, const T*, int64_t, const T*, T*, int64_t);
MVS_GBMV_64(Sgbmv64, float)
MVS_GBMV_64(Cgbmv64, cuComplex)
#undef MVS_GBMV_64
// v1（cublas.h：char 参数、alpha/beta 传值、void 返回）。
using SsymvV1Fn = void (*)(char, int, float, const float*, int, const float*, int, float, float*, int);
using DsymvV1Fn = void (*)(char, int, double, const double*, int, const double*, int, double, double*, int);
using StrmvV1Fn = void (*)(char, char, char, int, const float*, int, float*, int);
using DtrmvV1Fn = void (*)(char, char, char, int, const double*, int, double*, int);
using CtrmvV1Fn = void (*)(char, char, char, int, const cuComplex*, int, cuComplex*, int);
using ZtrmvV1Fn = void (*)(char, char, char, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
using SgbmvV1Fn = void (*)(char, int, int, int, int, float, const float*, int, const float*, int, float, float*, int);
using DgbmvV1Fn = void (*)(char, int, int, int, int, double, const double*, int, const double*, int, double, double*, int);
using CgbmvV1Fn = void (*)(char, int, int, int, int, cuComplex, const cuComplex*, int, const cuComplex*, int, cuComplex, cuComplex*, int);
using ZgbmvV1Fn = void (*)(char, int, int, int, int, cuDoubleComplex, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex, cuDoubleComplex*, int);

inline cublasFillMode_t UploOf(int u) {
  return u == 0 ? CUBLAS_FILL_MODE_LOWER : CUBLAS_FILL_MODE_UPPER;
}
inline cublasDiagType_t DiagOf(int d) {
  return d == 0 ? CUBLAS_DIAG_NON_UNIT : CUBLAS_DIAG_UNIT;
}
inline cublasOperation_t OpOf(int t) {
  return t == 0 ? CUBLAS_OP_N : (t == 1 ? CUBLAS_OP_T : CUBLAS_OP_C);
}

// ── 存储打包/解包（源值 ↔ 存储类型字节）──────────────────────────────────────────
// 源值统一用 float 生成（GenF32）；D/Z 存储 = double（值 = float 精确表示）。
struct MvsData {
  std::vector<char> bytes;  // 存储类型字节（上传设备）
  std::vector<double> dec_r;       // 解码（参考用；实数）
  std::vector<std::complex<double>> dec_c;  // 解码（参考用；复数）
};
template <typename T>
std::vector<char> PackVec(const std::vector<T>& v) {
  const char* b = reinterpret_cast<const char*>(v.data());
  return std::vector<char>(b, b + v.size() * sizeof(T));
}
// 按类型打包实数源（float 生成 → S 存 float / D 存 double）。
MvsData PackReal(MvsType t, const std::vector<float>& src) {
  MvsData d;
  if (t == kST) {
    std::vector<float> v(src.begin(), src.end());
    d.bytes = PackVec(v);
    d.dec_r.assign(v.begin(), v.end());
  } else {
    std::vector<double> v(src.size());
    for (size_t i = 0; i < src.size(); ++i) v[i] = src[i];
    d.bytes = PackVec(v);
    d.dec_r = v;
  }
  return d;
}
// 按类型打包复数源（re/im 各一个 float 源 → C 存 cuComplex / Z 存 cuDoubleComplex）。
MvsData PackCplx(MvsType t, const std::vector<float>& re_src, const std::vector<float>& im_src) {
  MvsData d;
  const size_t n = re_src.size();
  d.dec_c.resize(n);
  if (t == kCT) {
    std::vector<cuComplex> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = CF(re_src[i], im_src[i]);
    d.bytes = PackVec(v);
    for (size_t i = 0; i < n; ++i) d.dec_c[i] = std::complex<double>(v[i].x, v[i].y);
  } else {
    std::vector<cuDoubleComplex> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = CZ(re_src[i], im_src[i]);
    d.bytes = PackVec(v);
    for (size_t i = 0; i < n; ++i) d.dec_c[i] = std::complex<double>(v[i].x, v[i].y);
  }
  return d;
}

// ── 调用分派（fn = ProdSym/OffSym 的 void*；按类型 cast）──────────────────────────
cublasStatus_t CallSymv(MvsType t, void* fn, cublasHandle_t h, int uplo, int n, const void* alpha,
                        const void* A, int lda, const void* x, int incx, const void* beta, void* y,
                        int incy, bool use64) {
  if (use64) {
    switch (t) {
      case kST: return ((Ssymv64Fn)fn)(h, UploOf(uplo), n, (const float*)alpha, (const float*)A, lda, (const float*)x, incx, (const float*)beta, (float*)y, incy);
      case kDT: return ((Dsymv64Fn)fn)(h, UploOf(uplo), n, (const double*)alpha, (const double*)A, lda, (const double*)x, incx, (const double*)beta, (double*)y, incy);
      case kCT: return ((Csymv64Fn)fn)(h, UploOf(uplo), n, (const cuComplex*)alpha, (const cuComplex*)A, lda, (const cuComplex*)x, incx, (const cuComplex*)beta, (cuComplex*)y, incy);
      default: return ((Zsymv64Fn)fn)(h, UploOf(uplo), n, (const cuDoubleComplex*)alpha, (const cuDoubleComplex*)A, lda, (const cuDoubleComplex*)x, incx, (const cuDoubleComplex*)beta, (cuDoubleComplex*)y, incy);
    }
  }
  switch (t) {
    case kST: return ((SsymvV2Fn)fn)(h, UploOf(uplo), n, (const float*)alpha, (const float*)A, lda, (const float*)x, incx, (const float*)beta, (float*)y, incy);
    case kDT: return ((DsymvV2Fn)fn)(h, UploOf(uplo), n, (const double*)alpha, (const double*)A, lda, (const double*)x, incx, (const double*)beta, (double*)y, incy);
    case kCT: return ((CsymvV2Fn)fn)(h, UploOf(uplo), n, (const cuComplex*)alpha, (const cuComplex*)A, lda, (const cuComplex*)x, incx, (const cuComplex*)beta, (cuComplex*)y, incy);
    default: return ((ZsymvV2Fn)fn)(h, UploOf(uplo), n, (const cuDoubleComplex*)alpha, (const cuDoubleComplex*)A, lda, (const cuDoubleComplex*)x, incx, (const cuDoubleComplex*)beta, (cuDoubleComplex*)y, incy);
  }
}
cublasStatus_t CallTrmv(MvsType t, void* fn, cublasHandle_t h, int uplo, int trans, int diag,
                        int n, const void* A, int lda, void* x, int incx, bool use64) {
  if (use64) {
    switch (t) {
      case kST: return ((Strmv64Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const float*)A, lda, (float*)x, incx);
      default: return ((Ctrmv64Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const cuComplex*)A, lda, (cuComplex*)x, incx);
    }
  }
  switch (t) {
    case kST: return ((StrmvV2Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const float*)A, lda, (float*)x, incx);
    case kDT: return ((DtrmvV2Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const double*)A, lda, (double*)x, incx);
    case kCT: return ((CtrmvV2Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const cuComplex*)A, lda, (cuComplex*)x, incx);
    default: return ((ZtrmvV2Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const cuDoubleComplex*)A, lda, (cuDoubleComplex*)x, incx);
  }
}
cublasStatus_t CallGbmv(MvsType t, void* fn, cublasHandle_t h, int trans, int m, int n, int kl,
                        int ku, const void* alpha, const void* A, int lda, const void* x, int incx,
                        const void* beta, void* y, int incy, bool use64) {
  if (use64) {
    switch (t) {
      case kST: return ((Sgbmv64Fn)fn)(h, OpOf(trans), m, n, kl, ku, (const float*)alpha, (const float*)A, lda, (const float*)x, incx, (const float*)beta, (float*)y, incy);
      default: return ((Cgbmv64Fn)fn)(h, OpOf(trans), m, n, kl, ku, (const cuComplex*)alpha, (const cuComplex*)A, lda, (const cuComplex*)x, incx, (const cuComplex*)beta, (cuComplex*)y, incy);
    }
  }
  switch (t) {
    case kST: return ((SgbmvV2Fn)fn)(h, OpOf(trans), m, n, kl, ku, (const float*)alpha, (const float*)A, lda, (const float*)x, incx, (const float*)beta, (float*)y, incy);
    case kDT: return ((DgbmvV2Fn)fn)(h, OpOf(trans), m, n, kl, ku, (const double*)alpha, (const double*)A, lda, (const double*)x, incx, (const double*)beta, (double*)y, incy);
    case kCT: return ((CgbmvV2Fn)fn)(h, OpOf(trans), m, n, kl, ku, (const cuComplex*)alpha, (const cuComplex*)A, lda, (const cuComplex*)x, incx, (const cuComplex*)beta, (cuComplex*)y, incy);
    default: return ((ZgbmvV2Fn)fn)(h, OpOf(trans), m, n, kl, ku, (const cuDoubleComplex*)alpha, (const cuDoubleComplex*)A, lda, (const cuDoubleComplex*)x, incx, (const cuDoubleComplex*)beta, (cuDoubleComplex*)y, incy);
  }
}

// ── 读回解码（y 字节 → double / complex<double> 向量；宽度 = 分配宽度 —— 坑#3）──
// 实数：bytes → vector<double>；复数：bytes → vector<complex<double>>。
bool DecodeYReal(MvsType t, const std::vector<char>& bytes, size_t count,
                 std::vector<double>* out) {
  out->assign(count, 0.0);
  const int es = TypeElemSize(t);
  if (bytes.size() < count * (size_t)es) return false;
  if (t == kST) {
    const float* p = reinterpret_cast<const float*>(bytes.data());
    for (size_t i = 0; i < count; ++i) (*out)[i] = p[i];
  } else {
    const double* p = reinterpret_cast<const double*>(bytes.data());
    for (size_t i = 0; i < count; ++i) (*out)[i] = p[i];
  }
  return true;
}
bool DecodeYCplx(MvsType t, const std::vector<char>& bytes, size_t count,
                 std::vector<std::complex<double>>* out) {
  out->assign(count, std::complex<double>(0.0, 0.0));
  const int es = TypeElemSize(t);
  if (bytes.size() < count * (size_t)es) return false;
  if (t == kCT) {
    const cuComplex* p = reinterpret_cast<const cuComplex*>(bytes.data());
    for (size_t i = 0; i < count; ++i) (*out)[i] = std::complex<double>(p[i].x, p[i].y);
  } else {
    const cuDoubleComplex* p = reinterpret_cast<const cuDoubleComplex*>(bytes.data());
    for (size_t i = 0; i < count; ++i) (*out)[i] = std::complex<double>(p[i].x, p[i].y);
  }
  return true;
}

// ── symv 数值 runner（产物 vs 参考 + vs 官方 + 自洽；返回产物调用次数 = 2）──────
int RunSymvCase(cublasHandle_t h, MvsType t, int uplo, int n, int lda, uint64_t seed, bool use64,
                int* failures) {
  const char* tag = use64 ? "symv64" : "symv";
  // 源：A（lda×n；未用三角 NaN 毒化 —— 不读判据）、x、y0、alpha、beta。
  std::vector<float> A_src((size_t)lda * n), x_src(n), y0_src(n);
  for (size_t q = 0; q < A_src.size(); ++q) A_src[q] = GenF32((uint32_t)(q * 2654435761u + seed));
  for (int q = 0; q < n; ++q) {
    x_src[q] = GenF32((uint32_t)(q * 40503u + seed + 7u));
    y0_src[q] = GenF32((uint32_t)(q * 31337u + seed + 9u));
  }
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const bool used = (uplo == 0) ? (i >= j) : (i <= j);
      if (!used) A_src[(size_t)i + (size_t)j * lda] = NanF();  // 未用三角毒化
    }
  const MvsData A = TypeIsCplx(t)
                        ? PackCplx(t, A_src, A_src)  // 占位 —— 下面重做（re/im 分开）
                        : PackReal(t, A_src);
  // ⚠ 复数 A 需要 re/im 两个源 —— 上面占位不对；重新生成：
  std::vector<float> A_re, A_im;
  MvsData A_cplx, x_d, y0_d;
  std::vector<double> x_r, y0_r;
  if (TypeIsCplx(t)) {
    A_re.resize((size_t)lda * n);
    A_im.resize((size_t)lda * n);
    for (size_t q = 0; q < A_re.size(); ++q) {
      A_re[q] = GenF32((uint32_t)(q * 2654435761u + seed));
      A_im[q] = GenF32((uint32_t)(q * 69069u + seed + 3u));
    }
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        const bool used = (uplo == 0) ? (i >= j) : (i <= j);
        if (!used) {
          A_re[(size_t)i + (size_t)j * lda] = NanF();
          A_im[(size_t)i + (size_t)j * lda] = NanF();
        }
      }
    A_cplx = PackCplx(t, A_re, A_im);
    x_d = PackCplx(t, x_src, std::vector<float>(n, 0.0f));  // 占位 —— 重做
    // x/y0 复数：re = x_src, im = 另一源。
    std::vector<float> x_im(n), y0_im(n);
    for (int q = 0; q < n; ++q) {
      x_im[q] = GenF32((uint32_t)(q * 1103515245u + seed + 11u));
      y0_im[q] = GenF32((uint32_t)(q * 1013904223u + seed + 13u));
    }
    x_d = PackCplx(t, x_src, x_im);
    y0_d = PackCplx(t, y0_src, y0_im);
  } else {
    x_d = PackReal(t, x_src);
    y0_d = PackReal(t, y0_src);
    x_r = x_d.dec_r;
    y0_r = y0_d.dec_r;
  }
  // 参考。
  const double rtol = TypeRtol(t);
  std::vector<double> ref_r;
  std::vector<std::complex<double>> ref_c;
  if (TypeIsCplx(t)) {
    std::vector<std::complex<double>> alpha_c, beta_c;
    alpha_c = {std::complex<double>(GenF32((uint32_t)(seed * 1103515245u + 12345u)),
                                    GenF32((uint32_t)(seed * 69069u + 54321u)))};
    beta_c = {std::complex<double>(GenF32((uint32_t)(seed * 22695477u + 1u)),
                                    GenF32((uint32_t)(seed * 12345u + 6789u)))};
    ref_c = RefSymvCplx(n, A_cplx.dec_c, lda, uplo, x_d.dec_c, alpha_c[0], y0_d.dec_c, beta_c[0]);
  } else {
    const double alpha = GenF32((uint32_t)(seed * 1103515245u + 12345u));
    const double beta = GenF32((uint32_t)(seed * 69069u + 54321u));
    ref_r = RefSymvReal(n, A.dec_r, lda, uplo, x_r, alpha, y0_r, beta);
  }
  // 设备缓冲（产物 / 官方独立 y）。
  const std::vector<char>& A_bytes = TypeIsCplx(t) ? A_cplx.bytes : A.bytes;
  DevBuf ab, xb, ypb, yob;
  if (!ab.Put(A_bytes.data(), A_bytes.size()) || !xb.Put(x_d.bytes.data(), x_d.bytes.size()) ||
      !ypb.Put(y0_d.bytes.data(), y0_d.bytes.size()) ||
      !yob.Put(y0_d.bytes.data(), y0_d.bytes.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 设备缓冲建败\n", tag, TypeName(t));
    return 0;
  }
  // alpha/beta 主机缓冲（按类型）。
  std::vector<char> alpha_b, beta_b;
  if (TypeIsCplx(t)) {
    if (t == kCT) {
      cuComplex a = CF(GenF32((uint32_t)(seed * 1103515245u + 12345u)),
                       GenF32((uint32_t)(seed * 69069u + 54321u)));
      cuComplex b = CF(GenF32((uint32_t)(seed * 22695477u + 1u)),
                       GenF32((uint32_t)(seed * 12345u + 6789u)));
      alpha_b = PackVec(std::vector<cuComplex>{a});
      beta_b = PackVec(std::vector<cuComplex>{b});
    } else {
      cuDoubleComplex a = CZ(GenF32((uint32_t)(seed * 1103515245u + 12345u)),
                             GenF32((uint32_t)(seed * 69069u + 54321u)));
      cuDoubleComplex b = CZ(GenF32((uint32_t)(seed * 22695477u + 1u)),
                             GenF32((uint32_t)(seed * 12345u + 6789u)));
      alpha_b = PackVec(std::vector<cuDoubleComplex>{a});
      beta_b = PackVec(std::vector<cuDoubleComplex>{b});
    }
  } else {
    if (t == kST) {
      float a = GenF32((uint32_t)(seed * 1103515245u + 12345u));
      float b = GenF32((uint32_t)(seed * 69069u + 54321u));
      alpha_b = PackVec(std::vector<float>{a});
      beta_b = PackVec(std::vector<float>{b});
    } else {
      double a = GenF32((uint32_t)(seed * 1103515245u + 12345u));
      double b = GenF32((uint32_t)(seed * 69069u + 54321u));
      alpha_b = PackVec(std::vector<double>{a});
      beta_b = PackVec(std::vector<double>{b});
    }
  }
  const std::string sname = use64 ? std::string("cublas") + TypeName(t) + "symv_v2_64"
                                  : std::string("cublas") + TypeName(t) + "symv_v2";
  void* prod_fn = ProdSym(sname.c_str());
  void* off_fn = OffSym(sname.c_str());
  if (prod_fn == nullptr || off_fn == nullptr) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 符号缺失 prod=%p off=%p\n", tag, TypeName(t), prod_fn, off_fn);
    return 0;
  }
  auto do_call = [&](void* fn, void* ybuf) -> cublasStatus_t {
    return CallSymv(t, fn, h, uplo, n, alpha_b.data(), DPc(ab.ptr), lda, DPc(xb.ptr), 1,
                    beta_b.data(), ybuf, 1, use64);
  };
  const int es = TypeElemSize(t);
  const cublasStatus_t rc_p = do_call(prod_fn, DPw(ypb.ptr));
  SyncDefault();
  std::vector<char> yback((size_t)n * es, 0);
  if (!ypb.Get(yback.data(), yback.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 产物读回失败\n", tag, TypeName(t));
    return 1;
  }
  const cublasStatus_t rc_o = do_call(off_fn, DPw(yob.ptr));
  SyncDefault();
  std::vector<char> yback_o((size_t)n * es, 0);
  if (!yob.Get(yback_o.data(), yback_o.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 官方读回失败\n", tag, TypeName(t));
    return 1;
  }
  // 比较。
  if (TypeIsCplx(t)) {
    std::vector<std::complex<double>> got_p, got_o;
    DecodeYCplx(t, yback, n, &got_p);
    DecodeYCplx(t, yback_o, n, &got_o);
    const double e_ref = RelErrCplx(got_p, ref_c);
    const double e_off = RelErrCplx(got_p, got_o);
    if (rc_p != CUBLAS_STATUS_SUCCESS || !(e_ref <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s vs ref] rc=%d e=%.3e rtol=%.0e\n", tag, TypeName(t),
                   (int)rc_p, e_ref, rtol);
    }
    if (rc_o != CUBLAS_STATUS_SUCCESS || !(e_off <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s vs off] rc_o=%d e=%.3e\n", tag, TypeName(t), (int)rc_o,
                   e_off);
    }
  } else {
    std::vector<double> got_p, got_o;
    DecodeYReal(t, yback, n, &got_p);
    DecodeYReal(t, yback_o, n, &got_o);
    const double e_ref = RelErrReal(got_p, ref_r);
    const double e_off = RelErrReal(got_p, got_o);
    if (rc_p != CUBLAS_STATUS_SUCCESS || !(e_ref <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s vs ref] rc=%d e=%.3e rtol=%.0e\n", tag, TypeName(t),
                   (int)rc_p, e_ref, rtol);
    }
    if (rc_o != CUBLAS_STATUS_SUCCESS || !(e_off <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s vs off] rc_o=%d e=%.3e\n", tag, TypeName(t), (int)rc_o,
                   e_off);
    }
  }
  // 跨运行逐位自洽（重传 y0 → 再调产物 → SmEqual）。
  ypb.Upload(y0_d.bytes.data(), y0_d.bytes.size());
  do_call(prod_fn, DPw(ypb.ptr));
  SyncDefault();
  std::vector<char> yback2((size_t)n * es, 0);
  ypb.Get(yback2.data(), yback2.size());
  if (TypeIsCplx(t)) {
    std::vector<std::complex<double>> g1, g2;
    DecodeYCplx(t, yback, n, &g1);
    DecodeYCplx(t, yback2, n, &g2);
    for (size_t i = 0; i < g1.size(); ++i)
      if (!SmEqualCplx(g1[i], g2[i])) {
        ++*failures;
        std::fprintf(stderr, "    [%s %s] 自洽失败 y[%zu]\n", tag, TypeName(t), i);
        break;
      }
  } else {
    std::vector<double> g1, g2;
    DecodeYReal(t, yback, n, &g1);
    DecodeYReal(t, yback2, n, &g2);
    for (size_t i = 0; i < g1.size(); ++i)
      if (!SmEqualReal(g1[i], g2[i])) {
        ++*failures;
        std::fprintf(stderr, "    [%s %s] 自洽失败 y[%zu]\n", tag, TypeName(t), i);
        break;
      }
  }
  return 2;
}

// ── trmv 数值 runner（in-place 固有：x 既读既写；返回产物调用次数 = 2）───────────
int RunTrmvCase(cublasHandle_t h, MvsType t, int uplo, int trans, int diag, int n, int lda,
                uint64_t seed, bool use64, int* failures) {
  const char* tag = use64 ? "trmv64" : "trmv";
  // A：三角内可辨识值；三角外 NaN 毒化；diag=UNIT 时对角也毒化（不读判据）。
  std::vector<float> A_re, A_im;
  std::vector<float> x_src(n);
  for (int q = 0; q < n; ++q) x_src[q] = GenF32((uint32_t)(q * 40503u + seed + 7u));
  const size_t an = (size_t)lda * n;
  MvsData A_d, x_d;
  std::vector<double> A_dec_r;
  std::vector<std::complex<double>> A_dec_c, x_dec_c;
  if (TypeIsCplx(t)) {
    A_re.resize(an);
    A_im.resize(an);
    for (size_t q = 0; q < an; ++q) {
      A_re[q] = GenF32((uint32_t)(q * 2654435761u + seed));
      A_im[q] = GenF32((uint32_t)(q * 69069u + seed + 3u));
    }
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        const bool in = (uplo == 0) ? (i >= j) : (i <= j);
        if (!in || (i == j && diag == 1)) {
          A_re[(size_t)i + (size_t)j * lda] = NanF();
          A_im[(size_t)i + (size_t)j * lda] = NanF();
        }
      }
    A_d = PackCplx(t, A_re, A_im);
    std::vector<float> x_im(n);
    for (int q = 0; q < n; ++q) x_im[q] = GenF32((uint32_t)(q * 1103515245u + seed + 11u));
    x_d = PackCplx(t, x_src, x_im);
    A_dec_c = A_d.dec_c;
    x_dec_c = x_d.dec_c;
  } else {
    std::vector<float> A_src(an);
    for (size_t q = 0; q < an; ++q) A_src[q] = GenF32((uint32_t)(q * 2654435761u + seed));
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        const bool in = (uplo == 0) ? (i >= j) : (i <= j);
        if (!in || (i == j && diag == 1)) A_src[(size_t)i + (size_t)j * lda] = NanF();
      }
    A_d = PackReal(t, A_src);
    x_d = PackReal(t, x_src);
    A_dec_r = A_d.dec_r;
  }
  // 参考（解码存储值；参考只读三角内 / 非毒化对角）。
  const std::vector<double> ref_r = TypeIsCplx(t)
                                        ? std::vector<double>()
                                        : RefTrmvReal(n, A_dec_r, lda, uplo, trans, diag,
                                                      x_d.dec_r);
  std::vector<std::complex<double>> ref_c;
  if (TypeIsCplx(t)) ref_c = RefTrmvCplx(n, A_dec_c, lda, uplo, trans, diag, x_dec_c);
  // 设备缓冲（产物 / 官方独立 x —— trmv 的 x 既读既写）。
  DevBuf ab, xpb, xob;
  if (!ab.Put(A_d.bytes.data(), A_d.bytes.size()) ||
      !xpb.Put(x_d.bytes.data(), x_d.bytes.size()) ||
      !xob.Put(x_d.bytes.data(), x_d.bytes.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 设备缓冲建败\n", tag, TypeName(t));
    return 0;
  }
  const std::string sname = use64 ? std::string("cublas") + TypeName(t) + "trmv_v2_64"
                                  : std::string("cublas") + TypeName(t) + "trmv_v2";
  void* prod_fn = ProdSym(sname.c_str());
  void* off_fn = OffSym(sname.c_str());
  if (prod_fn == nullptr || off_fn == nullptr) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 符号缺失\n", tag, TypeName(t));
    return 0;
  }
  const int es = TypeElemSize(t);
  const cublasStatus_t rc_p = CallTrmv(t, prod_fn, h, uplo, trans, diag, n, DPc(ab.ptr), lda,
                                       DPw(xpb.ptr), 1, use64);
  SyncDefault();
  std::vector<char> xback((size_t)n * es, 0);
  if (!xpb.Get(xback.data(), xback.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 产物读回失败\n", tag, TypeName(t));
    return 1;
  }
  const cublasStatus_t rc_o = CallTrmv(t, off_fn, h, uplo, trans, diag, n, DPc(ab.ptr), lda,
                                       DPw(xob.ptr), 1, use64);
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
    DecodeYCplx(t, xback, n, &got_p);
    DecodeYCplx(t, xback_o, n, &got_o);
    const double e_ref = RelErrCplx(got_p, ref_c);
    const double e_off = RelErrCplx(got_p, got_o);
    if (rc_p != CUBLAS_STATUS_SUCCESS || !(e_ref <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s u%d t%d d%d vs ref] rc=%d e=%.3e\n", tag, TypeName(t), uplo,
                   trans, diag, (int)rc_p, e_ref);
    }
    if (rc_o != CUBLAS_STATUS_SUCCESS || !(e_off <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s vs off] rc_o=%d e=%.3e\n", tag, TypeName(t), (int)rc_o,
                   e_off);
    }
  } else {
    std::vector<double> got_p, got_o;
    DecodeYReal(t, xback, n, &got_p);
    DecodeYReal(t, xback_o, n, &got_o);
    const double e_ref = RelErrReal(got_p, ref_r);
    const double e_off = RelErrReal(got_p, got_o);
    if (rc_p != CUBLAS_STATUS_SUCCESS || !(e_ref <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s u%d t%d d%d vs ref] rc=%d e=%.3e\n", tag, TypeName(t), uplo,
                   trans, diag, (int)rc_p, e_ref);
    }
    if (rc_o != CUBLAS_STATUS_SUCCESS || !(e_off <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s vs off] rc_o=%d e=%.3e\n", tag, TypeName(t), (int)rc_o,
                   e_off);
    }
  }
  // 跨运行逐位自洽（重传 x0 → 再调产物 → SmEqual）。
  xpb.Upload(x_d.bytes.data(), x_d.bytes.size());
  CallTrmv(t, prod_fn, h, uplo, trans, diag, n, DPc(ab.ptr), lda, DPw(xpb.ptr), 1, use64);
  SyncDefault();
  std::vector<char> xback2((size_t)n * es, 0);
  xpb.Get(xback2.data(), xback2.size());
  if (TypeIsCplx(t)) {
    std::vector<std::complex<double>> g1, g2;
    DecodeYCplx(t, xback, n, &g1);
    DecodeYCplx(t, xback2, n, &g2);
    for (size_t i = 0; i < g1.size(); ++i)
      if (!SmEqualCplx(g1[i], g2[i])) {
        ++*failures;
        std::fprintf(stderr, "    [%s %s] 自洽失败 x[%zu]\n", tag, TypeName(t), i);
        break;
      }
  } else {
    std::vector<double> g1, g2;
    DecodeYReal(t, xback, n, &g1);
    DecodeYReal(t, xback2, n, &g2);
    for (size_t i = 0; i < g1.size(); ++i)
      if (!SmEqualReal(g1[i], g2[i])) {
        ++*failures;
        std::fprintf(stderr, "    [%s %s] 自洽失败 x[%zu]\n", tag, TypeName(t), i);
        break;
      }
  }
  return 2;
}

// ── gbmv 数值 runner（A 恒 m×n 带状；trans=T 时 x 长 m、y 长 n）──────────────────
int RunGbmvCase(cublasHandle_t h, MvsType t, int trans, int m, int n, int kl, int ku, int lda,
                uint64_t seed, bool use64, int* failures) {
  const char* tag = use64 ? "gbmv64" : "gbmv";
  const int x_len = (trans == 0) ? n : m;
  const int y_len = (trans == 0) ? m : n;
  const size_t an = (size_t)lda * n;  // A 存储 = lda × n 列（恒 m×n）
  // 源生成。
  std::vector<float> A_re(an), A_im(an), x_src(x_len), y0_src(y_len);
  for (size_t q = 0; q < an; ++q) {
    A_re[q] = GenF32((uint32_t)(q * 2654435761u + seed));
    A_im[q] = GenF32((uint32_t)(q * 69069u + seed + 3u));
  }
  for (int q = 0; q < x_len; ++q) x_src[q] = GenF32((uint32_t)(q * 40503u + seed + 7u));
  for (int q = 0; q < y_len; ++q) y0_src[q] = GenF32((uint32_t)(q * 31337u + seed + 9u));
  // 带外 NaN 毒化（不读判据）：带 = i-j ∈ [-ku, kl]（slot = ku+(i-j)+j*lda）。
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      const int d = i - j;
      if (d < -ku || d > kl) {
        A_re[(size_t)(ku + d) + (size_t)j * lda] = NanF();
        A_im[(size_t)(ku + d) + (size_t)j * lda] = NanF();
      }
    }
  MvsData A_d, x_d, y0_d;
  std::vector<double> x_r, y0_r;
  if (TypeIsCplx(t)) {
    std::vector<float> x_im(x_len), y0_im(y_len);
    for (int q = 0; q < x_len; ++q) x_im[q] = GenF32((uint32_t)(q * 1103515245u + seed + 11u));
    for (int q = 0; q < y_len; ++q) y0_im[q] = GenF32((uint32_t)(q * 1013904223u + seed + 13u));
    A_d = PackCplx(t, A_re, A_im);
    x_d = PackCplx(t, x_src, x_im);
    y0_d = PackCplx(t, y0_src, y0_im);
  } else {
    std::vector<float> A_src_f(an);
    for (size_t q = 0; q < an; ++q) A_src_f[q] = A_re[q];  // 实数只用 re 源
    A_d = PackReal(t, A_src_f);
    x_d = PackReal(t, x_src);
    y0_d = PackReal(t, y0_src);
    x_r = x_d.dec_r;
    y0_r = y0_d.dec_r;
  }
  // 参考。
  const double rtol = TypeRtol(t);
  std::vector<double> ref_r;
  std::vector<std::complex<double>> ref_c;
  if (TypeIsCplx(t)) {
    std::complex<double> alpha((double)GenF32((uint32_t)(seed * 1103515245u + 12345u)),
                               (double)GenF32((uint32_t)(seed * 69069u + 54321u)));
    std::complex<double> beta((double)GenF32((uint32_t)(seed * 22695477u + 1u)),
                              (double)GenF32((uint32_t)(seed * 12345u + 6789u)));
    ref_c = RefGbmvCplx(m, n, A_d.dec_c, lda, kl, ku, trans, x_d.dec_c, alpha, y0_d.dec_c, beta);
  } else {
    const double alpha = GenF32((uint32_t)(seed * 1103515245u + 12345u));
    const double beta = GenF32((uint32_t)(seed * 69069u + 54321u));
    ref_r = RefGbmv(m, n, A_d.dec_r, lda, kl, ku, trans, x_r, alpha, y0_r, beta);
  }
  // 设备缓冲。
  DevBuf ab, xb, ypb, yob;
  if (!ab.Put(A_d.bytes.data(), A_d.bytes.size()) ||
      !xb.Put(x_d.bytes.data(), x_d.bytes.size()) ||
      !ypb.Put(y0_d.bytes.data(), y0_d.bytes.size()) ||
      !yob.Put(y0_d.bytes.data(), y0_d.bytes.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 设备缓冲建败\n", tag, TypeName(t));
    return 0;
  }
  // alpha/beta 主机缓冲。
  std::vector<char> alpha_b, beta_b;
  if (TypeIsCplx(t)) {
    if (t == kCT) {
      alpha_b = PackVec(std::vector<cuComplex>{
          CF(GenF32((uint32_t)(seed * 1103515245u + 12345u)),
             GenF32((uint32_t)(seed * 69069u + 54321u)))});
      beta_b = PackVec(std::vector<cuComplex>{
          CF(GenF32((uint32_t)(seed * 22695477u + 1u)), GenF32((uint32_t)(seed * 12345u + 6789u)))});
    } else {
      alpha_b = PackVec(std::vector<cuDoubleComplex>{
          CZ(GenF32((uint32_t)(seed * 1103515245u + 12345u)),
             GenF32((uint32_t)(seed * 69069u + 54321u)))});
      beta_b = PackVec(std::vector<cuDoubleComplex>{
          CZ(GenF32((uint32_t)(seed * 22695477u + 1u)), GenF32((uint32_t)(seed * 12345u + 6789u)))});
    }
  } else if (t == kST) {
    alpha_b = PackVec(std::vector<float>{GenF32((uint32_t)(seed * 1103515245u + 12345u))});
    beta_b = PackVec(std::vector<float>{GenF32((uint32_t)(seed * 69069u + 54321u))});
  } else {
    alpha_b = PackVec(std::vector<double>{GenF32((uint32_t)(seed * 1103515245u + 12345u))});
    beta_b = PackVec(std::vector<double>{GenF32((uint32_t)(seed * 69069u + 54321u))});
  }
  const std::string sname = use64 ? std::string("cublas") + TypeName(t) + "gbmv_v2_64"
                                  : std::string("cublas") + TypeName(t) + "gbmv_v2";
  void* prod_fn = ProdSym(sname.c_str());
  void* off_fn = OffSym(sname.c_str());
  if (prod_fn == nullptr || off_fn == nullptr) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 符号缺失\n", tag, TypeName(t));
    return 0;
  }
  const int es = TypeElemSize(t);
  auto do_call = [&](void* fn, void* ybuf) -> cublasStatus_t {
    return CallGbmv(t, fn, h, trans, m, n, kl, ku, alpha_b.data(), DPc(ab.ptr), lda, DPc(xb.ptr),
                    1, beta_b.data(), ybuf, 1, use64);
  };
  const cublasStatus_t rc_p = do_call(prod_fn, DPw(ypb.ptr));
  SyncDefault();
  std::vector<char> yback((size_t)y_len * es, 0);
  if (!ypb.Get(yback.data(), yback.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 产物读回失败\n", tag, TypeName(t));
    return 1;
  }
  const cublasStatus_t rc_o = do_call(off_fn, DPw(yob.ptr));
  SyncDefault();
  std::vector<char> yback_o((size_t)y_len * es, 0);
  if (!yob.Get(yback_o.data(), yback_o.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 官方读回失败\n", tag, TypeName(t));
    return 1;
  }
  if (TypeIsCplx(t)) {
    std::vector<std::complex<double>> got_p, got_o;
    DecodeYCplx(t, yback, y_len, &got_p);
    DecodeYCplx(t, yback_o, y_len, &got_o);
    const double e_ref = RelErrCplx(got_p, ref_c);
    const double e_off = RelErrCplx(got_p, got_o);
    if (rc_p != CUBLAS_STATUS_SUCCESS || !(e_ref <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s t%d vs ref] rc=%d e=%.3e rtol=%.0e\n", tag, TypeName(t),
                   trans, (int)rc_p, e_ref, rtol);
    }
    if (rc_o != CUBLAS_STATUS_SUCCESS || !(e_off <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s vs off] rc_o=%d e=%.3e\n", tag, TypeName(t), (int)rc_o,
                   e_off);
    }
  } else {
    std::vector<double> got_p, got_o;
    DecodeYReal(t, yback, y_len, &got_p);
    DecodeYReal(t, yback_o, y_len, &got_o);
    const double e_ref = RelErrReal(got_p, ref_r);
    const double e_off = RelErrReal(got_p, got_o);
    if (rc_p != CUBLAS_STATUS_SUCCESS || !(e_ref <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s t%d vs ref] rc=%d e=%.3e rtol=%.0e\n", tag, TypeName(t),
                   trans, (int)rc_p, e_ref, rtol);
    }
    if (rc_o != CUBLAS_STATUS_SUCCESS || !(e_off <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s vs off] rc_o=%d e=%.3e\n", tag, TypeName(t), (int)rc_o,
                   e_off);
    }
  }
  // 跨运行逐位自洽。
  ypb.Upload(y0_d.bytes.data(), y0_d.bytes.size());
  do_call(prod_fn, DPw(ypb.ptr));
  SyncDefault();
  std::vector<char> yback2((size_t)y_len * es, 0);
  ypb.Get(yback2.data(), yback2.size());
  if (TypeIsCplx(t)) {
    std::vector<std::complex<double>> g1, g2;
    DecodeYCplx(t, yback, y_len, &g1);
    DecodeYCplx(t, yback2, y_len, &g2);
    for (size_t i = 0; i < g1.size(); ++i)
      if (!SmEqualCplx(g1[i], g2[i])) {
        ++*failures;
        std::fprintf(stderr, "    [%s %s] 自洽失败 y[%zu]\n", tag, TypeName(t), i);
        break;
      }
  } else {
    std::vector<double> g1, g2;
    DecodeYReal(t, yback, y_len, &g1);
    DecodeYReal(t, yback2, y_len, &g2);
    for (size_t i = 0; i < g1.size(); ++i)
      if (!SmEqualReal(g1[i], g2[i])) {
        ++*failures;
        std::fprintf(stderr, "    [%s %s] 自洽失败 y[%zu]\n", tag, TypeName(t), i);
        break;
      }
  }
  return 2;
}

// ── 状态机 runner（产物 observable == 官方 observable；clean 逐位 / NaN 两侧一致）──
// family：0 = symv（n=2 uplo=L lda=2：A=[1,2,·,3]）；1 = gbmv（m=n=2 kl=ku=1
// lda=4：A[1]=1, A[2]=2, A[4]=4, A[5]=3）。type：仅 S/C（复数状态机关键格）。
void RunSmCase(int family, MvsType t, cublasHandle_t h, int ai, int bi, const char* poison,
               int* failures) {
  const bool cplx = TypeIsCplx(t);
  const int es = TypeElemSize(t);
  // A 存储（storage 类型）。
  std::vector<float> A_vals;   // 实部源（实数族 = 值；复数族 = re）
  std::vector<float> A_imv;    // 复数虚部源
  std::vector<float> x_vals = {1.0f, 1.0f};
  std::vector<float> x_imv = {0.0f, 0.0f};
  std::vector<float> y_vals = {7.0f, 7.0f};
  std::vector<float> y_imv = {0.0f, 0.0f};
  const bool a_nan = std::strcmp(poison, "anan") == 0;
  const bool x_nan = std::strcmp(poison, "xnan") == 0;
  const bool y_nan = std::strcmp(poison, "ynan") == 0;
  int lda;
  if (family == 0) {
    lda = 2;
    A_vals = {1.0f, 2.0f, 0.0f, 3.0f};  // col0: A(0,0)=1, A(1,0)=2；col1: A(0,1)=·, A(1,1)=3
    A_imv = {0.0f, 0.0f, 0.0f, 0.0f};
    if (a_nan) A_vals[1] = NanF();
  } else {
    lda = 4;
    A_vals.assign(lda * 2, 0.0f);
    A_imv.assign(lda * 2, 0.0f);
    A_vals[1] = 1.0f;  // A(0,0) slot ku+0=1
    A_vals[2] = 2.0f;  // A(1,0) slot ku+1=2
    A_vals[4] = 4.0f;  // A(0,1) slot ku-1+4=4
    A_vals[5] = 3.0f;  // A(1,1) slot ku+0+4=5
    if (a_nan) A_vals[2] = NanF();
  }
  if (x_nan) x_vals[0] = NanF();
  if (y_nan) { y_vals[0] = NanF(); y_vals[1] = NanF(); }
  if (cplx) {
    for (auto& v : A_imv) v = 0.0f;
    if (a_nan) A_imv[family == 0 ? 1 : 2] = NanF();
    if (x_nan) x_imv[0] = NanF();
    if (y_nan) { y_imv[0] = NanF(); y_imv[1] = NanF(); }
  }
  const float alpha_r = ai ? 1.0f : 0.0f;
  const float beta_r = bi ? 1.0f : 0.0f;
  // 打包。
  MvsData A_d, x_d, y_d;
  if (cplx) {
    A_d = PackCplx(t, A_vals, A_imv);
    x_d = PackCplx(t, x_vals, x_imv);
    y_d = PackCplx(t, y_vals, y_imv);
  } else {
    A_d = PackReal(t, A_vals);
    x_d = PackReal(t, x_vals);
    y_d = PackReal(t, y_vals);
  }
  std::vector<char> alpha_b, beta_b;
  if (cplx) {
    if (t == kCT) {
      alpha_b = PackVec(std::vector<cuComplex>{CF(alpha_r, 0.0f)});
      beta_b = PackVec(std::vector<cuComplex>{CF(beta_r, 0.0f)});
    } else {
      alpha_b = PackVec(std::vector<cuDoubleComplex>{CZ(alpha_r, 0.0)});
      beta_b = PackVec(std::vector<cuDoubleComplex>{CZ(beta_r, 0.0)});
    }
  } else if (t == kST) {
    alpha_b = PackVec(std::vector<float>{alpha_r});
    beta_b = PackVec(std::vector<float>{beta_r});
  } else {
    alpha_b = PackVec(std::vector<double>{(double)alpha_r});
    beta_b = PackVec(std::vector<double>{(double)beta_r});
  }
  DevBuf ab, xb, ypb, yob;
  const bool ok = ab.Put(A_d.bytes.data(), A_d.bytes.size()) &&
                  xb.Put(x_d.bytes.data(), x_d.bytes.size()) &&
                  ypb.Put(y_d.bytes.data(), y_d.bytes.size()) &&
                  yob.Put(y_d.bytes.data(), y_d.bytes.size());
  if (!ok) {
    ++*failures;
    std::fprintf(stderr, "    [sm fam%d %s] 设备缓冲建败\n", family, TypeName(t));
    return;
  }
  const int m = 2, n = 2;
  cublasStatus_t rc_p, rc_o;
  if (family == 0) {
    const std::string nm = "cublas" + std::string(TypeName(t)) + "symv_v2";
    void* p = ProdSym(nm.c_str());
    void* o = OffSym(nm.c_str());
    if (p == nullptr || o == nullptr) { ++*failures; return; }
    rc_p = CallSymv(t, p, h, 0, n, alpha_b.data(), DPc(ab.ptr), lda, DPc(xb.ptr), 1,
                    beta_b.data(), DPw(ypb.ptr), 1, false);
    rc_o = CallSymv(t, o, h, 0, n, alpha_b.data(), DPc(ab.ptr), lda, DPc(xb.ptr), 1,
                    beta_b.data(), DPw(yob.ptr), 1, false);
  } else {
    const std::string nm = "cublas" + std::string(TypeName(t)) + "gbmv_v2";
    void* p = ProdSym(nm.c_str());
    void* o = OffSym(nm.c_str());
    if (p == nullptr || o == nullptr) { ++*failures; return; }
    rc_p = CallGbmv(t, p, h, 0, m, n, 1, 1, alpha_b.data(), DPc(ab.ptr), lda, DPc(xb.ptr), 1,
                    beta_b.data(), DPw(ypb.ptr), 1, false);
    rc_o = CallGbmv(t, o, h, 0, m, n, 1, 1, alpha_b.data(), DPc(ab.ptr), lda, DPc(xb.ptr), 1,
                    beta_b.data(), DPw(yob.ptr), 1, false);
  }
  SyncDefault();
  (void)rc_p;
  (void)rc_o;
  // 读回（宽度 = 分配宽度 —— 坑#3）+ observable 对照。
  std::vector<char> ybp((size_t)2 * es, 0), ybo((size_t)2 * es, 0);
  const bool ok_p = ypb.Get(ybp.data(), ybp.size());
  const bool ok_o = yob.Get(ybo.data(), ybo.size());
  if (!ok_p || !ok_o) {
    ++*failures;
    std::fprintf(stderr, "    [sm fam%d %s] 读回失败\n", family, TypeName(t));
    return;
  }
  for (int i = 0; i < 2; ++i) {
    bool eq;
    if (cplx) {
      std::vector<std::complex<double>> g1, g2;
      DecodeYCplx(t, ybp, 2, &g1);
      DecodeYCplx(t, ybo, 2, &g2);
      eq = SmEqualCplx(g1[i], g2[i]);
    } else {
      std::vector<double> g1, g2;
      DecodeYReal(t, ybp, 2, &g1);
      DecodeYReal(t, ybo, 2, &g2);
      eq = SmEqualReal(g1[i], g2[i]);
    }
    if (!eq) {
      ++*failures;
      std::fprintf(stderr, "    [sm fam%d %s a%db%d_%s] observable 不一致 y[%d]\n", family,
                   TypeName(t), ai, bi, poison, i);
    }
  }
}

}  // namespace

// ── 退化路由小工具：产物/官方同输入 → rc 一致 + 指定原因计数 +1 + local 不动 ────
void RunRouteMvs(const MvsHooks& hooks, const char* name, int reason,
                 const std::function<cublasStatus_t()>& prod_call,
                 const std::function<cublasStatus_t()>& off_call, int* failures) {
  const MvsSnapshot before = SnapshotHooks(hooks);
  const cublasStatus_t rc_p = prod_call();
  const cublasStatus_t rc_o = off_call();
  const MvsSnapshot after = SnapshotHooks(hooks);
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

// ════════════════════════════════════════════════════════════════════════════
// 用例 1：symv 容差（4 类型 × uplo L/U × _v2 + 4 类型 × _v2_64）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecStdFamily, SymvTolerance) {
  MvsHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 6, lda = 7;
  uint64_t seed = 100;
  for (int t = 0; t < 4; ++t) {
    RunSymvCase(h, (MvsType)t, 0, n, lda, seed++, false, &failures);
    RunSymvCase(h, (MvsType)t, 1, n, lda, seed++, false, &failures);
  }
  for (int t = 0; t < 4; ++t) {
    RunSymvCase(h, (MvsType)t, 0, n, lda, seed++, true, &failures);
  }

  // 钩子 Δ：12 case × 2 产物调用（数值 + 自洽）= 24 local；symv=24；每类型
  // 3 case × 2 = 6（s/d/c/z 各 6）。
  const MvsSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 24 || snap.symv != 24 || snap.s != 6 || snap.d != 6 || snap.c != 6 ||
      snap.z != 6) {
    ++failures;
    std::fprintf(stderr,
                 "    [hooks] local=%llu symv=%llu s=%llu d=%llu c=%llu z=%llu（期望 24/24/6/6/6/6）\n",
                 snap.local, snap.symv, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 2：trmv 容差（uplo×trans×diag 代表组合；in-place 固有；含 _v2_64）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecStdFamily, TrmvTolerance) {
  MvsHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 6, lda = 7;
  uint64_t seed = 200;
  RunTrmvCase(h, kST, 0, 0, 0, n, lda, seed++, false, &failures);  // S L/N/NON_UNIT
  RunTrmvCase(h, kST, 1, 1, 1, n, lda, seed++, false, &failures);  // S U/T/UNIT
  RunTrmvCase(h, kDT, 0, 1, 0, n, lda, seed++, false, &failures);  // D L/T/NON_UNIT
  RunTrmvCase(h, kCT, 1, 0, 1, n, lda, seed++, false, &failures);  // C U/N/UNIT
  RunTrmvCase(h, kZT, 0, 1, 0, n, lda, seed++, false, &failures);  // Z L/T/NON_UNIT
  RunTrmvCase(h, kST, 0, 0, 0, n, lda, seed++, true, &failures);   // S _v2_64 L/N/NON_UNIT

  // 钩子 Δ：6 case × 2 = 12 local；trmv=12；s=6（S 3 case）、d=2、c=2、z=2。
  const MvsSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 12 || snap.trmv != 12 || snap.s != 6 || snap.d != 2 || snap.c != 2 ||
      snap.z != 2) {
    ++failures;
    std::fprintf(stderr,
                 "    [hooks] local=%llu trmv=%llu s=%llu d=%llu c=%llu z=%llu（期望 12/12/6/2/2/2）\n",
                 snap.local, snap.trmv, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 3：gbmv 容差（4 类型 × trans N + S/C × trans T + S _v2_64）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecStdFamily, GbmvTolerance) {
  MvsHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int m = 5, n = 4, kl = 1, ku = 2, lda = 6;
  uint64_t seed = 300;
  RunGbmvCase(h, kST, 0, m, n, kl, ku, lda, seed++, false, &failures);  // S N
  RunGbmvCase(h, kDT, 0, m, n, kl, ku, lda, seed++, false, &failures);  // D N
  RunGbmvCase(h, kCT, 0, m, n, kl, ku, lda, seed++, false, &failures);  // C N
  RunGbmvCase(h, kZT, 0, m, n, kl, ku, lda, seed++, false, &failures);  // Z N
  RunGbmvCase(h, kST, 1, m, n, kl, ku, lda, seed++, false, &failures);  // S T（x 长 m、y 长 n）
  RunGbmvCase(h, kCT, 1, m, n, kl, ku, lda, seed++, false, &failures);  // C T
  RunGbmvCase(h, kST, 0, m, n, kl, ku, lda, seed++, true, &failures);   // S _v2_64 N

  // 钩子 Δ：7 case × 2 = 14 local；gbmv=14；s=6（S 3 case）、d=2、c=4（C 2 case）、
  // z=2。
  const MvsSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 14 || snap.gbmv != 14 || snap.s != 6 || snap.d != 2 || snap.c != 4 ||
      snap.z != 2) {
    ++failures;
    std::fprintf(stderr,
                 "    [hooks] local=%llu gbmv=%llu s=%llu d=%llu c=%llu z=%llu（期望 14/14/6/2/4/2）\n",
                 snap.local, snap.gbmv, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 4：v1 legacy vs CPU 参考（不调官方 v1 —— 毒化纪律；10 符号）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecStdFamily, V1CpuRef) {
  MvsHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  int failures = 0;

  const int n = 4, lda = 5;
  // ── Ssymv('l')（含自洽 ×2）──
  {
    std::vector<float> A_src((size_t)lda * n, NanF());
    std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f}, y0 = {5.0f, 6.0f, 7.0f, 8.0f};
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        if (i >= j) A_src[(size_t)i + (size_t)j * lda] = (float)(100 * (j + 1) + i + 1);
    const std::vector<double> x_d(x.begin(), x.end());
    const std::vector<double> ref = RefSymvReal(n, PackReal(kST, A_src).dec_r, lda, 0, x_d, 2.0,
                                                std::vector<double>(y0.begin(), y0.end()), 3.0);
    DevBuf ab, xb, yb;
    ASSERT_TRUE(ab.Put(A_src.data(), A_src.size() * 4));
    ASSERT_TRUE(xb.Put(x.data(), n * 4));
    ASSERT_TRUE(yb.Put(y0.data(), n * 4));
    void* fn = ProdSym("cublasSsymv");
    ASSERT_TRUE(fn != nullptr);
    ((SsymvV1Fn)fn)('l', n, 2.0f, (const float*)DPc(ab.ptr), lda, (const float*)DPc(xb.ptr), 1,
                    3.0f, (float*)DPw(yb.ptr), 1);
    SyncDefault();
    std::vector<char> yback(n * 4, 0);
    ASSERT_TRUE(yb.Get(yback.data(), yback.size()));
    std::vector<double> got(n);
    DecodeYReal(kST, yback, n, &got);
    const double e = RelErrReal(got, ref);
    if (!(e <= 1e-5)) { ++failures; std::fprintf(stderr, "    [v1 Ssymv l] e=%.3e\n", e); }
    // 自洽（重传 y0 → 再调 → 逐位）。
    ASSERT_TRUE(yb.Upload(y0.data(), n * 4));
    ((SsymvV1Fn)fn)('l', n, 2.0f, (const float*)DPc(ab.ptr), lda, (const float*)DPc(xb.ptr), 1,
                    3.0f, (float*)DPw(yb.ptr), 1);
    SyncDefault();
    std::vector<char> yback2(n * 4, 0);
    yb.Get(yback2.data(), yback2.size());
    std::vector<double> got2(n);
    DecodeYReal(kST, yback2, n, &got2);
    for (int i = 0; i < n; ++i)
      if (!SmEqualReal(got[i], got2[i])) { ++failures; std::fprintf(stderr, "    [v1 Ssymv 自洽]\n"); break; }
  }
  // ── Dsymv('u') ──
  {
    std::vector<double> A_src((size_t)lda * n, 0.0);
    std::vector<double> x = {1.0, 2.0, 3.0, 4.0}, y0 = {5.0, 6.0, 7.0, 8.0};
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        if (i <= j) A_src[(size_t)i + (size_t)j * lda] = 100.0 * (j + 1) + i + 1;
    const std::vector<double> ref = RefSymvReal(n, A_src, lda, 1, x, 2.0, y0, 3.0);
    DevBuf ab, xb, yb;
    ASSERT_TRUE(ab.Put(A_src.data(), A_src.size() * 8));
    ASSERT_TRUE(xb.Put(x.data(), n * 8));
    ASSERT_TRUE(yb.Put(y0.data(), n * 8));
    void* fn = ProdSym("cublasDsymv");
    ASSERT_TRUE(fn != nullptr);
    ((DsymvV1Fn)fn)('u', n, 2.0, (const double*)DPc(ab.ptr), lda, (const double*)DPc(xb.ptr), 1,
                    3.0, (double*)DPw(yb.ptr), 1);
    SyncDefault();
    std::vector<char> yback(n * 8, 0);
    ASSERT_TRUE(yb.Get(yback.data(), yback.size()));
    std::vector<double> got(n);
    DecodeYReal(kDT, yback, n, &got);
    const double e = RelErrReal(got, ref);
    if (!(e <= 1e-10)) { ++failures; std::fprintf(stderr, "    [v1 Dsymv u] e=%.3e\n", e); }
  }
  // ── Strmv('l','n','n') ──
  {
    std::vector<float> A_src((size_t)lda * n, NanF());
    std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        if (i >= j) A_src[(size_t)i + (size_t)j * lda] = (float)(100 * (j + 1) + i + 1);
    const std::vector<double> x_d(x.begin(), x.end());
    const std::vector<double> ref = RefTrmvReal(n, PackReal(kST, A_src).dec_r, lda, 0, 0, 0, x_d);
    DevBuf ab, xb;
    ASSERT_TRUE(ab.Put(A_src.data(), A_src.size() * 4));
    ASSERT_TRUE(xb.Put(x.data(), n * 4));
    void* fn = ProdSym("cublasStrmv");
    ASSERT_TRUE(fn != nullptr);
    ((StrmvV1Fn)fn)('l', 'n', 'n', n, (const float*)DPc(ab.ptr), lda, (float*)DPw(xb.ptr), 1);
    SyncDefault();
    std::vector<char> xback(n * 4, 0);
    ASSERT_TRUE(xb.Get(xback.data(), xback.size()));
    std::vector<double> got(n);
    DecodeYReal(kST, xback, n, &got);
    const double e = RelErrReal(got, ref);
    if (!(e <= 1e-5)) { ++failures; std::fprintf(stderr, "    [v1 Strmv lnn] e=%.3e\n", e); }
  }
  // ── Dtrmv('u','t','u') ──
  {
    std::vector<double> A_src((size_t)lda * n, 0.0);
    std::vector<double> x = {1.0, 2.0, 3.0, 4.0};
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        if (i <= j) A_src[(size_t)i + (size_t)j * lda] = 100.0 * (j + 1) + i + 1;
    const std::vector<double> ref = RefTrmvReal(n, A_src, lda, 1, 1, 1, x);
    DevBuf ab, xb;
    ASSERT_TRUE(ab.Put(A_src.data(), A_src.size() * 8));
    ASSERT_TRUE(xb.Put(x.data(), n * 8));
    void* fn = ProdSym("cublasDtrmv");
    ASSERT_TRUE(fn != nullptr);
    ((DtrmvV1Fn)fn)('u', 't', 'u', n, (const double*)DPc(ab.ptr), lda, (double*)DPw(xb.ptr), 1);
    SyncDefault();
    std::vector<char> xback(n * 8, 0);
    ASSERT_TRUE(xb.Get(xback.data(), xback.size()));
    std::vector<double> got(n);
    DecodeYReal(kDT, xback, n, &got);
    const double e = RelErrReal(got, ref);
    if (!(e <= 1e-10)) { ++failures; std::fprintf(stderr, "    [v1 Dtrmv utu] e=%.3e\n", e); }
  }
  // ── Ctrmv('l','t','n') ──
  {
    std::vector<cuComplex> A_src((size_t)lda * n, CF(NanF(), NanF()));
    std::vector<std::complex<double>> Ad(lda * n);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        if (i >= j) {
          Ad[(size_t)i + (size_t)j * lda] =
              std::complex<double>(100.0 * (j + 1) + i + 1, 10.0 * (j + 1) - i);
          A_src[(size_t)i + (size_t)j * lda] =
              CF((float)(100.0 * (j + 1) + i + 1), (float)(10.0 * (j + 1) - i));
        }
    std::vector<cuComplex> x = {CF(1, 2), CF(-1, 0.5f), CF(3, 4), CF(5, -6)};
    std::vector<std::complex<double>> xd(n);
    for (int i = 0; i < n; ++i) xd[i] = std::complex<double>(x[i].x, x[i].y);
    const auto ref = RefTrmvCplx(n, Ad, lda, 0, 1, 0, xd);
    DevBuf ab, xb;
    ASSERT_TRUE(ab.Put(A_src.data(), A_src.size() * 8));
    ASSERT_TRUE(xb.Put(x.data(), n * 8));
    void* fn = ProdSym("cublasCtrmv");
    ASSERT_TRUE(fn != nullptr);
    ((CtrmvV1Fn)fn)('l', 't', 'n', n, (const cuComplex*)DPc(ab.ptr), lda, (cuComplex*)DPw(xb.ptr), 1);
    SyncDefault();
    std::vector<char> xback(n * 8, 0);
    ASSERT_TRUE(xb.Get(xback.data(), xback.size()));
    std::vector<std::complex<double>> gotd(n);
    DecodeYCplx(kCT, xback, n, &gotd);
    const double e = RelErrCplx(gotd, ref);
    if (!(e <= 1e-5)) { ++failures; std::fprintf(stderr, "    [v1 Ctrmv ltn] e=%.3e\n", e); }
  }
  // ── Ztrmv('u','n','u') ──
  {
    std::vector<cuDoubleComplex> A_src((size_t)lda * n, CZ(std::nan(""), std::nan("")));
    std::vector<std::complex<double>> Ad(lda * n);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        if (i <= j) {
          Ad[(size_t)i + (size_t)j * lda] =
              std::complex<double>(50.0 * (j + 1) + i, -7.0 * j + i);
          A_src[(size_t)i + (size_t)j * lda] = CZ(50.0 * (j + 1) + i, -7.0 * j + i);
        }
    std::vector<cuDoubleComplex> x = {CZ(1, -2), CZ(0.5, 0), CZ(-1, 1), CZ(2, 2)};
    std::vector<std::complex<double>> xd(n);
    for (int i = 0; i < n; ++i) xd[i] = std::complex<double>(x[i].x, x[i].y);
    const auto ref = RefTrmvCplx(n, Ad, lda, 1, 0, 1, xd);
    DevBuf ab, xb;
    ASSERT_TRUE(ab.Put(A_src.data(), A_src.size() * 16));
    ASSERT_TRUE(xb.Put(x.data(), n * 16));
    void* fn = ProdSym("cublasZtrmv");
    ASSERT_TRUE(fn != nullptr);
    ((ZtrmvV1Fn)fn)('u', 'n', 'u', n, (const cuDoubleComplex*)DPc(ab.ptr), lda,
                    (cuDoubleComplex*)DPw(xb.ptr), 1);
    SyncDefault();
    std::vector<char> xback(n * 16, 0);
    ASSERT_TRUE(xb.Get(xback.data(), xback.size()));
    std::vector<std::complex<double>> gotd(n);
    DecodeYCplx(kZT, xback, n, &gotd);
    const double e = RelErrCplx(gotd, ref);
    if (!(e <= 1e-10)) { ++failures; std::fprintf(stderr, "    [v1 Ztrmv unu] e=%.3e\n", e); }
  }
  // ── Sgbmv('n') ──
  {
    const int m = 4, n2 = 4, kl = 1, ku = 1, lda_g = 6;
    std::vector<float> A_src((size_t)lda_g * n2, NanF());
    for (int j = 0; j < n2; ++j)
      for (int i = std::max(0, j - ku); i < std::min(m, j + kl + 1); ++i) {
        const int d = i - j;
        A_src[(size_t)(ku + d) + (size_t)j * lda_g] = (float)(10 * (j + 1) + i + 1);
      }
    std::vector<float> x(n2, 1.0f), y0(n2, 0.0f);
    const std::vector<double> x_d(x.begin(), x.end());
    const std::vector<double> ref =
        RefGbmv(m, n2, PackReal(kST, A_src).dec_r, lda_g, kl, ku, 0, x_d, 2.0,
                std::vector<double>(n2, 0.0), 0.0);
    DevBuf ab, xb, yb;
    ASSERT_TRUE(ab.Put(A_src.data(), A_src.size() * 4));
    ASSERT_TRUE(xb.Put(x.data(), n2 * 4));
    ASSERT_TRUE(yb.Put(y0.data(), n2 * 4));
    void* fn = ProdSym("cublasSgbmv");
    ASSERT_TRUE(fn != nullptr);
    ((SgbmvV1Fn)fn)('n', m, n2, kl, ku, 2.0f, (const float*)DPc(ab.ptr), lda_g,
                    (const float*)DPc(xb.ptr), 1, 0.0f, (float*)DPw(yb.ptr), 1);
    SyncDefault();
    std::vector<char> yback(n2 * 4, 0);
    ASSERT_TRUE(yb.Get(yback.data(), yback.size()));
    std::vector<double> got(n2);
    DecodeYReal(kST, yback, n2, &got);
    const double e = RelErrReal(got, ref);
    if (!(e <= 1e-5)) { ++failures; std::fprintf(stderr, "    [v1 Sgbmv n] e=%.3e\n", e); }
  }
  // ── Dgbmv('t')（x 长 m、y 长 n）──
  {
    const int m = 4, n2 = 4, kl = 1, ku = 1, lda_g = 6;
    std::vector<double> A_src((size_t)lda_g * n2, 0.0);
    for (int j = 0; j < n2; ++j)
      for (int i = std::max(0, j - ku); i < std::min(m, j + kl + 1); ++i) {
        const int d = i - j;
        A_src[(size_t)(ku + d) + (size_t)j * lda_g] = 10.0 * (j + 1) + i + 1;
      }
    std::vector<double> x(m, 1.0), y0(n2, 0.0);
    const std::vector<double> ref = RefGbmv(m, n2, A_src, lda_g, kl, ku, 1, x, 2.0, y0, 0.0);
    DevBuf ab, xb, yb;
    ASSERT_TRUE(ab.Put(A_src.data(), A_src.size() * 8));
    ASSERT_TRUE(xb.Put(x.data(), m * 8));
    ASSERT_TRUE(yb.Put(y0.data(), n2 * 8));
    void* fn = ProdSym("cublasDgbmv");
    ASSERT_TRUE(fn != nullptr);
    ((DgbmvV1Fn)fn)('t', m, n2, kl, ku, 2.0, (const double*)DPc(ab.ptr), lda_g,
                    (const double*)DPc(xb.ptr), 1, 0.0, (double*)DPw(yb.ptr), 1);
    SyncDefault();
    std::vector<char> yback(n2 * 8, 0);
    ASSERT_TRUE(yb.Get(yback.data(), yback.size()));
    std::vector<double> got(n2);
    DecodeYReal(kDT, yback, n2, &got);
    const double e = RelErrReal(got, ref);
    if (!(e <= 1e-10)) { ++failures; std::fprintf(stderr, "    [v1 Dgbmv t] e=%.3e\n", e); }
  }
  // ── Cgbmv('n') ──
  {
    const int m = 4, n2 = 4, kl = 1, ku = 1, lda_g = 6;
    std::vector<cuComplex> A_src((size_t)lda_g * n2, CF(NanF(), NanF()));
    std::vector<std::complex<double>> Ad(lda_g * n2);
    for (int j = 0; j < n2; ++j)
      for (int i = std::max(0, j - ku); i < std::min(m, j + kl + 1); ++i) {
        const int d = i - j;
        Ad[(size_t)(ku + d) + (size_t)j * lda_g] =
            std::complex<double>(10.0 * (j + 1) + i + 1, 0.5 * (i + 1) - j);
        A_src[(size_t)(ku + d) + (size_t)j * lda_g] =
            CF((float)(10.0 * (j + 1) + i + 1), (float)(0.5 * (i + 1) - j));
      }
    std::vector<cuComplex> x(n2, CF(1.0f, 0.5f)), y0(n2, CF(0.0f, 0.0f));
    std::vector<std::complex<double>> xd(n2);
    for (int q = 0; q < n2; ++q) xd[q] = std::complex<double>(x[q].x, x[q].y);
    const auto ref = RefGbmvCplx(m, n2, Ad, lda_g, kl, ku, 0, xd, std::complex<double>(2.0, 0.0),
                                 std::vector<std::complex<double>>(n2),
                                 std::complex<double>(0.0, 0.0));
    DevBuf ab, xb, yb;
    ASSERT_TRUE(ab.Put(A_src.data(), A_src.size() * 8));
    ASSERT_TRUE(xb.Put(x.data(), n2 * 8));
    ASSERT_TRUE(yb.Put(y0.data(), n2 * 8));
    void* fn = ProdSym("cublasCgbmv");
    ASSERT_TRUE(fn != nullptr);
    ((CgbmvV1Fn)fn)('n', m, n2, kl, ku, CF(2.0f, 0.0f), (const cuComplex*)DPc(ab.ptr), lda_g,
                    (const cuComplex*)DPc(xb.ptr), 1, CF(0.0f, 0.0f), (cuComplex*)DPw(yb.ptr), 1);
    SyncDefault();
    std::vector<char> yback(n2 * 8, 0);
    ASSERT_TRUE(yb.Get(yback.data(), yback.size()));
    std::vector<std::complex<double>> gotd(n2);
    DecodeYCplx(kCT, yback, n2, &gotd);
    const double e = RelErrCplx(gotd, ref);
    if (!(e <= 1e-5)) { ++failures; std::fprintf(stderr, "    [v1 Cgbmv n] e=%.3e\n", e); }
  }
  // ── Zgbmv('t')（x 长 m、y 长 n）──
  {
    const int m = 4, n2 = 4, kl = 1, ku = 1, lda_g = 6;
    std::vector<cuDoubleComplex> A_src((size_t)lda_g * n2, CZ(std::nan(""), std::nan("")));
    std::vector<std::complex<double>> Ad(lda_g * n2);
    for (int j = 0; j < n2; ++j)
      for (int i = std::max(0, j - ku); i < std::min(m, j + kl + 1); ++i) {
        const int d = i - j;
        Ad[(size_t)(ku + d) + (size_t)j * lda_g] =
            std::complex<double>(10.0 * (j + 1) + i + 1, -0.25 * (i + 1) + j);
        A_src[(size_t)(ku + d) + (size_t)j * lda_g] =
            CZ(10.0 * (j + 1) + i + 1, -0.25 * (i + 1) + j);
      }
    std::vector<cuDoubleComplex> x(m, CZ(1.0, -0.5)), y0(n2, CZ(0.0, 0.0));
    std::vector<std::complex<double>> xd(m);
    for (int q = 0; q < m; ++q) xd[q] = std::complex<double>(x[q].x, x[q].y);
    const auto ref = RefGbmvCplx(m, n2, Ad, lda_g, kl, ku, 1, xd, std::complex<double>(2.0, 0.0),
                                 std::vector<std::complex<double>>(n2),
                                 std::complex<double>(0.0, 0.0));
    DevBuf ab, xb, yb;
    ASSERT_TRUE(ab.Put(A_src.data(), A_src.size() * 16));
    ASSERT_TRUE(xb.Put(x.data(), m * 16));
    ASSERT_TRUE(yb.Put(y0.data(), n2 * 16));
    void* fn = ProdSym("cublasZgbmv");
    ASSERT_TRUE(fn != nullptr);
    ((ZgbmvV1Fn)fn)('t', m, n2, kl, ku, CZ(2.0, 0.0), (const cuDoubleComplex*)DPc(ab.ptr), lda_g,
                    (const cuDoubleComplex*)DPc(xb.ptr), 1, CZ(0.0, 0.0),
                    (cuDoubleComplex*)DPw(yb.ptr), 1);
    SyncDefault();
    std::vector<char> yback(n2 * 16, 0);
    ASSERT_TRUE(yb.Get(yback.data(), yback.size()));
    std::vector<std::complex<double>> gotd(n2);
    DecodeYCplx(kZT, yback, n2, &gotd);
    const double e = RelErrCplx(gotd, ref);
    if (!(e <= 1e-10)) { ++failures; std::fprintf(stderr, "    [v1 Zgbmv t] e=%.3e\n", e); }
  }

  // 钩子 Δ：Ssymv 2（数值 + 自洽）+ 其余 9 符号 × 1 = 11 local；
  // s=4（Ssymv 2 + Strmv 1 + Sgbmv 1）、d=3、c=2、z=2。
  const MvsSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 11 || snap.s != 4 || snap.d != 3 || snap.c != 2 || snap.z != 2) {
    ++failures;
    std::fprintf(stderr,
                 "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 11/4/3/2/2）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  // v1 无 handle —— 无 OffDestroy。
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 5：状态机复刻（symv S 全矩阵 16 + symv C 关键 5 + gbmv S 全矩阵 16 +
// gbmv C 关键 5 = 42；产物 observable == 官方 observable）
// 三族状态机互不相同（探针钉死）：symv 恒读 A/x（alpha==0 也读）；gbmv
// (alpha==0∧beta≠0) 不读 A/x；trmv 无标量（本用例不含）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecStdFamily, StateMachineReplication) {
  MvsHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  static const char* kPoisons[4] = {"none", "anan", "xnan", "ynan"};
  // symv S 全矩阵 16 + gbmv S 全矩阵 16。
  for (int ai = 0; ai < 2; ++ai)
    for (int bi = 0; bi < 2; ++bi)
      for (const char* poison : kPoisons) {
        RunSmCase(0, kST, h, ai, bi, poison, &failures);  // symv S
        RunSmCase(1, kST, h, ai, bi, poison, &failures);  // gbmv S
      }
  // symv C 关键 5 + gbmv C 关键 5（与 SA-0119 同款关键格）。
  static const struct { int a, b; const char* p; } kCcases[5] = {
      {0, 0, "anan"}, {0, 1, "anan"}, {1, 0, "ynan"}, {1, 1, "anan"}, {1, 1, "none"}};
  for (const auto& cc : kCcases) {
    RunSmCase(0, kCT, h, cc.a, cc.b, cc.p, &failures);  // symv C
    RunSmCase(1, kCT, h, cc.a, cc.b, cc.p, &failures);  // gbmv C
  }

  // 钩子 Δ：42 次产物调用（官方不计数）→ local=42；symv=21、gbmv=21；
  // s=32（S 16+16）、c=10（C 5+5）。
  const MvsSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 42 || snap.symv != 21 || snap.gbmv != 21 || snap.s != 32 || snap.c != 10) {
    ++failures;
    std::fprintf(stderr,
                 "    [hooks] local=%llu symv=%llu gbmv=%llu s=%llu c=%llu（期望 42/21/21/32/10）\n",
                 snap.local, snap.symv, snap.gbmv, snap.s, snap.c);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 6：退化路由（探针实证官方健康 → 转发 + 计数 + rc 一致 + local 不动）
// ⚠ 用本批符号（cublasSsymv_v2 / cublasStrmv_v2 / cublasSgbmv_v2）—— 坑#4。
// 官方退化行为（~/sa0120/out/ deg_* 探针实证）：n0/m0→rc=0、incx2→rc=0 no-op、
// uplo7/uploFull→rc=7 XERBLA（三族都校验！）、trans7→rc=7、diag7→rc=7、
// ldaBad→rc=7、klNeg/kuNeg→rc=7、null_x→rc=0 no-op（与 gemv 的 rc=7 不同）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecStdFamily, ForwardDegenerateRouting) {
  MvsHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  if (OffSym("cublasSsymv_v2") == nullptr) SKIP_TEST("官方 Ssymv_v2 缺失");
  if (OffSym("cublasStrmv_v2") == nullptr) SKIP_TEST("官方 Strmv_v2 缺失");
  if (OffSym("cublasSgbmv_v2") == nullptr) SKIP_TEST("官方 Sgbmv_v2 缺失");
  hooks.reset();
  int failures = 0;

  const int n = 4, lda = 5;
  std::vector<float> hA((size_t)lda * n + 8, 1.0f), hx(n + 4, 1.0f), hy(n + 4, 0.0f);
  DevBuf ab, xb, ypb, yob;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(xb.Put(hx.data(), hx.size() * 4));
  ASSERT_TRUE(ypb.Put(hy.data(), hy.size() * 4));
  ASSERT_TRUE(yob.Put(hy.data(), hy.size() * 4));
  const float alpha = 1.0f, beta = 0.0f;
  void* Sv = ProdSym("cublasSsymv_v2");
  void* Sv_off = OffSym("cublasSsymv_v2");
  void* Tv = ProdSym("cublasStrmv_v2");
  void* Tv_off = OffSym("cublasStrmv_v2");
  void* Gv = ProdSym("cublasSgbmv_v2");
  void* Gv_off = OffSym("cublasSgbmv_v2");
  ASSERT_TRUE(Sv && Sv_off && Tv && Tv_off && Gv && Gv_off);
  const float* A = (const float*)DPc(ab.ptr);
  const float* X = (const float*)DPc(xb.ptr);
  float* YP = (float*)DPw(ypb.ptr);
  float* YO = (float*)DPw(yob.ptr);

  // ① symv n=0（shape_nonpositive；官方 rc=0）。
  RunRouteMvs(hooks, "symv_n0", kMatvecStdRejectShapeNonPositive,
              [&] { return ((SsymvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, 0, &alpha, A, lda, X, 1, &beta, YP, 1); },
              [&] { return ((SsymvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, 0, &alpha, A, lda, X, 1, &beta, YO, 1); },
              &failures);
  // ② symv incx=2（inc_not_one；官方 rc=0 no-op）。
  RunRouteMvs(hooks, "symv_incx2", kMatvecStdRejectIncNotOne,
              [&] { return ((SsymvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, A, lda, X, 2, &beta, YP, 1); },
              [&] { return ((SsymvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, A, lda, X, 2, &beta, YO, 1); },
              &failures);
  // ③ symv uplo=7（uplo_invalid；官方 rc=7 XERBLA）。
  RunRouteMvs(hooks, "symv_uplo7", kMatvecStdRejectUploInvalid,
              [&] { return ((SsymvV2Fn)Sv)(h, (cublasFillMode_t)7, n, &alpha, A, lda, X, 1, &beta, YP, 1); },
              [&] { return ((SsymvV2Fn)Sv_off)(h, (cublasFillMode_t)7, n, &alpha, A, lda, X, 1, &beta, YO, 1); },
              &failures);
  // ④ symv uplo=FULL=2（uplo_invalid；官方 rc=7 —— 合法枚举但 symv 拒绝）。
  RunRouteMvs(hooks, "symv_uploFull", kMatvecStdRejectUploInvalid,
              [&] { return ((SsymvV2Fn)Sv)(h, CUBLAS_FILL_MODE_FULL, n, &alpha, A, lda, X, 1, &beta, YP, 1); },
              [&] { return ((SsymvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_FULL, n, &alpha, A, lda, X, 1, &beta, YO, 1); },
              &failures);
  // ⑤ symv lda=2 < n（leading_dim；官方 rc=7）。
  RunRouteMvs(hooks, "symv_ldaBad", kMatvecStdRejectLeadingDim,
              [&] { return ((SsymvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, A, 2, X, 1, &beta, YP, 1); },
              [&] { return ((SsymvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, A, 2, X, 1, &beta, YO, 1); },
              &failures);
  // ⚠ symv/trmv/gbmv 的 NULL 数据指针（官方 rc=0 no-op）**不进共享套件** ——
  //   探针实证（~/sa0120/out/deg_*.log null_x）：官方对 NULL 数据指针 rc=0 但
  //   **毒化后续 cublasCreate**（SA-0118 坑#5 batched NULL 条目同款奇异）→
  //   本套件跑完 ForwardDegenerateRouting 后所有 create 失败（实测）。沿
  //   SA-0117/0118 纪律：NULL 数据指针只探针、不进共享套件。null_pointer 准入
  //   路由由探针 + 计数枚举契约承担（无单测值级覆盖 —— 诚实标注报告 §8）。
  // ⑥ trmv n=0（shape_nonpositive）。
  RunRouteMvs(hooks, "trmv_n0", kMatvecStdRejectShapeNonPositive,
              [&] { return ((StrmvV2Fn)Tv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 0, A, lda, YP, 1); },
              [&] { return ((StrmvV2Fn)Tv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 0, A, lda, YO, 1); },
              &failures);
  // ⑧ trmv trans=7（trans_unsupported；官方 rc=7 —— trmv 校验 trans）。
  RunRouteMvs(hooks, "trmv_trans7", kMatvecStdRejectTransUnsupported,
              [&] { return ((StrmvV2Fn)Tv)(h, CUBLAS_FILL_MODE_LOWER, (cublasOperation_t)7, CUBLAS_DIAG_NON_UNIT, n, A, lda, YP, 1); },
              [&] { return ((StrmvV2Fn)Tv_off)(h, CUBLAS_FILL_MODE_LOWER, (cublasOperation_t)7, CUBLAS_DIAG_NON_UNIT, n, A, lda, YO, 1); },
              &failures);
  // ⑨ trmv diag=7（diag_invalid；官方 rc=7；cuBLAS 无 'D'）。
  RunRouteMvs(hooks, "trmv_diag7", kMatvecStdRejectDiagInvalid,
              [&] { return ((StrmvV2Fn)Tv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, (cublasDiagType_t)7, n, A, lda, YP, 1); },
              [&] { return ((StrmvV2Fn)Tv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, (cublasDiagType_t)7, n, A, lda, YO, 1); },
              &failures);
  // ⑩ trmv uplo=7（uplo_invalid）。
  RunRouteMvs(hooks, "trmv_uplo7", kMatvecStdRejectUploInvalid,
              [&] { return ((StrmvV2Fn)Tv)(h, (cublasFillMode_t)7, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, A, lda, YP, 1); },
              [&] { return ((StrmvV2Fn)Tv_off)(h, (cublasFillMode_t)7, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, A, lda, YO, 1); },
              &failures);
  // ⑪ gbmv m=0（shape_nonpositive）。
  RunRouteMvs(hooks, "gbmv_m0", kMatvecStdRejectShapeNonPositive,
              [&] { return ((SgbmvV2Fn)Gv)(h, CUBLAS_OP_N, 0, n, 1, 1, &alpha, A, lda, X, 1, &beta, YP, 1); },
              [&] { return ((SgbmvV2Fn)Gv_off)(h, CUBLAS_OP_N, 0, n, 1, 1, &alpha, A, lda, X, 1, &beta, YO, 1); },
              &failures);
  // ⑫ gbmv kl=-1（band_invalid；官方 rc=7）。
  RunRouteMvs(hooks, "gbmv_klNeg", kMatvecStdRejectBandInvalid,
              [&] { return ((SgbmvV2Fn)Gv)(h, CUBLAS_OP_N, n, n, -1, 1, &alpha, A, lda, X, 1, &beta, YP, 1); },
              [&] { return ((SgbmvV2Fn)Gv_off)(h, CUBLAS_OP_N, n, n, -1, 1, &alpha, A, lda, X, 1, &beta, YO, 1); },
              &failures);
  // ⑬ gbmv ku=-1（band_invalid）。
  RunRouteMvs(hooks, "gbmv_kuNeg", kMatvecStdRejectBandInvalid,
              [&] { return ((SgbmvV2Fn)Gv)(h, CUBLAS_OP_N, n, n, 1, -1, &alpha, A, lda, X, 1, &beta, YP, 1); },
              [&] { return ((SgbmvV2Fn)Gv_off)(h, CUBLAS_OP_N, n, n, 1, -1, &alpha, A, lda, X, 1, &beta, YO, 1); },
              &failures);
  // ⑭ gbmv lda=3 < kl+ku+1=5（leading_dim；官方 rc=7）。
  RunRouteMvs(hooks, "gbmv_ldaSmall", kMatvecStdRejectLeadingDim,
              [&] { return ((SgbmvV2Fn)Gv)(h, CUBLAS_OP_N, n, n, 2, 2, &alpha, A, 3, X, 1, &beta, YP, 1); },
              [&] { return ((SgbmvV2Fn)Gv_off)(h, CUBLAS_OP_N, n, n, 2, 2, &alpha, A, 3, X, 1, &beta, YO, 1); },
              &failures);
  // ⑮ gbmv trans=7（trans_unsupported；官方 rc=7）。
  RunRouteMvs(hooks, "gbmv_trans7", kMatvecStdRejectTransUnsupported,
              [&] { return ((SgbmvV2Fn)Gv)(h, (cublasOperation_t)7, n, n, 1, 1, &alpha, A, lda, X, 1, &beta, YP, 1); },
              [&] { return ((SgbmvV2Fn)Gv_off)(h, (cublasOperation_t)7, n, n, 1, 1, &alpha, A, lda, X, 1, &beta, YO, 1); },
              &failures);

  // 钩子 Δ：local 不动；uplo×3 + trans×2 + diag×1 + shape×3 + inc×1 + band×2 +
  // lda×2 = 14（NULL 数据指针不进共享套件 —— 毒化，见上）。
  const MvsSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu（期望 0 —— 全部转发）\n", snap.local);
  }
  const unsigned long long expect_reject[kMvsReasonCount] = {
      0, 0, 3, 2, 1, 3, 1, 2, 2, 0, 0, 0, 0, 0};
  for (int i = 0; i < kMvsReasonCount; ++i) {
    if (snap.reject[static_cast<size_t>(i)] != expect_reject[i]) {
      ++failures;
      std::fprintf(stderr, "    [hooks] reject[%s]=%llu（期望 %llu）\n",
                   opencuda::cublas::MatvecStdRejectReasonName(i),
                   snap.reject[static_cast<size_t>(i)], expect_reject[i]);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 7：NULL handle 逐族（三族都 rc=1 不崩 —— 逐族探针；与 SA-0119 混合 gemv
// 的段错误不同！）。rc 一致 + null_handle 计数。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecStdFamily, NullHandleForward) {
  MvsHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 3, lda = 4;
  std::vector<float> hA((size_t)lda * n, 1.0f), hx(n, 1.0f), hy(n, 0.0f);
  DevBuf ab, xb, ypb, yob;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(xb.Put(hx.data(), hx.size() * 4));
  ASSERT_TRUE(ypb.Put(hy.data(), hy.size() * 4));
  ASSERT_TRUE(yob.Put(hy.data(), hy.size() * 4));
  const float alpha = 1.0f, beta = 0.0f;
  void* Sv = ProdSym("cublasSsymv_v2");
  void* Sv_off = OffSym("cublasSsymv_v2");
  void* Tv = ProdSym("cublasStrmv_v2");
  void* Tv_off = OffSym("cublasStrmv_v2");
  void* Gv = ProdSym("cublasSgbmv_v2");
  void* Gv_off = OffSym("cublasSgbmv_v2");
  ASSERT_TRUE(Sv && Sv_off && Tv && Tv_off && Gv && Gv_off);

  RunRouteMvs(hooks, "symv_nullhandle", kMatvecStdRejectNullHandle,
              [&] { return ((SsymvV2Fn)Sv)(nullptr, CUBLAS_FILL_MODE_LOWER, n, &alpha, (const float*)DPc(ab.ptr), lda, (const float*)DPc(xb.ptr), 1, &beta, (float*)DPw(ypb.ptr), 1); },
              [&] { return ((SsymvV2Fn)Sv_off)(nullptr, CUBLAS_FILL_MODE_LOWER, n, &alpha, (const float*)DPc(ab.ptr), lda, (const float*)DPc(xb.ptr), 1, &beta, (float*)DPw(yob.ptr), 1); },
              &failures);
  RunRouteMvs(hooks, "trmv_nullhandle", kMatvecStdRejectNullHandle,
              [&] { return ((StrmvV2Fn)Tv)(nullptr, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, (const float*)DPc(ab.ptr), lda, (float*)DPw(ypb.ptr), 1); },
              [&] { return ((StrmvV2Fn)Tv_off)(nullptr, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, (const float*)DPc(ab.ptr), lda, (float*)DPw(yob.ptr), 1); },
              &failures);
  RunRouteMvs(hooks, "gbmv_nullhandle", kMatvecStdRejectNullHandle,
              [&] { return ((SgbmvV2Fn)Gv)(nullptr, CUBLAS_OP_N, n, n, 1, 1, &alpha, (const float*)DPc(ab.ptr), lda, (const float*)DPc(xb.ptr), 1, &beta, (float*)DPw(ypb.ptr), 1); },
              [&] { return ((SgbmvV2Fn)Gv_off)(nullptr, CUBLAS_OP_N, n, n, 1, 1, &alpha, (const float*)DPc(ab.ptr), lda, (const float*)DPc(xb.ptr), 1, &beta, (float*)DPw(yob.ptr), 1); },
              &failures);

  const MvsSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 0 || snap.reject[kMatvecStdRejectNullHandle] != 3) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu null_handle=%llu（期望 0/3）\n", snap.local,
                 snap.reject[kMatvecStdRejectNullHandle]);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 8：DEVICE 指针模式（symv/gbmv 设备标量缓冲 —— 坑#2）→ 转发 + 计数 +
// 恢复 HOST + sanity；trmv 无标量 → DEVICE 模式也本地（指针模式无关）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecStdFamily, DeviceModeForward) {
  MvsHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  if (OffSym("cublasSsymv_v2") == nullptr) SKIP_TEST("官方 Ssymv_v2 缺失");
  if (OffSym("cublasSgbmv_v2") == nullptr) SKIP_TEST("官方 Sgbmv_v2 缺失");
  hooks.reset();
  int failures = 0;

  const int n = 8, lda = 9;
  std::vector<float> hA((size_t)lda * n, 0.0f);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      if (i >= j) hA[(size_t)i + (size_t)j * lda] = (float)(j * n + i + 1);
  std::vector<float> hx(n, 1.0f), hy0(n, 7.0f);
  DevBuf ab, xb, ypb, yob, al, be;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(xb.Put(hx.data(), hx.size() * 4));
  ASSERT_TRUE(ypb.Put(hy0.data(), hy0.size() * 4));
  ASSERT_TRUE(yob.Put(hy0.data(), hy0.size() * 4));
  // ⚠ DEVICE 标量**必须设备缓冲**（host stack 污染同进程后续 create —— 坑#2）。
  std::vector<float> halpha(1, 2.0f), hbeta(1, 3.0f);
  ASSERT_TRUE(al.Put(halpha.data(), 4));
  ASSERT_TRUE(be.Put(hbeta.data(), 4));
  const float* aD = (const float*)DPc(al.ptr);
  const float* bD = (const float*)DPc(be.ptr);
  void* Sv = ProdSym("cublasSsymv_v2");
  void* Sv_off = OffSym("cublasSsymv_v2");
  void* Gv = ProdSym("cublasSgbmv_v2");
  void* Gv_off = OffSym("cublasSgbmv_v2");
  void* Tv = ProdSym("cublasStrmv_v2");
  ASSERT_TRUE(Sv && Sv_off && Gv && Gv_off && Tv);

  // ── symv DEVICE → 转发 ──
  ASSERT_EQ(OffSetPointerMode()(h, CUBLAS_POINTER_MODE_DEVICE), CUBLAS_STATUS_SUCCESS);
  {
    const MvsSnapshot before = SnapshotHooks(hooks);
    const cublasStatus_t rc_p =
        ((SsymvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, n, aD, (const float*)DPc(ab.ptr), lda,
                        (const float*)DPc(xb.ptr), 1, bD, (float*)DPw(ypb.ptr), 1);
    SyncDefault();
    const cublasStatus_t rc_o =
        ((SsymvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, n, aD, (const float*)DPc(ab.ptr), lda,
                            (const float*)DPc(xb.ptr), 1, bD, (float*)DPw(yob.ptr), 1);
    SyncDefault();
    if (rc_p != rc_o || rc_p != CUBLAS_STATUS_SUCCESS) {
      ++failures;
      std::fprintf(stderr, "    [devmode symv] rc 产物=%d 官方=%d（期望都 0）\n", (int)rc_p,
                   (int)rc_o);
    }
    const MvsSnapshot after = SnapshotHooks(hooks);
    if (after.reject[kMatvecStdRejectDeviceMode] - before.reject[kMatvecStdRejectDeviceMode] != 1 ||
        after.local != before.local) {
      ++failures;
      std::fprintf(stderr, "    [devmode symv] device_mode/local Δ 异常\n");
    }
  }
  // ── gbmv DEVICE → 转发（band：kl=ku=1；x/y 长 n）──
  {
    const MvsSnapshot before = SnapshotHooks(hooks);
    const cublasStatus_t rc_p =
        ((SgbmvV2Fn)Gv)(h, CUBLAS_OP_N, n, n, 1, 1, aD, (const float*)DPc(ab.ptr), lda,
                        (const float*)DPc(xb.ptr), 1, bD, (float*)DPw(ypb.ptr), 1);
    SyncDefault();
    const cublasStatus_t rc_o =
        ((SgbmvV2Fn)Gv_off)(h, CUBLAS_OP_N, n, n, 1, 1, aD, (const float*)DPc(ab.ptr), lda,
                            (const float*)DPc(xb.ptr), 1, bD, (float*)DPw(yob.ptr), 1);
    SyncDefault();
    if (rc_p != rc_o || rc_p != CUBLAS_STATUS_SUCCESS) {
      ++failures;
      std::fprintf(stderr, "    [devmode gbmv] rc 产物=%d 官方=%d\n", (int)rc_p, (int)rc_o);
    }
    const MvsSnapshot after = SnapshotHooks(hooks);
    if (after.reject[kMatvecStdRejectDeviceMode] - before.reject[kMatvecStdRejectDeviceMode] != 1 ||
        after.local != before.local) {
      ++failures;
      std::fprintf(stderr, "    [devmode gbmv] device_mode/local Δ 异常\n");
    }
  }
  // ── trmv DEVICE → 本地（无标量 → 指针模式无关）──
  {
    const MvsSnapshot before = SnapshotHooks(hooks);
    // 重传 y0（in-place 自清理 —— 上面 symv/gbmv 已写过 ypb）。
    ASSERT_TRUE(ypb.Upload(hy0.data(), hy0.size() * 4));
    const cublasStatus_t rc_p =
        ((StrmvV2Fn)Tv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n,
                        (const float*)DPc(ab.ptr), lda, (float*)DPw(ypb.ptr), 1);
    SyncDefault();
    if (rc_p != CUBLAS_STATUS_SUCCESS) {
      ++failures;
      std::fprintf(stderr, "    [devmode trmv] rc=%d（期望 0 —— 本地）\n", (int)rc_p);
    }
    const MvsSnapshot after = SnapshotHooks(hooks);
    if (after.local != before.local + 1 || after.trmv != before.trmv + 1) {
      ++failures;
      std::fprintf(stderr, "    [devmode trmv] local/trmv Δ 异常（期望 +1/+1）\n");
    }
    // 值正确性（vs fp64 参考；uplo=L trans=N diag=N）。⚠ x 缓冲已重传 hy0=7.0
    //   → 参考的 x 必须是 7.0（不是 hx=1.0）。
    const std::vector<double> x7(n, 7.0);
    const std::vector<double> ref = RefTrmvReal(n, PackReal(kST, hA).dec_r, lda, 0, 0, 0, x7);
    std::vector<char> yback(n * 4, 0);
    ypb.Get(yback.data(), yback.size());
    std::vector<double> got(n);
    DecodeYReal(kST, yback, n, &got);
    const double e = RelErrReal(got, ref);
    if (!(e <= 1e-5)) {
      ++failures;
      std::fprintf(stderr, "    [devmode trmv 值] e=%.3e\n", e);
    }
  }
  // ── 恢复 HOST + symv sanity（local 恢复）──
  ASSERT_EQ(OffSetPointerMode()(h, CUBLAS_POINTER_MODE_HOST), CUBLAS_STATUS_SUCCESS);
  {
    const MvsSnapshot before = SnapshotHooks(hooks);
    ASSERT_TRUE(ypb.Upload(hy0.data(), hy0.size() * 4));
    const float alpha = 2.0f, beta = 3.0f;
    const cublasStatus_t rc_s =
        ((SsymvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, (const float*)DPc(ab.ptr), lda,
                        (const float*)DPc(xb.ptr), 1, &beta, (float*)DPw(ypb.ptr), 1);
    SyncDefault();
    if (rc_s != CUBLAS_STATUS_SUCCESS) {
      ++failures;
      std::fprintf(stderr, "    [devmode sanity] rc=%d\n", (int)rc_s);
    }
    const MvsSnapshot after = SnapshotHooks(hooks);
    if (after.local != before.local + 1) {
      ++failures;
      std::fprintf(stderr, "    [devmode sanity] local 没动\n");
    }
    const std::vector<double> hx_d2(hx.begin(), hx.end());
    const std::vector<double> ref =
        RefSymvReal(n, PackReal(kST, hA).dec_r, lda, 0, hx_d2, 2.0,
                    std::vector<double>(n, 7.0), 3.0);
    std::vector<char> yback(n * 4, 0);
    ypb.Get(yback.data(), yback.size());
    std::vector<double> got(n);
    DecodeYReal(kST, yback, n, &got);
    const double e = RelErrReal(got, ref);
    if (!(e <= 1e-5)) {
      ++failures;
      std::fprintf(stderr, "    [devmode sanity 值] e=%.3e\n", e);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 9：in-place（symv/gbmv x==y）→ 转发 + inplace 计数（官方正确支持 ——
// 探针实证；本地 block-per-output 内核有跨 block 竞态 → 准入边界）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecStdFamily, InplaceForward) {
  MvsHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 4, lda = 5;
  std::vector<float> hA((size_t)lda * n, 1.0f), hv(n, 1.0f);
  DevBuf ab, vpb, vob;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(vpb.Put(hv.data(), hv.size() * 4));
  ASSERT_TRUE(vob.Put(hv.data(), hv.size() * 4));
  const float alpha = 1.0f, beta = 0.0f;
  void* Sv = ProdSym("cublasSsymv_v2");
  void* Sv_off = OffSym("cublasSsymv_v2");
  void* Gv = ProdSym("cublasSgbmv_v2");
  void* Gv_off = OffSym("cublasSgbmv_v2");
  ASSERT_TRUE(Sv && Sv_off && Gv && Gv_off);

  // symv x==y（同缓冲）。
  RunRouteMvs(hooks, "symv_inplace", kMatvecStdRejectInplace,
              [&] { return ((SsymvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, (const float*)DPc(ab.ptr), lda, (float*)DPw(vpb.ptr), 1, &beta, (float*)DPw(vpb.ptr), 1); },
              [&] { return ((SsymvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, (const float*)DPc(ab.ptr), lda, (float*)DPw(vob.ptr), 1, &beta, (float*)DPw(vob.ptr), 1); },
              &failures);
  // gbmv x==y（m=n=4 同长）。
  RunRouteMvs(hooks, "gbmv_inplace", kMatvecStdRejectInplace,
              [&] { return ((SgbmvV2Fn)Gv)(h, CUBLAS_OP_N, n, n, 1, 1, &alpha, (const float*)DPc(ab.ptr), lda, (float*)DPw(vpb.ptr), 1, &beta, (float*)DPw(vpb.ptr), 1); },
              [&] { return ((SgbmvV2Fn)Gv_off)(h, CUBLAS_OP_N, n, n, 1, 1, &alpha, (const float*)DPc(ab.ptr), lda, (float*)DPw(vob.ptr), 1, &beta, (float*)DPw(vob.ptr), 1); },
              &failures);

  const MvsSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 0 || snap.reject[kMatvecStdRejectInplace] != 2) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu inplace=%llu（期望 0/2）\n", snap.local,
                 snap.reject[kMatvecStdRejectInplace]);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 10：binding（34 符号 STB_GLOBAL + defined；W→T 证明）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecStdFamily, BindingAll34AreGlobal) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  const std::string path = ProductPath();
  static const char* const kNames[34] = {
      // symv 10（S/D base + v2 + v2_64；C/Z 仅 v2 + v2_64）。
      "cublasSsymv", "cublasSsymv_v2", "cublasSsymv_v2_64",
      "cublasDsymv", "cublasDsymv_v2", "cublasDsymv_v2_64",
      "cublasCsymv_v2", "cublasCsymv_v2_64",
      "cublasZsymv_v2", "cublasZsymv_v2_64",
      // trmv 12。
      "cublasStrmv", "cublasStrmv_v2", "cublasStrmv_v2_64",
      "cublasDtrmv", "cublasDtrmv_v2", "cublasDtrmv_v2_64",
      "cublasCtrmv", "cublasCtrmv_v2", "cublasCtrmv_v2_64",
      "cublasZtrmv", "cublasZtrmv_v2", "cublasZtrmv_v2_64",
      // gbmv 12。
      "cublasSgbmv", "cublasSgbmv_v2", "cublasSgbmv_v2_64",
      "cublasDgbmv", "cublasDgbmv_v2", "cublasDgbmv_v2_64",
      "cublasCgbmv", "cublasCgbmv_v2", "cublasCgbmv_v2_64",
      "cublasZgbmv", "cublasZgbmv_v2", "cublasZgbmv_v2_64",
  };
  int global_defined = 0;
  for (const char* name : kNames) {
    const auto info = QueryDynamicSymbol(path, name);
    if (info.binding == SymbolBinding::kGlobal && info.defined) ++global_defined;
  }
  EXPECT_EQ(global_defined, 34);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 11：reset 全清零
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecStdFamily, ResetZeroesAllCounters) {
  MvsHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  // 制造计数：1 次 local（symv 合法）+ 1 次拒绝（n=0）。
  const int n = 3, lda = 4;
  std::vector<float> hA((size_t)lda * n, 1.0f), hx(n, 1.0f), hy(n, 0.0f);
  DevBuf ab, xb, yb;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(xb.Put(hx.data(), hx.size() * 4));
  ASSERT_TRUE(yb.Put(hy.data(), hy.size() * 4));
  const float alpha = 1.0f, beta = 0.0f;
  void* Sv = ProdSym("cublasSsymv_v2");
  ASSERT_TRUE(Sv != nullptr);
  ((SsymvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, (const float*)DPc(ab.ptr), lda,
                  (const float*)DPc(xb.ptr), 1, &beta, (float*)DPw(yb.ptr), 1);
  SyncDefault();
  ((SsymvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, 0, &alpha, (const float*)DPc(ab.ptr), lda,
                  (const float*)DPc(xb.ptr), 1, &beta, (float*)DPw(yb.ptr), 1);
  SyncDefault();
  MvsSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 1 || snap.symv != 1 || snap.s != 1 ||
      snap.reject[kMatvecStdRejectShapeNonPositive] != 1) {
    ++failures;
    std::fprintf(stderr, "    [reset 前] local=%llu symv=%llu s=%llu shape=%llu（期望 1/1/1/1）\n",
                 snap.local, snap.symv, snap.s, snap.reject[kMatvecStdRejectShapeNonPositive]);
  }

  hooks.reset();
  snap = SnapshotHooks(hooks);
  bool all_zero =
      (snap.local == 0 && snap.symv == 0 && snap.trmv == 0 && snap.gbmv == 0 && snap.s == 0 &&
       snap.d == 0 && snap.c == 0 && snap.z == 0);
  for (int i = 0; i < kMvsReasonCount; ++i) {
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
// 用例 12：枚举契约（14 条名字 + 顺序钉死；越界防御）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecStdFamily, ReasonEnumLayoutIsStable) {
  MvsHooks hooks;
  std::string err;
  if (!ResolveMvsHooks(&hooks, &err)) SKIP_TEST(err);
  static const char* const kExpect[kMvsReasonCount] = {
      "null_handle",
      "null_pointer",
      "uplo_invalid",
      "trans_unsupported",
      "diag_invalid",
      "shape_nonpositive",
      "inc_not_one",
      "band_invalid",
      "leading_dim",
      "dim_too_large",
      "inplace",
      "device_mode",
      "stream",
      "driver_launch",
  };
  int failures = 0;
  for (int i = 0; i < kMvsReasonCount; ++i) {
    if (std::strcmp(opencuda::cublas::MatvecStdRejectReasonName(i), kExpect[i]) != 0) {
      ++failures;
      std::fprintf(stderr, "    [enum] #%d = %s（期望 %s）\n", i,
                   opencuda::cublas::MatvecStdRejectReasonName(i), kExpect[i]);
    }
  }
  if (hooks.reject(-1) != 0 || hooks.reject(kMvsReasonCount) != 0) {
    ++failures;
    std::fprintf(stderr, "    [enum] 越界计数非 0\n");
  }
  EXPECT_EQ(failures, 0);
}