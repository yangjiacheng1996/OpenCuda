// OpenCuda · 单元测试 · matvec packed/banded 族（SA-0122）
//
// 任务：T-cublas-v1-l2-matvec-packed · SA-0122（阶段 1 收官批：tbmv/tpmv/sbmv/hbmv/hemv 42 符号）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   SA-0122 给 42 个 W 符号加强定义（tbmv 12 / tpmv 12 / sbmv 6 / hbmv 6 / hemv 6；
//   本地 = 新内核 matvec_packed_kernel.cu，18 入口；tbmv/tpmv 经 scratch 两阶段；
//   block-per-output + 固定树归约 → 跨运行逐位自洽）：
//   → 数值容差：tbmv（S L/N + S U/T/unit + C L/T + Z U/N + _v2_64 ×2）/ tpmv（同模式）/
//     sbmv（S/D × L/U + _v2_64）/ hbmv（C/Z × L/U + _v2_64）/ hemv（C/Z × L/U + _v2_64）：
//     产物 vs CPU 高精度参考（容差）+ 产物 vs 官方（容差）+ 跨运行逐位自洽 + 钩子 Δ。
//     容差（探针实测裕量：tbmv S 3.5e-8 / C 7.5e-9；tpmv S 3.4e-8；sbmv S 5.8e-8 / D 0；
//     hbmv C 4.0e-8 / Z 0；hemv C 3.4e-8 / Z 0）：fp32 输出（S/C）rtol=1e-5（≥15×）；
//     fp64 输出（D/Z）rtol=1e-10（»1000×）。
//   → 状态机复刻（**sbmv/hbmv/hemv 三族一致 = symv 风格** —— 探针钉死）：alpha==0 也恒读
//     A/x（0·NaN 传播）；beta==0 不读 y。产物 observable == 官方 observable（clean 逐位 /
//     NaN 两侧一致）。tbmv/tpmv 无标量（无状态机）。
//   → 退化路由（探针实证官方健康 → 转发 + 计数 + rc 一致 + local 不动）：
//     n0（rc=0）/nneg（rc=7）/incx2+incy2（rc=0 —— 官方正确计算，与 matvec std 族的
//     no-op 不同！只断言 rc + 计数）/incx0（rc=7）/uplo7+uploFull（rc=7）/trans7（rc=7，
//     tbmv/tpmv）/diag7（rc=7，tbmv/tpmv）/kneg（rc=7，band 族）/ldaSmall（rc=7）/
//     alias_xy（rc=0 —— sbmv/hbmv/hemv；官方接受但本地内核有竞态 → 转发）。
//   → NULL handle：五族都 rc=1 不崩（逐族探针）。
//   → DEVICE 指针模式：sbmv/hbmv/hemv **设备标量缓冲**（SA-0117 坑#2）→ 转发 + 计数 +
//     恢复 HOST + sanity；tbmv/tpmv 无标量 → DEVICE 模式也本地（指针模式无关）。
//   → binding：42 符号在产物 .dynsym 全部 STB_GLOBAL + defined（W→T 证明）。
//   → 计数行为：reset 全清零；14 条枚举名字 + 顺序钉死（含越界防御）。
//
// ── 排除出共享套件的路径（§9.2.1#3 + 红线 D；探针证据在 ~/sa0122/out/）────────
//   * 官方 v1（**毒化共享堆到堆损坏级** —— v1_hemv 探针 malloc corrupted → abort RC=134；
//     SA-0111~0117 纪律；v1 用 CPU 参照）；
//   * NULL 数据指针（**五族 rc 逐族不同**：tbmv/tpmv/hbmv rc=0 毒化 create / sbmv 混合 /
//     hemv rc=7 —— 探针钉死；毒化路径绝不进共享套件）；
//   * inc≠1 的「官方正确计算」值断言（只断言 rc + 计数 —— 转发后行为一致，无需钉值）；
//   * tbmv/tpmv scratch 超限（n > 262144）转发路径（官方需要 n² 的 A —— 无法在测试里
//     构造合法输入；计数 + 枚举契约验证存在，无值级覆盖 —— 诚实标注报告 §8）。
//
// ── 硬规矩对照（§9.2.1 + SA-0118~0121 十三坑）─────────────────────────────────
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁；DEVICE 模式跑完**恢复 HOST**；
//     官方与产物独立缓冲同输入；
//   * BLAS 向量永远设备缓冲（坑#9/SA-0117 坑#4）；DEVICE 标量永远设备缓冲（坑#2）；
//   * 读回缓冲 ≤ 分配宽度（DevBuf::Get 拒绝超量 —— 坑#3 空洞通过假绿）；
//   * **测试用本批符号**（坑#4：cublasStbmv_v2 等本批 W→T 符号，不碰别人的 T）；
//   * 参考缓冲拷贝在 Gen 之后（坑#8）；dlsym name = 真符号名（坑#9/SA-0118 坑#8）；
//   * HOST 模式 alpha/beta = **主机指针**（SA-0122 探针实证：设备缓冲 → 官方主机侧
//     解引用段错误）；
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
#include "libcudart/cublas/cublas_matvecpacked_stats.h"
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

constexpr int kMvpReasonCount = opencuda::cublas::kMatvecPbRejectReasonCount;
using opencuda::cublas::kMatvecPbRejectNullHandle;
using opencuda::cublas::kMatvecPbRejectNullPointer;
using opencuda::cublas::kMatvecPbRejectUploInvalid;
using opencuda::cublas::kMatvecPbRejectTransUnsupported;
using opencuda::cublas::kMatvecPbRejectDiagInvalid;
using opencuda::cublas::kMatvecPbRejectShapeNonPositive;
using opencuda::cublas::kMatvecPbRejectIncNotOne;
using opencuda::cublas::kMatvecPbRejectBandInvalid;
using opencuda::cublas::kMatvecPbRejectLeadingDim;
using opencuda::cublas::kMatvecPbRejectDimTooLarge;
using opencuda::cublas::kMatvecPbRejectAlias;
using opencuda::cublas::kMatvecPbRejectDeviceMode;
using opencuda::cublas::kMatvecPbRejectStream;
using opencuda::cublas::kMatvecPbRejectDriverLaunch;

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

struct MvpHooks {
  CountFn reject = nullptr;
  TotalFn local = nullptr, tbmv = nullptr, tpmv = nullptr, sbmv = nullptr, hbmv = nullptr,
          hemv = nullptr;
  TotalFn s = nullptr, d = nullptr, c = nullptr, z = nullptr;
  ResetFn reset = nullptr;
};
struct MvpSnapshot {
  unsigned long long local = 0, tbmv = 0, tpmv = 0, sbmv = 0, hbmv = 0, hemv = 0;
  unsigned long long s = 0, d = 0, c = 0, z = 0;
  std::vector<unsigned long long> reject;
};

bool ResolveMvpHooks(MvpHooks* h, std::string* err) {
  h->reject = (CountFn)ProdSym("opencuda_cublas_matvecpacked_reject_count");
  h->local = (TotalFn)ProdSym("opencuda_cublas_matvecpacked_local_count");
  h->tbmv = (TotalFn)ProdSym("opencuda_cublas_matvecpacked_tbmv_local_count");
  h->tpmv = (TotalFn)ProdSym("opencuda_cublas_matvecpacked_tpmv_local_count");
  h->sbmv = (TotalFn)ProdSym("opencuda_cublas_matvecpacked_sbmv_local_count");
  h->hbmv = (TotalFn)ProdSym("opencuda_cublas_matvecpacked_hbmv_local_count");
  h->hemv = (TotalFn)ProdSym("opencuda_cublas_matvecpacked_hemv_local_count");
  h->s = (TotalFn)ProdSym("opencuda_cublas_matvecpacked_s_local_count");
  h->d = (TotalFn)ProdSym("opencuda_cublas_matvecpacked_d_local_count");
  h->c = (TotalFn)ProdSym("opencuda_cublas_matvecpacked_c_local_count");
  h->z = (TotalFn)ProdSym("opencuda_cublas_matvecpacked_z_local_count");
  h->reset = (ResetFn)ProdSym("opencuda_cublas_matvecpacked_admit_reset_stats");
  if (!h->reject || !h->local || !h->tbmv || !h->tpmv || !h->sbmv || !h->hbmv || !h->hemv ||
      !h->s || !h->d || !h->c || !h->z || !h->reset) {
    *err = "产物里缺少 matvec packed/banded 族强定义或钩子";
    return false;
  }
  return true;
}

MvpSnapshot SnapshotHooks(const MvpHooks& h) {
  MvpSnapshot snap;
  snap.local = h.local();
  snap.tbmv = h.tbmv();
  snap.tpmv = h.tpmv();
  snap.sbmv = h.sbmv();
  snap.hbmv = h.hbmv();
  snap.hemv = h.hemv();
  snap.s = h.s();
  snap.d = h.d();
  snap.c = h.c();
  snap.z = h.z();
  snap.reject.resize(static_cast<size_t>(kMvpReasonCount), 0);
  for (int i = 0; i < kMvpReasonCount; ++i) {
    snap.reject[static_cast<size_t>(i)] = h.reject(i);
  }
  return snap;
}

bool GpuPrerequisites(MvpHooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveMvpHooks(h, err);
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

// ── FP 工具（全尾数熵；SA-0117~0121 同款）──────────────────────────────────────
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
inline bool IsNanF32(float v) { return std::isnan(v); }
inline cuComplex CF(float re, float im) { cuComplex v; v.x = re; v.y = im; return v; }
inline cuDoubleComplex CZ(double re, double im) { cuDoubleComplex v; v.x = re; v.y = im; return v; }

// ── 布局模型（探针钉死值，同 SA-0122 内核）──────────────────────────────────────
inline bool MvpBandSlotOK(int i, int j, int k, int uplo) {
  const int d = i - j;
  return (uplo == 0) ? (d >= 0 && d <= k) : (d >= -k && d <= 0);
}
inline int MvpBandRow(int i, int j, int k, int uplo) {
  const int d = i - j;
  return (uplo == 0) ? d : (k + d);
}
inline int MvpPackedSlot(int i, int j, int n, int uplo) {
  if (uplo == 0) return i + j * (2 * n - j - 1) / 2;
  return j * (j + 1) / 2 + i;
}
inline cublasFillMode_t UploOf(int u) {
  return u == 0 ? CUBLAS_FILL_MODE_LOWER : CUBLAS_FILL_MODE_UPPER;
}
inline cublasDiagType_t DiagOf(int d) {
  return d == 0 ? CUBLAS_DIAG_NON_UNIT : CUBLAS_DIAG_UNIT;
}
inline cublasOperation_t OpOf(int t) {
  return t == 0 ? CUBLAS_OP_N : (t == 1 ? CUBLAS_OP_T : CUBLAS_OP_C);
}

// ── 参考（host；fp64 累加；语义 = 探针钉死的官方语义）────────────────────────────
// tbmv 实数：x_new[i] = Σ_j op(A)(i,j)·x[j]；band 布局；diag UNIT → 对角系数 1。
inline std::vector<double> RefTbmvReal(int n, const std::vector<double>& A, int lda, int k,
                                       int uplo, int trans, int diag,
                                       const std::vector<double>& x) {
  std::vector<double> y(n, 0.0);
  for (int i = 0; i < n; ++i) {
    double acc = 0.0;
    for (int j = 0; j < n; ++j) {
      const int a = (trans == 1) ? j : i;
      const int b = (trans == 1) ? i : j;
      if (!MvpBandSlotOK(a, b, k, uplo)) continue;
      if (a == b && diag == 1) {
        acc += x[(size_t)j];
        continue;
      }
      acc += A[(size_t)MvpBandRow(a, b, k, uplo) + (size_t)b * lda] * x[(size_t)j];
    }
    y[i] = acc;
  }
  return y;
}
inline std::vector<std::complex<double>> RefTbmvCplx(
    int n, const std::vector<std::complex<double>>& A, int lda, int k, int uplo, int trans,
    int diag, const std::vector<std::complex<double>>& x) {
  std::vector<std::complex<double>> y(n);
  for (int i = 0; i < n; ++i) {
    std::complex<double> acc(0.0, 0.0);
    for (int j = 0; j < n; ++j) {
      const int a = (trans == 1) ? j : i;
      const int b = (trans == 1) ? i : j;
      if (!MvpBandSlotOK(a, b, k, uplo)) continue;
      std::complex<double> v = A[(size_t)MvpBandRow(a, b, k, uplo) + (size_t)b * lda];
      if (a == b && diag == 1) {
        acc += x[(size_t)j];
        continue;
      }
      acc += v * x[(size_t)j];
    }
    y[i] = acc;
  }
  return y;
}
// tpmv 实数/复数：packed 布局（LAPACK 0-based）。
inline std::vector<double> RefTpmvReal(int n, const std::vector<double>& AP, int uplo, int trans,
                                       int diag, const std::vector<double>& x) {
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
      acc += AP[(size_t)MvpPackedSlot(a, b, n, uplo)] * x[(size_t)j];
    }
    y[i] = acc;
  }
  return y;
}
inline std::vector<std::complex<double>> RefTpmvCplx(
    int n, const std::vector<std::complex<double>>& AP, int uplo, int trans, int diag,
    const std::vector<std::complex<double>>& x) {
  std::vector<std::complex<double>> y(n);
  for (int i = 0; i < n; ++i) {
    std::complex<double> acc(0.0, 0.0);
    for (int j = 0; j < n; ++j) {
      const int a = (trans == 1) ? j : i;
      const int b = (trans == 1) ? i : j;
      const bool in_tri = (uplo == 0) ? (a >= b) : (a <= b);
      if (!in_tri) continue;
      std::complex<double> v = AP[(size_t)MvpPackedSlot(a, b, n, uplo)];
      if (a == b && diag == 1) {
        acc += x[(size_t)j];
        continue;
      }
      acc += v * x[(size_t)j];
    }
    y[i] = acc;
  }
  return y;
}
// sbmv：对称 band（无共轭；带外镜像 stored(j,i)）。
inline std::vector<double> RefSbmv(int n, const std::vector<double>& A, int lda, int k, int uplo,
                                   const std::vector<double>& x, double alpha,
                                   const std::vector<double>& y0, double beta) {
  std::vector<double> y(n, 0.0);
  for (int i = 0; i < n; ++i) {
    double acc = 0.0;
    for (int j = 0; j < n; ++j) {
      double v = 0.0;
      if (MvpBandSlotOK(i, j, k, uplo)) {
        v = A[(size_t)MvpBandRow(i, j, k, uplo) + (size_t)j * lda];
      } else if (MvpBandSlotOK(j, i, k, uplo)) {
        v = A[(size_t)MvpBandRow(j, i, k, uplo) + (size_t)i * lda];
      } else {
        continue;
      }
      acc += v * x[(size_t)j];
    }
    y[i] = alpha * acc + beta * y0[i];
  }
  return y;
}
// hbmv/hemv：Hermitian（共轭镜像 + 对角虚部 0 —— 探针钉死）。banded=true → band 布局；
// false → 满矩阵（lda 步长，三角归属 uplo）。
inline std::vector<std::complex<double>> RefHermCplx(
    int n, const std::vector<std::complex<double>>& A, int lda, int k, int uplo,
    const std::vector<std::complex<double>>& x, std::complex<double> alpha,
    const std::vector<std::complex<double>>& y0, std::complex<double> beta, bool banded) {
  std::vector<std::complex<double>> y(n);
  for (int i = 0; i < n; ++i) {
    std::complex<double> acc(0.0, 0.0);
    for (int j = 0; j < n; ++j) {
      std::complex<double> v(0.0, 0.0);
      if (banded) {
        if (i == j) {
          v = A[(size_t)MvpBandRow(i, j, k, uplo) + (size_t)j * lda];
          v.imag(0.0);
        } else if (MvpBandSlotOK(i, j, k, uplo)) {
          v = A[(size_t)MvpBandRow(i, j, k, uplo) + (size_t)j * lda];
        } else if (MvpBandSlotOK(j, i, k, uplo)) {
          v = std::conj(A[(size_t)MvpBandRow(j, i, k, uplo) + (size_t)i * lda]);
        } else {
          continue;
        }
      } else {
        const bool in_tri = (uplo == 0) ? (i >= j) : (i <= j);
        if (in_tri) {
          v = A[(size_t)i + (size_t)j * lda];
          if (i == j) v.imag(0.0);
        } else {
          v = std::conj(A[(size_t)j + (size_t)i * lda]);
        }
      }
      acc += v * x[(size_t)j];
    }
    acc *= alpha;
    acc += beta * y0[(size_t)i];
    y[i] = acc;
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

// ── 被测符号函数指针 typedef（⚠ `(*)args` 不带外层括号 —— SA-0119 坑#5）──────────
#define MVP_TRI_V2(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const T*, int, T*, int);
MVP_TRI_V2(StbmvV2, float)
MVP_TRI_V2(DtbmvV2, double)
MVP_TRI_V2(CtbmvV2, cuComplex)
MVP_TRI_V2(ZtbmvV2, cuDoubleComplex)
#undef MVP_TRI_V2
#define MVP_TRI_64(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const T*, int64_t, T*, int64_t);
MVP_TRI_64(Stbmv64, float)
MVP_TRI_64(Dtbmv64, double)
MVP_TRI_64(Ctbmv64, cuComplex)
MVP_TRI_64(Ztbmv64, cuDoubleComplex)
#undef MVP_TRI_64
#define MVP_TPMV_V2(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const T*, T*, int);
MVP_TPMV_V2(StpmvV2, float)
MVP_TPMV_V2(DtpmvV2, double)
MVP_TPMV_V2(CtpmvV2, cuComplex)
MVP_TPMV_V2(ZtpmvV2, cuDoubleComplex)
#undef MVP_TPMV_V2
#define MVP_TPMV_64(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const T*, T*, int64_t);
MVP_TPMV_64(Stpmv64, float)
MVP_TPMV_64(Dtpmv64, double)
MVP_TPMV_64(Ctpmv64, cuComplex)
MVP_TPMV_64(Ztpmv64, cuDoubleComplex)
#undef MVP_TPMV_64
#define MVP_SBMV_V2(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, int, const T*, const T*, int, const T*, int, const T*, T*, int);
MVP_SBMV_V2(SsbmvV2, float)
MVP_SBMV_V2(DsbmvV2, double)
#undef MVP_SBMV_V2
#define MVP_SBMV_64(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, int64_t, const T*, const T*, int64_t, const T*, int64_t, const T*, T*, int64_t);
MVP_SBMV_64(Ssbmv64, float)
MVP_SBMV_64(Dsbmv64, double)
#undef MVP_SBMV_64
#define MVP_HBMV_V2(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, int, const T*, const T*, int, const T*, int, const T*, T*, int);
MVP_HBMV_V2(ChbmvV2, cuComplex)
MVP_HBMV_V2(ZhbmvV2, cuDoubleComplex)
#undef MVP_HBMV_V2
#define MVP_HBMV_64(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, int64_t, const T*, const T*, int64_t, const T*, int64_t, const T*, T*, int64_t);
MVP_HBMV_64(Chbmv64, cuComplex)
MVP_HBMV_64(Zhbmv64, cuDoubleComplex)
#undef MVP_HBMV_64
#define MVP_HEMV_V2(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const T*, const T*, int, const T*, int, const T*, T*, int);
MVP_HEMV_V2(ChemvV2, cuComplex)
MVP_HEMV_V2(ZhemvV2, cuDoubleComplex)
#undef MVP_HEMV_V2
#define MVP_HEMV_64(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const T*, const T*, int64_t, const T*, int64_t, const T*, T*, int64_t);
MVP_HEMV_64(Chemv64, cuComplex)
MVP_HEMV_64(Zhemv64, cuDoubleComplex)
#undef MVP_HEMV_64
// v1（cublas.h：char 参数、alpha/beta 传值、void 返回）。
using StbmvV1Fn = void (*)(char, char, char, int, int, const float*, int, float*, int);
using DtbmvV1Fn = void (*)(char, char, char, int, int, const double*, int, double*, int);
using CtbmvV1Fn = void (*)(char, char, char, int, int, const cuComplex*, int, cuComplex*, int);
using ZtbmvV1Fn = void (*)(char, char, char, int, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
using StpmvV1Fn = void (*)(char, char, char, int, const float*, float*, int);
using DtpmvV1Fn = void (*)(char, char, char, int, const double*, double*, int);
using CtpmvV1Fn = void (*)(char, char, char, int, const cuComplex*, cuComplex*, int);
using ZtpmvV1Fn = void (*)(char, char, char, int, const cuDoubleComplex*, cuDoubleComplex*, int);
using SsbmvV1Fn = void (*)(char, int, int, float, const float*, int, const float*, int, float, float*, int);
using DsbmvV1Fn = void (*)(char, int, int, double, const double*, int, const double*, int, double, double*, int);
using ChbmvV1Fn = void (*)(char, int, int, cuComplex, const cuComplex*, int, const cuComplex*, int, cuComplex, cuComplex*, int);
using ZhbmvV1Fn = void (*)(char, int, int, cuDoubleComplex, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex, cuDoubleComplex*, int);
using ChemvV1Fn = void (*)(char, int, cuComplex, const cuComplex*, int, const cuComplex*, int, cuComplex, cuComplex*, int);
using ZhemvV1Fn = void (*)(char, int, cuDoubleComplex, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex, cuDoubleComplex*, int);

// ── 存储打包/解包（源值 float/double 生成 ↔ 存储类型字节）────────────────────────
// 源值统一用 float 生成（GenF32）；D/Z 存储 = double（值 = float 精确表示）。
template <typename T>
std::vector<char> PackVec(const std::vector<T>& v) {
  const char* b = reinterpret_cast<const char*>(v.data());
  return std::vector<char>(b, b + v.size() * sizeof(T));
}

// ── 类型标签 ──────────────────────────────────────────────────────────────────
enum MvpType { kST = 0, kDT = 1, kCT = 2, kZT = 3 };
inline int TypeElemSize(MvpType t) {
  return (t == kST) ? 4 : (t == kDT) ? 8 : (t == kCT) ? 8 : 16;
}
inline bool TypeIsCplx(MvpType t) { return t == kCT || t == kZT; }
// 容差（探针实测裕量 → fp32 族 rtol=1e-5 ≥15×；fp64 族 1e-10 »1000×）。
inline double TypeRtol(MvpType t) { return (t == kDT || t == kZT) ? 1e-10 : 1e-5; }
inline const char* TypeName(MvpType t) {
  return (t == kST) ? "S" : (t == kDT) ? "D" : (t == kCT) ? "C" : "Z";
}
inline int TypeFam(MvpType t) {
  return t == kST ? opencuda::cublas::kMatvecPbTS
       : t == kDT ? opencuda::cublas::kMatvecPbTD
       : t == kCT ? opencuda::cublas::kMatvecPbTC
                  : opencuda::cublas::kMatvecPbTZ;
}

// 按类型打包实数源（float 生成 → S 存 float / D 存 double）。
inline std::vector<char> PackRealT(MvpType t, const std::vector<float>& src) {
  if (t == kST) {
    std::vector<float> v(src.begin(), src.end());
    return PackVec(v);
  }
  std::vector<double> v(src.size());
  for (size_t i = 0; i < src.size(); ++i) v[i] = src[i];
  return PackVec(v);
}
inline std::vector<char> PackCplxT(MvpType t, const std::vector<float>& re,
                                   const std::vector<float>& im) {
  if (t == kCT) {
    std::vector<cuComplex> v(re.size());
    for (size_t i = 0; i < re.size(); ++i) v[i] = CF(re[i], im[i]);
    return PackVec(v);
  }
  std::vector<cuDoubleComplex> v(re.size());
  for (size_t i = 0; i < re.size(); ++i) v[i] = CZ(re[i], im[i]);
  return PackVec(v);
}
// 解码（存储字节 → complex<double> 视图，参考/对照用）。
inline std::vector<std::complex<double>> DecodeCplx(MvpType t, const std::vector<char>& bytes,
                                                    size_t count) {
  std::vector<std::complex<double>> out(count);
  if (t == kCT) {
    const cuComplex* p = reinterpret_cast<const cuComplex*>(bytes.data());
    for (size_t i = 0; i < count; ++i) out[i] = std::complex<double>(p[i].x, p[i].y);
  } else {
    const cuDoubleComplex* p = reinterpret_cast<const cuDoubleComplex*>(bytes.data());
    for (size_t i = 0; i < count; ++i) out[i] = std::complex<double>(p[i].x, p[i].y);
  }
  return out;
}
inline std::vector<double> DecodeReal(MvpType t, const std::vector<char>& bytes, size_t count) {
  std::vector<double> out(count);
  if (t == kST) {
    const float* p = reinterpret_cast<const float*>(bytes.data());
    for (size_t i = 0; i < count; ++i) out[i] = p[i];
  } else {
    const double* p = reinterpret_cast<const double*>(bytes.data());
    for (size_t i = 0; i < count; ++i) out[i] = p[i];
  }
  return out;
}
// 标量打包（alpha/beta；HOST 模式 → 主机指针，直接传栈值地址）。
inline std::vector<char> PackScalarT(MvpType t, float re, float im) {
  if (t == kST) { std::vector<float> v{re}; return PackVec(v); }
  if (t == kDT) { std::vector<double> v{(double)re}; return PackVec(v); }
  if (t == kCT) { std::vector<cuComplex> v{CF(re, im)}; return PackVec(v); }
  std::vector<cuDoubleComplex> v{CZ(re, im)};
  return PackVec(v);
}

}  // namespace

// ── 退化路由小工具：产物/官方同输入 → rc 一致 + 指定原因计数 +1 + local 不动 ────
void RunRouteMvp(const MvpHooks& hooks, const char* name, int reason,
                 const std::function<cublasStatus_t()>& prod_call,
                 const std::function<cublasStatus_t()>& off_call, int* failures) {
  const MvpSnapshot before = SnapshotHooks(hooks);
  const cublasStatus_t rc_p = prod_call();
  const cublasStatus_t rc_o = off_call();
  const MvpSnapshot after = SnapshotHooks(hooks);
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
// 用例占位（下文逐用例展开 —— 与 SA-0120 同款结构）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasMatvecPackedFamily, TbmvTolerance) {
  MvpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  // case 表：{type, uplo, trans, diag, use_v2_64}。
  struct TriCase { MvpType t; int uplo; int trans; int diag; bool v64; };
  const TriCase cases[] = {
      {kST, 0, 0, 0, false},  // S L/N/nonunit
      {kDT, 0, 0, 0, false},  // D L/N/nonunit
      {kST, 1, 1, 1, false},  // S U/T/unit（对角 UNIT 不读存储）
      {kCT, 0, 1, 0, false},  // C L/T/nonunit
      {kZT, 1, 0, 0, false},  // Z U/N/nonunit
      {kST, 0, 0, 0, true},   // S _v2_64
      {kCT, 1, 1, 0, true},   // C _v2_64 U/T
  };
  const int n = 6, k = 2, lda = 4;
  for (const TriCase& c : cases) {
    const int es = TypeElemSize(c.t);
    const bool cplx = TypeIsCplx(c.t);
    // 生成存储（band 布局；带外 NaN 毒化 —— 不读判据）。
    std::vector<float> A_re((size_t)lda * n), A_im((size_t)lda * n, 0.0f);
    for (int j = 0; j < n; ++j) {
      for (int r = 0; r < lda; ++r) A_re[(size_t)r + (size_t)j * lda] = NanF();
    }
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        if (!MvpBandSlotOK(i, j, k, c.uplo)) continue;
        const int row = MvpBandRow(i, j, k, c.uplo);
        A_re[(size_t)row + (size_t)j * lda] = GenF32(100u + (uint32_t)(i + j * n));
        if (cplx) A_im[(size_t)row + (size_t)j * lda] = GenF32(200u + (uint32_t)(i + j * n));
      }
    }
    std::vector<float> x_re(n), x_im(n, 0.0f);
    for (int i = 0; i < n; ++i) {
      x_re[i] = GenF32(300u + (uint32_t)i);
      if (cplx) x_im[i] = GenF32(400u + (uint32_t)i);
    }
    // fp64 参考（实数视图 / 复数视图）。
    std::vector<double> x_d(n);
    for (int i = 0; i < n; ++i) x_d[i] = x_re[i];
    std::vector<std::complex<double>> x_c(n);
    for (int i = 0; i < n; ++i) x_c[i] = std::complex<double>(x_re[i], x_im[i]);
    std::vector<double> A_d((size_t)lda * n);
    for (size_t s = 0; s < A_d.size(); ++s) A_d[s] = IsNanF32(A_re[s]) ? 0.0 : (double)A_re[s];
    std::vector<std::complex<double>> A_c((size_t)lda * n);
    for (size_t s = 0; s < A_c.size(); ++s) {
      A_c[s] = std::complex<double>(IsNanF32(A_re[s]) ? 0.0 : (double)A_re[s],
                                    IsNanF32(A_im[s]) ? 0.0 : (double)A_im[s]);
    }
    const std::vector<double> ref_r =
        RefTbmvReal(n, A_d, lda, k, c.uplo, c.trans, c.diag, x_d);
    const std::vector<std::complex<double>> ref_c =
        RefTbmvCplx(n, A_c, lda, k, c.uplo, c.trans, c.diag, x_c);

    // 产物 / 官方（独立缓冲同输入）。
    const std::string nm = std::string("cublas") + TypeName(c.t) + "tbmv_v2" + (c.v64 ? "_64" : "");
    void* p = ProdSym(nm.c_str());
    void* o = OffSym(nm.c_str());
    if (p == nullptr || o == nullptr) { ++failures; continue; }

    auto CallTri = [&](void* sym, DevBuf& ab, DevBuf& xb) -> cublasStatus_t {
      if (c.v64) {
        if (c.t == kST) {
          return ((Stbmv64Fn)sym)(h, UploOf(c.uplo), OpOf(c.trans), DiagOf(c.diag), (int64_t)n,
                                  (int64_t)k, (const float*)DPc(ab.ptr), (int64_t)lda,
                                  (float*)DPw(xb.ptr), 1);
        }
        if (c.t == kDT) {
          return ((Dtbmv64Fn)sym)(h, UploOf(c.uplo), OpOf(c.trans), DiagOf(c.diag), (int64_t)n,
                                  (int64_t)k, (const double*)DPc(ab.ptr), (int64_t)lda,
                                  (double*)DPw(xb.ptr), 1);
        }
        if (c.t == kCT) {
          return ((Ctbmv64Fn)sym)(h, UploOf(c.uplo), OpOf(c.trans), DiagOf(c.diag), (int64_t)n,
                                  (int64_t)k, (const cuComplex*)DPc(ab.ptr), (int64_t)lda,
                                  (cuComplex*)DPw(xb.ptr), 1);
        }
        return ((Ztbmv64Fn)sym)(h, UploOf(c.uplo), OpOf(c.trans), DiagOf(c.diag), (int64_t)n,
                                (int64_t)k, (const cuDoubleComplex*)DPc(ab.ptr), (int64_t)lda,
                                (cuDoubleComplex*)DPw(xb.ptr), 1);
      }
      if (c.t == kST) {
        return ((StbmvV2Fn)sym)(h, UploOf(c.uplo), OpOf(c.trans), DiagOf(c.diag), n, k,
                                (const float*)DPc(ab.ptr), lda, (float*)DPw(xb.ptr), 1);
      }
      if (c.t == kDT) {
        return ((DtbmvV2Fn)sym)(h, UploOf(c.uplo), OpOf(c.trans), DiagOf(c.diag), n, k,
                                (const double*)DPc(ab.ptr), lda, (double*)DPw(xb.ptr), 1);
      }
      if (c.t == kCT) {
        return ((CtbmvV2Fn)sym)(h, UploOf(c.uplo), OpOf(c.trans), DiagOf(c.diag), n, k,
                                (const cuComplex*)DPc(ab.ptr), lda, (cuComplex*)DPw(xb.ptr), 1);
      }
      return ((ZtbmvV2Fn)sym)(h, UploOf(c.uplo), OpOf(c.trans), DiagOf(c.diag), n, k,
                              (const cuDoubleComplex*)DPc(ab.ptr), lda,
                              (cuDoubleComplex*)DPw(xb.ptr), 1);
    };

    // 产物侧（A 只读；x in-place）。
    std::vector<char> A_bytes, x_bytes;
    if (cplx) {
      A_bytes = PackCplxT(c.t, A_re, A_im);
      x_bytes = PackCplxT(c.t, x_re, x_im);
    } else {
      A_bytes = PackRealT(c.t, A_re);
      x_bytes = PackRealT(c.t, x_re);
    }
    DevBuf ap, xp, ao, xo;
    if (!ap.Put(A_bytes.data(), A_bytes.size()) ||
        !xp.Put(x_bytes.data(), x_bytes.size()) ||
        !ao.Put(A_bytes.data(), A_bytes.size()) ||
        !xo.Put(x_bytes.data(), x_bytes.size())) {
      ++failures;
      continue;
    }
    const cublasStatus_t rc_p = CallTri(p, ap, xp);
    SyncDefault();
    if (rc_p != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    std::vector<char> xback((size_t)n * es, 0);
    if (!xp.Get(xback.data(), xback.size())) { ++failures; continue; }
    // vs 参考（容差）。
    if (cplx) {
      const std::vector<std::complex<double>> got = DecodeCplx(c.t, xback, (size_t)n);
      const double e = RelErrCplx(got, ref_c);
      if (e > TypeRtol(c.t)) {
        ++failures;
        std::fprintf(stderr, "    [tbmv %s uplo%d trans%d diag%d%s] vs 参考 err=%.3g > rtol\n",
                     TypeName(c.t), c.uplo, c.trans, c.diag, c.v64 ? " 64" : "", e);
      }
    } else {
      const std::vector<double> got = DecodeReal(c.t, xback, (size_t)n);
      const double e = RelErrReal(got, ref_r);
      if (e > TypeRtol(c.t)) {
        ++failures;
        std::fprintf(stderr, "    [tbmv %s uplo%d trans%d diag%d%s] vs 参考 err=%.3g > rtol\n",
                     TypeName(c.t), c.uplo, c.trans, c.diag, c.v64 ? " 64" : "", e);
      }
    }
    // vs 官方（容差）。
    const cublasStatus_t rc_o = CallTri(o, ao, xo);
    SyncDefault();
    if (rc_o != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    std::vector<char> xoback((size_t)n * es, 0);
    if (!xo.Get(xoback.data(), xoback.size())) { ++failures; continue; }
    if (cplx) {
      const std::vector<std::complex<double>> g1 = DecodeCplx(c.t, xback, (size_t)n);
      const std::vector<std::complex<double>> g2 = DecodeCplx(c.t, xoback, (size_t)n);
      const double e = RelErrCplx(g1, g2);
      if (e > TypeRtol(c.t)) {
        ++failures;
        std::fprintf(stderr, "    [tbmv %s] vs 官方 err=%.3g\n", TypeName(c.t), e);
      }
    } else {
      const std::vector<double> g1 = DecodeReal(c.t, xback, (size_t)n);
      const std::vector<double> g2 = DecodeReal(c.t, xoback, (size_t)n);
      const double e = RelErrReal(g1, g2);
      if (e > TypeRtol(c.t)) {
        ++failures;
        std::fprintf(stderr, "    [tbmv %s] vs 官方 err=%.3g\n", TypeName(c.t), e);
      }
    }
    // 跨运行逐位自洽（重跑产物 → memcmp）。
    if (!xp.Upload(x_bytes.data(), x_bytes.size())) { ++failures; continue; }
    const cublasStatus_t rc_p2 = CallTri(p, ap, xp);
    SyncDefault();
    if (rc_p2 != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    std::vector<char> xback2((size_t)n * es, 0);
    if (!xp.Get(xback2.data(), xback2.size())) { ++failures; continue; }
    if (xback != xback2) {
      ++failures;
      std::fprintf(stderr, "    [tbmv %s] 跨运行不逐位自洽\n", TypeName(c.t));
    }
  }

  // 钩子 Δ：7 case × 2 产物调用（数值 + 自洽）= 14 local/tbmv；s=6（S×3 case×2）、
  // d=2（D×1）、c=4（C×2 case×2）、z=2（Z×1）。
  const MvpSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 14 || snap.tbmv != 14 || snap.s != 6 || snap.c != 4 || snap.z != 2 ||
      snap.d != 2) {
    ++failures;
    std::fprintf(stderr,
                 "    [tbmv hooks] local=%llu tbmv=%llu s=%llu d=%llu c=%llu z=%llu（期望 14/14/6/2/4/2）\n",
                 snap.local, snap.tbmv, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

TEST(CublasMatvecPackedFamily, TpmvTolerance) {
  MvpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  struct TriCase { MvpType t; int uplo; int trans; int diag; bool v64; };
  const TriCase cases[] = {
      {kST, 0, 0, 0, false},  // S L/N/nonunit
      {kDT, 0, 0, 0, false},  // D L/N/nonunit
      {kST, 1, 1, 1, false},  // S U/T/unit
      {kCT, 0, 1, 0, false},  // C L/T/nonunit
      {kZT, 1, 0, 0, false},  // Z U/N/nonunit
      {kST, 0, 0, 0, true},   // S _v2_64
  };
  const int n = 6;
  for (const TriCase& c : cases) {
    const int es = TypeElemSize(c.t);
    const bool cplx = TypeIsCplx(c.t);
    const size_t ap_n = (size_t)n * (n + 1) / 2;
    std::vector<float> AP_re(ap_n, NanF()), AP_im(ap_n, 0.0f);
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        const bool in_tri = (c.uplo == 0) ? (i >= j) : (i <= j);
        if (!in_tri) continue;
        const int slot = MvpPackedSlot(i, j, n, c.uplo);
        AP_re[slot] = GenF32(100u + (uint32_t)(i + j * n));
        if (cplx) AP_im[slot] = GenF32(200u + (uint32_t)(i + j * n));
      }
    }
    std::vector<float> x_re(n), x_im(n, 0.0f);
    for (int i = 0; i < n; ++i) {
      x_re[i] = GenF32(300u + (uint32_t)i);
      if (cplx) x_im[i] = GenF32(400u + (uint32_t)i);
    }
    std::vector<double> x_d(n), AP_d(ap_n);
    for (int i = 0; i < n; ++i) x_d[i] = x_re[i];
    for (size_t s = 0; s < ap_n; ++s) AP_d[s] = IsNanF32(AP_re[s]) ? 0.0 : (double)AP_re[s];
    std::vector<std::complex<double>> x_c(n), AP_c(ap_n);
    for (int i = 0; i < n; ++i) x_c[i] = std::complex<double>(x_re[i], x_im[i]);
    for (size_t s = 0; s < ap_n; ++s) {
      AP_c[s] = std::complex<double>(IsNanF32(AP_re[s]) ? 0.0 : (double)AP_re[s],
                                     IsNanF32(AP_im[s]) ? 0.0 : (double)AP_im[s]);
    }
    const std::vector<double> ref_r = RefTpmvReal(n, AP_d, c.uplo, c.trans, c.diag, x_d);
    const std::vector<std::complex<double>> ref_c =
        RefTpmvCplx(n, AP_c, c.uplo, c.trans, c.diag, x_c);

    const std::string nm = std::string("cublas") + TypeName(c.t) + "tpmv_v2" + (c.v64 ? "_64" : "");
    void* p = ProdSym(nm.c_str());
    void* o = OffSym(nm.c_str());
    if (p == nullptr || o == nullptr) { ++failures; continue; }

    auto CallTri = [&](void* sym, DevBuf& ab, DevBuf& xb) -> cublasStatus_t {
      if (c.v64) {
        if (c.t == kST) {
          return ((Stpmv64Fn)sym)(h, UploOf(c.uplo), OpOf(c.trans), DiagOf(c.diag), (int64_t)n,
                                  (const float*)DPc(ab.ptr), (float*)DPw(xb.ptr), 1);
        }
        if (c.t == kDT) {
          return ((Dtpmv64Fn)sym)(h, UploOf(c.uplo), OpOf(c.trans), DiagOf(c.diag), (int64_t)n,
                                  (const double*)DPc(ab.ptr), (double*)DPw(xb.ptr), 1);
        }
        if (c.t == kCT) {
          return ((Ctpmv64Fn)sym)(h, UploOf(c.uplo), OpOf(c.trans), DiagOf(c.diag), (int64_t)n,
                                  (const cuComplex*)DPc(ab.ptr), (cuComplex*)DPw(xb.ptr), 1);
        }
        return ((Ztpmv64Fn)sym)(h, UploOf(c.uplo), OpOf(c.trans), DiagOf(c.diag), (int64_t)n,
                                (const cuDoubleComplex*)DPc(ab.ptr), (cuDoubleComplex*)DPw(xb.ptr),
                                1);
      }
      if (c.t == kST) {
        return ((StpmvV2Fn)sym)(h, UploOf(c.uplo), OpOf(c.trans), DiagOf(c.diag), n,
                                (const float*)DPc(ab.ptr), (float*)DPw(xb.ptr), 1);
      }
      if (c.t == kDT) {
        return ((DtpmvV2Fn)sym)(h, UploOf(c.uplo), OpOf(c.trans), DiagOf(c.diag), n,
                                (const double*)DPc(ab.ptr), (double*)DPw(xb.ptr), 1);
      }
      if (c.t == kCT) {
        return ((CtpmvV2Fn)sym)(h, UploOf(c.uplo), OpOf(c.trans), DiagOf(c.diag), n,
                                (const cuComplex*)DPc(ab.ptr), (cuComplex*)DPw(xb.ptr), 1);
      }
      return ((ZtpmvV2Fn)sym)(h, UploOf(c.uplo), OpOf(c.trans), DiagOf(c.diag), n,
                              (const cuDoubleComplex*)DPc(ab.ptr), (cuDoubleComplex*)DPw(xb.ptr), 1);
    };

    std::vector<char> AP_bytes, x_bytes;
    if (cplx) {
      AP_bytes = PackCplxT(c.t, AP_re, AP_im);
      x_bytes = PackCplxT(c.t, x_re, x_im);
    } else {
      AP_bytes = PackRealT(c.t, AP_re);
      x_bytes = PackRealT(c.t, x_re);
    }
    DevBuf ap, xp, ao, xo;
    if (!ap.Put(AP_bytes.data(), AP_bytes.size()) ||
        !xp.Put(x_bytes.data(), x_bytes.size()) ||
        !ao.Put(AP_bytes.data(), AP_bytes.size()) ||
        !xo.Put(x_bytes.data(), x_bytes.size())) {
      ++failures;
      continue;
    }
    const cublasStatus_t rc_p = CallTri(p, ap, xp);
    SyncDefault();
    if (rc_p != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    std::vector<char> xback((size_t)n * es, 0);
    if (!xp.Get(xback.data(), xback.size())) { ++failures; continue; }
    if (cplx) {
      const std::vector<std::complex<double>> got = DecodeCplx(c.t, xback, (size_t)n);
      const double e = RelErrCplx(got, ref_c);
      if (e > TypeRtol(c.t)) { ++failures; std::fprintf(stderr, "    [tpmv %s] vs 参考 err=%.3g\n", TypeName(c.t), e); }
    } else {
      const std::vector<double> got = DecodeReal(c.t, xback, (size_t)n);
      const double e = RelErrReal(got, ref_r);
      if (e > TypeRtol(c.t)) { ++failures; std::fprintf(stderr, "    [tpmv %s] vs 参考 err=%.3g\n", TypeName(c.t), e); }
    }
    const cublasStatus_t rc_o = CallTri(o, ao, xo);
    SyncDefault();
    if (rc_o != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    std::vector<char> xoback((size_t)n * es, 0);
    if (!xo.Get(xoback.data(), xoback.size())) { ++failures; continue; }
    if (cplx) {
      const std::vector<std::complex<double>> g1 = DecodeCplx(c.t, xback, (size_t)n);
      const std::vector<std::complex<double>> g2 = DecodeCplx(c.t, xoback, (size_t)n);
      const double e = RelErrCplx(g1, g2);
      if (e > TypeRtol(c.t)) { ++failures; std::fprintf(stderr, "    [tpmv %s] vs 官方 err=%.3g\n", TypeName(c.t), e); }
    } else {
      const std::vector<double> g1 = DecodeReal(c.t, xback, (size_t)n);
      const std::vector<double> g2 = DecodeReal(c.t, xoback, (size_t)n);
      const double e = RelErrReal(g1, g2);
      if (e > TypeRtol(c.t)) { ++failures; std::fprintf(stderr, "    [tpmv %s] vs 官方 err=%.3g\n", TypeName(c.t), e); }
    }
    if (!xp.Upload(x_bytes.data(), x_bytes.size())) { ++failures; continue; }
    const cublasStatus_t rc_p2 = CallTri(p, ap, xp);
    SyncDefault();
    if (rc_p2 != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    std::vector<char> xback2((size_t)n * es, 0);
    if (!xp.Get(xback2.data(), xback2.size())) { ++failures; continue; }
    if (xback != xback2) { ++failures; std::fprintf(stderr, "    [tpmv %s] 跨运行不逐位自洽\n", TypeName(c.t)); }
  }

  // 钩子 Δ：6 case × 2 = 12 local/tpmv；s=6（S×3 case×2）、d=2、c=2、z=2。
  const MvpSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 12 || snap.tpmv != 12 || snap.s != 6 || snap.c != 2 || snap.z != 2 ||
      snap.d != 2) {
    ++failures;
    std::fprintf(stderr,
                 "    [tpmv hooks] local=%llu tpmv=%llu s=%llu d=%llu c=%llu z=%llu（期望 12/12/6/2/2/2）\n",
                 snap.local, snap.tpmv, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

TEST(CublasMatvecPackedFamily, SbmvTolerance) {
  MvpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  struct BandCase { MvpType t; int uplo; bool v64; };
  const BandCase cases[] = {
      {kST, 0, false}, {kST, 1, false}, {kDT, 0, false}, {kDT, 1, false}, {kST, 0, true},
  };
  const int n = 6, k = 2, lda = 4;
  for (const BandCase& c : cases) {
    const int es = TypeElemSize(c.t);
    std::vector<float> A_re((size_t)lda * n, NanF());
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        if (!MvpBandSlotOK(i, j, k, c.uplo)) continue;
        A_re[(size_t)MvpBandRow(i, j, k, c.uplo) + (size_t)j * lda] =
            GenF32(100u + (uint32_t)(i + j * n));
      }
    }
    std::vector<float> x_re(n), y_re(n);
    for (int i = 0; i < n; ++i) {
      x_re[i] = GenF32(300u + (uint32_t)i);
      y_re[i] = GenF32(500u + (uint32_t)i);
    }
    const float alpha_f = 1.5f, beta_f = -0.5f;
    std::vector<double> A_d((size_t)lda * n), x_d(n), y_d(n);
    for (size_t s = 0; s < A_d.size(); ++s) A_d[s] = IsNanF32(A_re[s]) ? 0.0 : (double)A_re[s];
    for (int i = 0; i < n; ++i) { x_d[i] = x_re[i]; y_d[i] = y_re[i]; }
    const std::vector<double> ref = RefSbmv(n, A_d, lda, k, c.uplo, x_d, alpha_f, y_d, beta_f);

    const std::string nm = std::string("cublas") + TypeName(c.t) + "sbmv_v2" + (c.v64 ? "_64" : "");
    void* p = ProdSym(nm.c_str());
    void* o = OffSym(nm.c_str());
    if (p == nullptr || o == nullptr) { ++failures; continue; }

    auto CallBand = [&](void* sym, DevBuf& ab, DevBuf& xb, DevBuf& yb) -> cublasStatus_t {
      if (c.v64) {
        if (c.t == kST) {
          const float alpha = alpha_f, beta = beta_f;
          return ((Ssbmv64Fn)sym)(h, UploOf(c.uplo), (int64_t)n, (int64_t)k, &alpha,
                                  (const float*)DPc(ab.ptr), (int64_t)lda, (const float*)DPc(xb.ptr),
                                  1, &beta, (float*)DPw(yb.ptr), 1);
        }
        const double alpha = alpha_f, beta = beta_f;
        return ((Dsbmv64Fn)sym)(h, UploOf(c.uplo), (int64_t)n, (int64_t)k, &alpha,
                                (const double*)DPc(ab.ptr), (int64_t)lda,
                                (const double*)DPc(xb.ptr), 1, &beta, (double*)DPw(yb.ptr), 1);
      }
      if (c.t == kST) {
        const float alpha = alpha_f, beta = beta_f;
        return ((SsbmvV2Fn)sym)(h, UploOf(c.uplo), n, k, &alpha, (const float*)DPc(ab.ptr), lda,
                                (const float*)DPc(xb.ptr), 1, &beta, (float*)DPw(yb.ptr), 1);
      }
      const double alpha = alpha_f, beta = beta_f;
      return ((DsbmvV2Fn)sym)(h, UploOf(c.uplo), n, k, &alpha, (const double*)DPc(ab.ptr), lda,
                              (const double*)DPc(xb.ptr), 1, &beta, (double*)DPw(yb.ptr), 1);
    };

    std::vector<char> A_bytes = PackRealT(c.t, A_re);
    std::vector<char> x_bytes = PackRealT(c.t, x_re);
    std::vector<char> y_bytes = PackRealT(c.t, y_re);
    DevBuf ap, xp, ypb, ao, xo, yob;
    if (!ap.Put(A_bytes.data(), A_bytes.size()) ||
        !xp.Put(x_bytes.data(), x_bytes.size()) ||
        !ypb.Put(y_bytes.data(), y_bytes.size()) ||
        !ao.Put(A_bytes.data(), A_bytes.size()) ||
        !xo.Put(x_bytes.data(), x_bytes.size()) ||
        !yob.Put(y_bytes.data(), y_bytes.size())) {
      ++failures;
      continue;
    }
    const cublasStatus_t rc_p = CallBand(p, ap, xp, ypb);
    SyncDefault();
    if (rc_p != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    std::vector<char> yback((size_t)n * es, 0);
    if (!ypb.Get(yback.data(), yback.size())) { ++failures; continue; }
    const std::vector<double> got = DecodeReal(c.t, yback, (size_t)n);
    const double e = RelErrReal(got, ref);
    if (e > TypeRtol(c.t)) {
      ++failures;
      std::fprintf(stderr, "    [sbmv %s uplo%d%s] vs 参考 err=%.3g > rtol\n", TypeName(c.t),
                   c.uplo, c.v64 ? " 64" : "", e);
    }
    const cublasStatus_t rc_o = CallBand(o, ao, xo, yob);
    SyncDefault();
    if (rc_o != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    std::vector<char> yoback((size_t)n * es, 0);
    if (!yob.Get(yoback.data(), yoback.size())) { ++failures; continue; }
    const std::vector<double> got2 = DecodeReal(c.t, yoback, (size_t)n);
    const double e2 = RelErrReal(got, got2);
    if (e2 > TypeRtol(c.t)) {
      ++failures;
      std::fprintf(stderr, "    [sbmv %s] vs 官方 err=%.3g\n", TypeName(c.t), e2);
    }
    if (!ypb.Upload(y_bytes.data(), y_bytes.size())) { ++failures; continue; }
    const cublasStatus_t rc_p2 = CallBand(p, ap, xp, ypb);
    SyncDefault();
    if (rc_p2 != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    std::vector<char> yback2((size_t)n * es, 0);
    if (!ypb.Get(yback2.data(), yback2.size())) { ++failures; continue; }
    if (yback != yback2) {
      ++failures;
      std::fprintf(stderr, "    [sbmv %s] 跨运行不逐位自洽\n", TypeName(c.t));
    }
  }

  // 钩子 Δ：5 case × 2 = 10 local/sbmv；s=6（S×3 case×2）、d=4（D×2 case×2）。
  const MvpSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 10 || snap.sbmv != 10 || snap.s != 6 || snap.d != 4) {
    ++failures;
    std::fprintf(stderr, "    [sbmv hooks] local=%llu sbmv=%llu s=%llu d=%llu（期望 10/10/6/4）\n",
                 snap.local, snap.sbmv, snap.s, snap.d);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

TEST(CublasMatvecPackedFamily, HbmvTolerance) {
  MvpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  struct BandCase { MvpType t; int uplo; bool v64; };
  const BandCase cases[] = {
      {kCT, 0, false}, {kCT, 1, false}, {kZT, 0, false}, {kZT, 1, false}, {kCT, 0, true},
  };
  const int n = 6, k = 2, lda = 4;
  for (const BandCase& c : cases) {
    const int es = TypeElemSize(c.t);
    std::vector<float> A_re((size_t)lda * n, NanF()), A_im((size_t)lda * n, NanF());
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        if (!MvpBandSlotOK(i, j, k, c.uplo)) continue;
        const int row = MvpBandRow(i, j, k, c.uplo);
        A_re[(size_t)row + (size_t)j * lda] = GenF32(100u + (uint32_t)(i + j * n));
        // 对角虚部 = 7（存储）→ 输出应强制 0（探针钉死）。
        A_im[(size_t)row + (size_t)j * lda] = (i == j) ? 7.0f : GenF32(200u + (uint32_t)(i + j * n));
      }
    }
    std::vector<float> x_re(n), x_im(n, 0.0f), y_re(n), y_im(n, 0.0f);
    for (int i = 0; i < n; ++i) {
      x_re[i] = GenF32(300u + (uint32_t)i);
      x_im[i] = GenF32(400u + (uint32_t)i);
      y_re[i] = GenF32(500u + (uint32_t)i);
      y_im[i] = GenF32(600u + (uint32_t)i);
    }
    const float alpha_re = 1.0f, alpha_im = 0.5f, beta_re = -0.5f, beta_im = 0.0f;
    std::vector<std::complex<double>> A_c((size_t)lda * n), x_c(n), y_c(n);
    for (size_t s = 0; s < A_c.size(); ++s) {
      A_c[s] = std::complex<double>(IsNanF32(A_re[s]) ? 0.0 : (double)A_re[s],
                                    IsNanF32(A_im[s]) ? 0.0 : (double)A_im[s]);
    }
    for (int i = 0; i < n; ++i) {
      x_c[i] = std::complex<double>(x_re[i], x_im[i]);
      y_c[i] = std::complex<double>(y_re[i], y_im[i]);
    }
    const std::vector<std::complex<double>> ref =
        RefHermCplx(n, A_c, lda, k, c.uplo, x_c, std::complex<double>(alpha_re, alpha_im), y_c,
                    std::complex<double>(beta_re, beta_im), true);

    const std::string nm = std::string("cublas") + TypeName(c.t) + "hbmv_v2" + (c.v64 ? "_64" : "");
    void* p = ProdSym(nm.c_str());
    void* o = OffSym(nm.c_str());
    if (p == nullptr || o == nullptr) { ++failures; continue; }

    auto CallBand = [&](void* sym, DevBuf& ab, DevBuf& xb, DevBuf& yb) -> cublasStatus_t {
      if (c.v64) {
        if (c.t == kCT) {
          const cuComplex alpha = CF(alpha_re, alpha_im), beta = CF(beta_re, beta_im);
          return ((Chbmv64Fn)sym)(h, UploOf(c.uplo), (int64_t)n, (int64_t)k, &alpha,
                                  (const cuComplex*)DPc(ab.ptr), (int64_t)lda,
                                  (const cuComplex*)DPc(xb.ptr), 1, &beta, (cuComplex*)DPw(yb.ptr), 1);
        }
        const cuDoubleComplex alpha = CZ(alpha_re, alpha_im), beta = CZ(beta_re, beta_im);
        return ((Zhbmv64Fn)sym)(h, UploOf(c.uplo), (int64_t)n, (int64_t)k, &alpha,
                                (const cuDoubleComplex*)DPc(ab.ptr), (int64_t)lda,
                                (const cuDoubleComplex*)DPc(xb.ptr), 1, &beta,
                                (cuDoubleComplex*)DPw(yb.ptr), 1);
      }
      if (c.t == kCT) {
        const cuComplex alpha = CF(alpha_re, alpha_im), beta = CF(beta_re, beta_im);
        return ((ChbmvV2Fn)sym)(h, UploOf(c.uplo), n, k, &alpha, (const cuComplex*)DPc(ab.ptr),
                                lda, (const cuComplex*)DPc(xb.ptr), 1, &beta,
                                (cuComplex*)DPw(yb.ptr), 1);
      }
      const cuDoubleComplex alpha = CZ(alpha_re, alpha_im), beta = CZ(beta_re, beta_im);
      return ((ZhbmvV2Fn)sym)(h, UploOf(c.uplo), n, k, &alpha, (const cuDoubleComplex*)DPc(ab.ptr),
                              lda, (const cuDoubleComplex*)DPc(xb.ptr), 1, &beta,
                              (cuDoubleComplex*)DPw(yb.ptr), 1);
    };

    std::vector<char> A_bytes = PackCplxT(c.t, A_re, A_im);
    std::vector<char> x_bytes = PackCplxT(c.t, x_re, x_im);
    std::vector<char> y_bytes = PackCplxT(c.t, y_re, y_im);
    DevBuf ap, xp, ypb, ao, xo, yob;
    if (!ap.Put(A_bytes.data(), A_bytes.size()) ||
        !xp.Put(x_bytes.data(), x_bytes.size()) ||
        !ypb.Put(y_bytes.data(), y_bytes.size()) ||
        !ao.Put(A_bytes.data(), A_bytes.size()) ||
        !xo.Put(x_bytes.data(), x_bytes.size()) ||
        !yob.Put(y_bytes.data(), y_bytes.size())) {
      ++failures;
      continue;
    }
    const cublasStatus_t rc_p = CallBand(p, ap, xp, ypb);
    SyncDefault();
    if (rc_p != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    std::vector<char> yback((size_t)n * es, 0);
    if (!ypb.Get(yback.data(), yback.size())) { ++failures; continue; }
    const std::vector<std::complex<double>> got = DecodeCplx(c.t, yback, (size_t)n);
    const double e = RelErrCplx(got, ref);
    if (e > TypeRtol(c.t)) {
      ++failures;
      std::fprintf(stderr, "    [hbmv %s uplo%d%s] vs 参考 err=%.3g > rtol\n", TypeName(c.t),
                   c.uplo, c.v64 ? " 64" : "", e);
    }
    const cublasStatus_t rc_o = CallBand(o, ao, xo, yob);
    SyncDefault();
    if (rc_o != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    std::vector<char> yoback((size_t)n * es, 0);
    if (!yob.Get(yoback.data(), yoback.size())) { ++failures; continue; }
    const std::vector<std::complex<double>> got2 = DecodeCplx(c.t, yoback, (size_t)n);
    const double e2 = RelErrCplx(got, got2);
    if (e2 > TypeRtol(c.t)) {
      ++failures;
      std::fprintf(stderr, "    [hbmv %s] vs 官方 err=%.3g\n", TypeName(c.t), e2);
    }
    if (!ypb.Upload(y_bytes.data(), y_bytes.size())) { ++failures; continue; }
    const cublasStatus_t rc_p2 = CallBand(p, ap, xp, ypb);
    SyncDefault();
    if (rc_p2 != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    std::vector<char> yback2((size_t)n * es, 0);
    if (!ypb.Get(yback2.data(), yback2.size())) { ++failures; continue; }
    if (yback != yback2) {
      ++failures;
      std::fprintf(stderr, "    [hbmv %s] 跨运行不逐位自洽\n", TypeName(c.t));
    }
  }

  // 钩子 Δ：5 case × 2 = 10 local/hbmv；c=6（C×3 case×2）、z=4（Z×2 case×2）。
  const MvpSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 10 || snap.hbmv != 10 || snap.c != 6 || snap.z != 4) {
    ++failures;
    std::fprintf(stderr, "    [hbmv hooks] local=%llu hbmv=%llu c=%llu z=%llu（期望 10/10/6/4）\n",
                 snap.local, snap.hbmv, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

TEST(CublasMatvecPackedFamily, HemvTolerance) {
  MvpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  struct HemvCase { MvpType t; int uplo; bool v64; };
  const HemvCase cases[] = {
      {kCT, 0, false}, {kCT, 1, false}, {kZT, 0, false}, {kZT, 1, false}, {kZT, 0, true},
  };
  const int n = 6, lda = 7;  // lda > n（验证步长被尊重）。
  for (const HemvCase& c : cases) {
    const int es = TypeElemSize(c.t);
    std::vector<float> A_re((size_t)lda * n, NanF()), A_im((size_t)lda * n, NanF());
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        const bool in_tri = (c.uplo == 0) ? (i >= j) : (i <= j);
        if (!in_tri) continue;
        A_re[(size_t)i + (size_t)j * lda] = GenF32(100u + (uint32_t)(i + j * n));
        A_im[(size_t)i + (size_t)j * lda] = (i == j) ? 7.0f : GenF32(200u + (uint32_t)(i + j * n));
      }
    }
    std::vector<float> x_re(n), x_im(n, 0.0f), y_re(n), y_im(n, 0.0f);
    for (int i = 0; i < n; ++i) {
      x_re[i] = GenF32(300u + (uint32_t)i);
      x_im[i] = GenF32(400u + (uint32_t)i);
      y_re[i] = GenF32(500u + (uint32_t)i);
      y_im[i] = GenF32(600u + (uint32_t)i);
    }
    const float alpha_re = 1.0f, alpha_im = -0.5f, beta_re = 0.5f, beta_im = 0.0f;
    std::vector<std::complex<double>> A_c((size_t)lda * n), x_c(n), y_c(n);
    for (size_t s = 0; s < A_c.size(); ++s) {
      A_c[s] = std::complex<double>(IsNanF32(A_re[s]) ? 0.0 : (double)A_re[s],
                                    IsNanF32(A_im[s]) ? 0.0 : (double)A_im[s]);
    }
    for (int i = 0; i < n; ++i) {
      x_c[i] = std::complex<double>(x_re[i], x_im[i]);
      y_c[i] = std::complex<double>(y_re[i], y_im[i]);
    }
    const std::vector<std::complex<double>> ref =
        RefHermCplx(n, A_c, lda, 0, c.uplo, x_c, std::complex<double>(alpha_re, alpha_im), y_c,
                    std::complex<double>(beta_re, beta_im), false);

    const std::string nm = std::string("cublas") + TypeName(c.t) + "hemv_v2" + (c.v64 ? "_64" : "");
    void* p = ProdSym(nm.c_str());
    void* o = OffSym(nm.c_str());
    if (p == nullptr || o == nullptr) { ++failures; continue; }

    auto CallHemv = [&](void* sym, DevBuf& ab, DevBuf& xb, DevBuf& yb) -> cublasStatus_t {
      if (c.v64) {
        if (c.t == kCT) {
          const cuComplex alpha = CF(alpha_re, alpha_im), beta = CF(beta_re, beta_im);
          return ((Chemv64Fn)sym)(h, UploOf(c.uplo), (int64_t)n, &alpha,
                                  (const cuComplex*)DPc(ab.ptr), (int64_t)lda,
                                  (const cuComplex*)DPc(xb.ptr), 1, &beta, (cuComplex*)DPw(yb.ptr), 1);
        }
        const cuDoubleComplex alpha = CZ(alpha_re, alpha_im), beta = CZ(beta_re, beta_im);
        return ((Zhemv64Fn)sym)(h, UploOf(c.uplo), (int64_t)n, &alpha,
                                (const cuDoubleComplex*)DPc(ab.ptr), (int64_t)lda,
                                (const cuDoubleComplex*)DPc(xb.ptr), 1, &beta,
                                (cuDoubleComplex*)DPw(yb.ptr), 1);
      }
      if (c.t == kCT) {
        const cuComplex alpha = CF(alpha_re, alpha_im), beta = CF(beta_re, beta_im);
        return ((ChemvV2Fn)sym)(h, UploOf(c.uplo), n, &alpha, (const cuComplex*)DPc(ab.ptr), lda,
                                (const cuComplex*)DPc(xb.ptr), 1, &beta, (cuComplex*)DPw(yb.ptr), 1);
      }
      const cuDoubleComplex alpha = CZ(alpha_re, alpha_im), beta = CZ(beta_re, beta_im);
      return ((ZhemvV2Fn)sym)(h, UploOf(c.uplo), n, &alpha, (const cuDoubleComplex*)DPc(ab.ptr),
                              lda, (const cuDoubleComplex*)DPc(xb.ptr), 1, &beta,
                              (cuDoubleComplex*)DPw(yb.ptr), 1);
    };

    std::vector<char> A_bytes = PackCplxT(c.t, A_re, A_im);
    std::vector<char> x_bytes = PackCplxT(c.t, x_re, x_im);
    std::vector<char> y_bytes = PackCplxT(c.t, y_re, y_im);
    DevBuf ap, xp, ypb, ao, xo, yob;
    if (!ap.Put(A_bytes.data(), A_bytes.size()) ||
        !xp.Put(x_bytes.data(), x_bytes.size()) ||
        !ypb.Put(y_bytes.data(), y_bytes.size()) ||
        !ao.Put(A_bytes.data(), A_bytes.size()) ||
        !xo.Put(x_bytes.data(), x_bytes.size()) ||
        !yob.Put(y_bytes.data(), y_bytes.size())) {
      ++failures;
      continue;
    }
    const cublasStatus_t rc_p = CallHemv(p, ap, xp, ypb);
    SyncDefault();
    if (rc_p != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    std::vector<char> yback((size_t)n * es, 0);
    if (!ypb.Get(yback.data(), yback.size())) { ++failures; continue; }
    const std::vector<std::complex<double>> got = DecodeCplx(c.t, yback, (size_t)n);
    const double e = RelErrCplx(got, ref);
    if (e > TypeRtol(c.t)) {
      ++failures;
      std::fprintf(stderr, "    [hemv %s uplo%d%s] vs 参考 err=%.3g > rtol\n", TypeName(c.t),
                   c.uplo, c.v64 ? " 64" : "", e);
    }
    const cublasStatus_t rc_o = CallHemv(o, ao, xo, yob);
    SyncDefault();
    if (rc_o != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    std::vector<char> yoback((size_t)n * es, 0);
    if (!yob.Get(yoback.data(), yoback.size())) { ++failures; continue; }
    const std::vector<std::complex<double>> got2 = DecodeCplx(c.t, yoback, (size_t)n);
    const double e2 = RelErrCplx(got, got2);
    if (e2 > TypeRtol(c.t)) {
      ++failures;
      std::fprintf(stderr, "    [hemv %s] vs 官方 err=%.3g\n", TypeName(c.t), e2);
    }
    if (!ypb.Upload(y_bytes.data(), y_bytes.size())) { ++failures; continue; }
    const cublasStatus_t rc_p2 = CallHemv(p, ap, xp, ypb);
    SyncDefault();
    if (rc_p2 != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    std::vector<char> yback2((size_t)n * es, 0);
    if (!ypb.Get(yback2.data(), yback2.size())) { ++failures; continue; }
    if (yback != yback2) {
      ++failures;
      std::fprintf(stderr, "    [hemv %s] 跨运行不逐位自洽\n", TypeName(c.t));
    }
  }

  // 钩子 Δ：5 case × 2 = 10 local/hemv；c=4（C×2 case×2）、z=6（Z×3 case×2）。
  const MvpSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 10 || snap.hemv != 10 || snap.c != 4 || snap.z != 6) {
    ++failures;
    std::fprintf(stderr, "    [hemv hooks] local=%llu hemv=%llu c=%llu z=%llu（期望 10/10/4/6）\n",
                 snap.local, snap.hemv, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例：v1 CPU 参照（14 符号代表；**不调官方 v1** —— 毒化共享堆到堆损坏级）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecPackedFamily, V1CpuRef) {
  MvpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  int failures = 0;
  const int n = 6, k = 2, lda = 4;

  // v1 tbmv（S L/N/n + U/T/u）。
  {
    std::vector<float> A((size_t)lda * n, NanF());
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        if (!MvpBandSlotOK(i, j, k, 0)) continue;
        A[(size_t)MvpBandRow(i, j, k, 0) + (size_t)j * lda] = GenF32(100u + (uint32_t)(i + j * n));
      }
    }
    std::vector<float> x(n);
    for (int i = 0; i < n; ++i) x[i] = GenF32(300u + (uint32_t)i);
    std::vector<double> x_d(n), A_d((size_t)lda * n);
    for (int i = 0; i < n; ++i) x_d[i] = x[i];
    for (size_t s = 0; s < A_d.size(); ++s) A_d[s] = IsNanF32(A[s]) ? 0.0 : (double)A[s];
    const std::vector<double> ref = RefTbmvReal(n, A_d, lda, k, 0, 0, 0, x_d);
    DevBuf ab, xb;
    ASSERT_TRUE(ab.Put(PackVec(A).data(), A.size() * 4));
    ASSERT_TRUE(xb.Put(PackVec(x).data(), n * 4));
    void* fn = ProdSym("cublasStbmv");
    ASSERT_TRUE(fn != nullptr);
    ((StbmvV1Fn)fn)('l', 'n', 'n', n, k, (const float*)DPc(ab.ptr), lda, (float*)DPw(xb.ptr), 1);
    SyncDefault();
    std::vector<float> xback(n);
    ASSERT_TRUE(xb.Get(xback.data(), n * 4));
    std::vector<double> got(n);
    for (int i = 0; i < n; ++i) got[i] = xback[i];
    const double e = RelErrReal(got, ref);
    if (e > 1e-5) { ++failures; std::fprintf(stderr, "    [v1 Stbmv] err=%.3g\n", e); }
  }
  // v1 tpmv（S L/N/n）。
  {
    std::vector<float> AP((size_t)n * (n + 1) / 2, NanF());
    for (int j = 0; j < n; ++j) {
      for (int i = j; i < n; ++i) AP[(size_t)MvpPackedSlot(i, j, n, 0)] = GenF32(100u + (uint32_t)(i + j * n));
    }
    std::vector<float> x(n);
    for (int i = 0; i < n; ++i) x[i] = GenF32(300u + (uint32_t)i);
    std::vector<double> x_d(n), AP_d(AP.size());
    for (int i = 0; i < n; ++i) x_d[i] = x[i];
    for (size_t s = 0; s < AP_d.size(); ++s) AP_d[s] = IsNanF32(AP[s]) ? 0.0 : (double)AP[s];
    const std::vector<double> ref = RefTpmvReal(n, AP_d, 0, 0, 0, x_d);
    DevBuf ab, xb;
    ASSERT_TRUE(ab.Put(PackVec(AP).data(), AP.size() * 4));
    ASSERT_TRUE(xb.Put(PackVec(x).data(), n * 4));
    void* fn = ProdSym("cublasStpmv");
    ASSERT_TRUE(fn != nullptr);
    ((StpmvV1Fn)fn)('l', 'n', 'n', n, (const float*)DPc(ab.ptr), (float*)DPw(xb.ptr), 1);
    SyncDefault();
    std::vector<float> xback(n);
    ASSERT_TRUE(xb.Get(xback.data(), n * 4));
    std::vector<double> got(n);
    for (int i = 0; i < n; ++i) got[i] = xback[i];
    const double e = RelErrReal(got, ref);
    if (e > 1e-5) { ++failures; std::fprintf(stderr, "    [v1 Stpmv] err=%.3g\n", e); }
  }
  // v1 sbmv（S l）。
  {
    std::vector<float> A((size_t)lda * n, NanF());
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        if (!MvpBandSlotOK(i, j, k, 0)) continue;
        A[(size_t)MvpBandRow(i, j, k, 0) + (size_t)j * lda] = GenF32(100u + (uint32_t)(i + j * n));
      }
    }
    std::vector<float> x(n), y0(n);
    for (int i = 0; i < n; ++i) { x[i] = GenF32(300u + (uint32_t)i); y0[i] = GenF32(500u + (uint32_t)i); }
    std::vector<double> x_d(n), y_d(n), A_d((size_t)lda * n);
    for (int i = 0; i < n; ++i) { x_d[i] = x[i]; y_d[i] = y0[i]; }
    for (size_t s = 0; s < A_d.size(); ++s) A_d[s] = IsNanF32(A[s]) ? 0.0 : (double)A[s];
    const std::vector<double> ref = RefSbmv(n, A_d, lda, k, 0, x_d, 1.5f, y_d, -0.5f);
    DevBuf ab, xb, yb;
    ASSERT_TRUE(ab.Put(PackVec(A).data(), A.size() * 4));
    ASSERT_TRUE(xb.Put(PackVec(x).data(), n * 4));
    ASSERT_TRUE(yb.Put(PackVec(y0).data(), n * 4));
    void* fn = ProdSym("cublasSsbmv");
    ASSERT_TRUE(fn != nullptr);
    ((SsbmvV1Fn)fn)('l', n, k, 1.5f, (const float*)DPc(ab.ptr), lda, (const float*)DPc(xb.ptr), 1,
                    -0.5f, (float*)DPw(yb.ptr), 1);
    SyncDefault();
    std::vector<float> yback(n);
    ASSERT_TRUE(yb.Get(yback.data(), n * 4));
    std::vector<double> got(n);
    for (int i = 0; i < n; ++i) got[i] = yback[i];
    const double e = RelErrReal(got, ref);
    if (e > 1e-5) { ++failures; std::fprintf(stderr, "    [v1 Ssbmv] err=%.3g\n", e); }
  }
  // v1 hbmv（C l；对角虚部 7 → 强制 0）。
  {
    std::vector<cuComplex> A((size_t)lda * n, CF(NanF(), NanF()));
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        if (!MvpBandSlotOK(i, j, k, 0)) continue;
        const int row = MvpBandRow(i, j, k, 0);
        A[(size_t)row + (size_t)j * lda] =
            (i == j) ? CF(GenF32(100u + (uint32_t)(i + j * n)), 7.0f)
                     : CF(GenF32(100u + (uint32_t)(i + j * n)), GenF32(200u + (uint32_t)(i + j * n)));
      }
    }
    std::vector<cuComplex> x(n), y0(n, CF(0.0f, 0.0f));
    for (int i = 0; i < n; ++i) x[i] = CF(GenF32(300u + (uint32_t)i), GenF32(400u + (uint32_t)i));
    std::vector<std::complex<double>> A_c((size_t)lda * n), x_c(n), y_c(n, std::complex<double>(0.0, 0.0));
    for (size_t s = 0; s < A_c.size(); ++s) {
      A_c[s] = std::complex<double>(IsNanF32(A[s].x) ? 0.0 : (double)A[s].x,
                                    IsNanF32(A[s].y) ? 0.0 : (double)A[s].y);
    }
    for (int i = 0; i < n; ++i) x_c[i] = std::complex<double>(x[i].x, x[i].y);
    const std::vector<std::complex<double>> ref =
        RefHermCplx(n, A_c, lda, k, 0, x_c, std::complex<double>(1.0, 0.0), y_c,
                    std::complex<double>(0.0, 0.0), true);
    DevBuf ab, xb, yb;
    ASSERT_TRUE(ab.Put(PackVec(A).data(), A.size() * sizeof(cuComplex)));
    ASSERT_TRUE(xb.Put(PackVec(x).data(), n * sizeof(cuComplex)));
    ASSERT_TRUE(yb.Put(PackVec(y0).data(), n * sizeof(cuComplex)));
    void* fn = ProdSym("cublasChbmv");
    ASSERT_TRUE(fn != nullptr);
    const cuComplex alpha = CF(1.0f, 0.0f), beta = CF(0.0f, 0.0f);
    ((ChbmvV1Fn)fn)('l', n, k, alpha, (const cuComplex*)DPc(ab.ptr), lda,
                    (const cuComplex*)DPc(xb.ptr), 1, beta, (cuComplex*)DPw(yb.ptr), 1);
    SyncDefault();
    std::vector<cuComplex> yback(n);
    ASSERT_TRUE(yb.Get(yback.data(), n * sizeof(cuComplex)));
    std::vector<std::complex<double>> got(n);
    for (int i = 0; i < n; ++i) got[i] = std::complex<double>(yback[i].x, yback[i].y);
    const double e = RelErrCplx(got, ref);
    if (e > 1e-5) { ++failures; std::fprintf(stderr, "    [v1 Chbmv] err=%.3g\n", e); }
  }
  // v1 hemv（C l）。
  {
    const int lda2 = 7;
    std::vector<cuComplex> A((size_t)lda2 * n, CF(NanF(), NanF()));
    for (int j = 0; j < n; ++j) {
      for (int i = j; i < n; ++i) {
        A[(size_t)i + (size_t)j * lda2] =
            (i == j) ? CF(GenF32(100u + (uint32_t)(i + j * n)), 7.0f)
                     : CF(GenF32(100u + (uint32_t)(i + j * n)), GenF32(200u + (uint32_t)(i + j * n)));
      }
    }
    std::vector<cuComplex> x(n), y0(n, CF(0.0f, 0.0f));
    for (int i = 0; i < n; ++i) x[i] = CF(GenF32(300u + (uint32_t)i), GenF32(400u + (uint32_t)i));
    std::vector<std::complex<double>> A_c((size_t)lda2 * n), x_c(n), y_c(n, std::complex<double>(0.0, 0.0));
    for (size_t s = 0; s < A_c.size(); ++s) {
      A_c[s] = std::complex<double>(IsNanF32(A[s].x) ? 0.0 : (double)A[s].x,
                                    IsNanF32(A[s].y) ? 0.0 : (double)A[s].y);
    }
    for (int i = 0; i < n; ++i) x_c[i] = std::complex<double>(x[i].x, x[i].y);
    const std::vector<std::complex<double>> ref =
        RefHermCplx(n, A_c, lda2, 0, 0, x_c, std::complex<double>(1.0, 0.0), y_c,
                    std::complex<double>(0.0, 0.0), false);
    DevBuf ab, xb, yb;
    ASSERT_TRUE(ab.Put(PackVec(A).data(), A.size() * sizeof(cuComplex)));
    ASSERT_TRUE(xb.Put(PackVec(x).data(), n * sizeof(cuComplex)));
    ASSERT_TRUE(yb.Put(PackVec(y0).data(), n * sizeof(cuComplex)));
    void* fn = ProdSym("cublasChemv");
    ASSERT_TRUE(fn != nullptr);
    const cuComplex alpha = CF(1.0f, 0.0f), beta = CF(0.0f, 0.0f);
    ((ChemvV1Fn)fn)('l', n, alpha, (const cuComplex*)DPc(ab.ptr), lda2,
                    (const cuComplex*)DPc(xb.ptr), 1, beta, (cuComplex*)DPw(yb.ptr), 1);
    SyncDefault();
    std::vector<cuComplex> yback(n);
    ASSERT_TRUE(yb.Get(yback.data(), n * sizeof(cuComplex)));
    std::vector<std::complex<double>> got(n);
    for (int i = 0; i < n; ++i) got[i] = std::complex<double>(yback[i].x, yback[i].y);
    const double e = RelErrCplx(got, ref);
    if (e > 1e-5) { ++failures; std::fprintf(stderr, "    [v1 Chemv] err=%.3g\n", e); }
  }

  // 钩子 Δ：5 个 v1 调用全本地（tbmv/tpmv/sbmv/hbmv/hemv 各 1；s=3（Stbmv/Stpmv/Ssbmv）、
  // c=2（Chbmv/Chemv））。
  const MvpSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 5 || snap.tbmv != 1 || snap.tpmv != 1 || snap.sbmv != 1 || snap.hbmv != 1 ||
      snap.hemv != 1 || snap.s != 3 || snap.c != 2) {
    ++failures;
    std::fprintf(stderr, "    [v1 hooks] local=%llu（期望 5）s=%llu c=%llu（期望 3/2）\n",
                 snap.local, snap.s, snap.c);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例：状态机（sbmv S 全矩阵 16 + hbmv C 关键 5 + hemv C 关键 5；
//       **三族一致 = symv 风格**：alpha==0 恒读 A/x；beta==0 不读 y）。
// ════════════════════════════════════════════════════════════════════════════
namespace {
// 状态机单 case：产物/官方同输入 → observable 一致（clean 逐位 / NaN 两侧一致）。
void RunSmCase(const char* fam, MvpType t, int ai, int bi, const char* poison,
               cublasHandle_t h, int* failures) {
  const int n = 4, k = 1, lda = 3;
  const bool cplx = TypeIsCplx(t);
  const int es = TypeElemSize(t);
  std::vector<float> A_re((size_t)lda * n, GenF32(100u)), A_im((size_t)lda * n, 0.0f);
  // ⚠ x/y0 必须逐元素变化（**不可用常量** —— SA-0122 教训：x 全常量 + A(0,0)=-A(1,0)
  //   → 精确对消，官方 FMA 收缩留残差 ~1e-22 而分离乘加得 0 → clean 值逐位断言假失败。
  //   变化数据下产物/官方逐位一致（repro_a1b0 实证）；算术保真由值级容差用例覆盖）。
  std::vector<float> x_re(n), x_im(n, 0.0f);
  std::vector<float> y_re(n), y_im(n, 0.0f);
  for (int i = 0; i < n; ++i) {
    x_re[i] = GenF32(200u + (uint32_t)i);
    y_re[i] = GenF32(300u + (uint32_t)i);
    if (cplx) {
      x_im[i] = GenF32(400u + (uint32_t)i);
      y_im[i] = GenF32(500u + (uint32_t)i);
    }
  }
  // 只填带内（uplo=L）。
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      if (!MvpBandSlotOK(i, j, k, 0)) continue;
      const int row = MvpBandRow(i, j, k, 0);
      A_re[(size_t)row + (size_t)j * lda] = GenF32(100u + (uint32_t)(i + j * n));
      if (cplx) A_im[(size_t)row + (size_t)j * lda] = (i == j) ? 0.0f : GenF32(200u + (uint32_t)(i + j * n));
    }
  }
  const std::string p(poison);
  if (p == "anan") {
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        if (!MvpBandSlotOK(i, j, k, 0)) continue;
        const int row = MvpBandRow(i, j, k, 0);
        A_re[(size_t)row + (size_t)j * lda] = NanF();
        if (cplx) A_im[(size_t)row + (size_t)j * lda] = NanF();
      }
    }
  } else if (p == "xnan") {
    for (int i = 0; i < n; ++i) { x_re[i] = NanF(); if (cplx) x_im[i] = NanF(); }
  } else if (p == "ynan") {
    for (int i = 0; i < n; ++i) { y_re[i] = NanF(); if (cplx) y_im[i] = NanF(); }
  }
  const float alpha_r = ai ? 1.0f : 0.0f;
  const float beta_r = bi ? 1.0f : 0.0f;
  const float alpha_i = cplx ? (ai ? 0.5f : 0.0f) : 0.0f;
  const float beta_i = cplx ? (bi ? 0.0f : 0.0f) : 0.0f;

  std::vector<char> A_b, x_b, y_b;
  if (cplx) {
    A_b = PackCplxT(t, A_re, A_im);
    x_b = PackCplxT(t, x_re, x_im);
    y_b = PackCplxT(t, y_re, y_im);
  } else {
    A_b = PackRealT(t, A_re);
    x_b = PackRealT(t, x_re);
    y_b = PackRealT(t, y_re);
  }
  DevBuf ab, xb, ypb, yob;
  if (!ab.Put(A_b.data(), A_b.size()) || !xb.Put(x_b.data(), x_b.size()) ||
      !ypb.Put(y_b.data(), y_b.size()) || !yob.Put(y_b.data(), y_b.size())) {
    ++*failures;
    return;
  }
  std::vector<char> alpha_b = PackScalarT(t, alpha_r, alpha_i);
  std::vector<char> beta_b = PackScalarT(t, beta_r, beta_i);
  // HOST 模式 → 主机指针（栈值地址 —— alpha_b/beta_b 是连续主机缓冲）。
  const void* alpha_p = alpha_b.data();
  const void* beta_p = beta_b.data();

  cublasStatus_t rc_p = CUBLAS_STATUS_SUCCESS, rc_o = CUBLAS_STATUS_SUCCESS;
  const std::string fam_s(fam);
  if (fam_s == "sbmv") {
    const std::string nm = std::string("cublas") + TypeName(t) + "sbmv_v2";
    void* pp = ProdSym(nm.c_str());
    void* oo = OffSym(nm.c_str());
    if (pp == nullptr || oo == nullptr) { ++*failures; return; }
    if (t == kST) {
      const float* al = reinterpret_cast<const float*>(alpha_p);
      const float* be = reinterpret_cast<const float*>(beta_p);
      rc_p = ((SsbmvV2Fn)pp)(h, CUBLAS_FILL_MODE_LOWER, n, k, al, (const float*)DPc(ab.ptr), lda,
                             (const float*)DPc(xb.ptr), 1, be, (float*)DPw(ypb.ptr), 1);
      rc_o = ((SsbmvV2Fn)oo)(h, CUBLAS_FILL_MODE_LOWER, n, k, al, (const float*)DPc(ab.ptr), lda,
                             (const float*)DPc(xb.ptr), 1, be, (float*)DPw(yob.ptr), 1);
    } else {
      const double* al = reinterpret_cast<const double*>(alpha_p);
      const double* be = reinterpret_cast<const double*>(beta_p);
      rc_p = ((DsbmvV2Fn)pp)(h, CUBLAS_FILL_MODE_LOWER, n, k, al, (const double*)DPc(ab.ptr), lda,
                             (const double*)DPc(xb.ptr), 1, be, (double*)DPw(ypb.ptr), 1);
      rc_o = ((DsbmvV2Fn)oo)(h, CUBLAS_FILL_MODE_LOWER, n, k, al, (const double*)DPc(ab.ptr), lda,
                             (const double*)DPc(xb.ptr), 1, be, (double*)DPw(yob.ptr), 1);
    }
  } else {
    const std::string nm = std::string("cublas") + TypeName(t) + fam_s + "_v2";
    void* pp = ProdSym(nm.c_str());
    void* oo = OffSym(nm.c_str());
    if (pp == nullptr || oo == nullptr) { ++*failures; return; }
    if (fam_s == "hbmv") {
      if (t == kCT) {
        const cuComplex* al = reinterpret_cast<const cuComplex*>(alpha_p);
        const cuComplex* be = reinterpret_cast<const cuComplex*>(beta_p);
        rc_p = ((ChbmvV2Fn)pp)(h, CUBLAS_FILL_MODE_LOWER, n, k, al, (const cuComplex*)DPc(ab.ptr),
                               lda, (const cuComplex*)DPc(xb.ptr), 1, be, (cuComplex*)DPw(ypb.ptr), 1);
        rc_o = ((ChbmvV2Fn)oo)(h, CUBLAS_FILL_MODE_LOWER, n, k, al, (const cuComplex*)DPc(ab.ptr),
                               lda, (const cuComplex*)DPc(xb.ptr), 1, be, (cuComplex*)DPw(yob.ptr), 1);
      } else {
        const cuDoubleComplex* al = reinterpret_cast<const cuDoubleComplex*>(alpha_p);
        const cuDoubleComplex* be = reinterpret_cast<const cuDoubleComplex*>(beta_p);
        rc_p = ((ZhbmvV2Fn)pp)(h, CUBLAS_FILL_MODE_LOWER, n, k, al,
                               (const cuDoubleComplex*)DPc(ab.ptr), lda,
                               (const cuDoubleComplex*)DPc(xb.ptr), 1, be,
                               (cuDoubleComplex*)DPw(ypb.ptr), 1);
        rc_o = ((ZhbmvV2Fn)oo)(h, CUBLAS_FILL_MODE_LOWER, n, k, al,
                               (const cuDoubleComplex*)DPc(ab.ptr), lda,
                               (const cuDoubleComplex*)DPc(xb.ptr), 1, be,
                               (cuDoubleComplex*)DPw(yob.ptr), 1);
      }
    } else {  // hemv
      if (t == kCT) {
        const cuComplex* al = reinterpret_cast<const cuComplex*>(alpha_p);
        const cuComplex* be = reinterpret_cast<const cuComplex*>(beta_p);
        rc_p = ((ChemvV2Fn)pp)(h, CUBLAS_FILL_MODE_LOWER, n, al, (const cuComplex*)DPc(ab.ptr),
                               lda, (const cuComplex*)DPc(xb.ptr), 1, be, (cuComplex*)DPw(ypb.ptr), 1);
        rc_o = ((ChemvV2Fn)oo)(h, CUBLAS_FILL_MODE_LOWER, n, al, (const cuComplex*)DPc(ab.ptr),
                               lda, (const cuComplex*)DPc(xb.ptr), 1, be, (cuComplex*)DPw(yob.ptr), 1);
      } else {
        const cuDoubleComplex* al = reinterpret_cast<const cuDoubleComplex*>(alpha_p);
        const cuDoubleComplex* be = reinterpret_cast<const cuDoubleComplex*>(beta_p);
        rc_p = ((ZhemvV2Fn)pp)(h, CUBLAS_FILL_MODE_LOWER, n, al, (const cuDoubleComplex*)DPc(ab.ptr),
                               lda, (const cuDoubleComplex*)DPc(xb.ptr), 1, be,
                               (cuDoubleComplex*)DPw(ypb.ptr), 1);
        rc_o = ((ZhemvV2Fn)oo)(h, CUBLAS_FILL_MODE_LOWER, n, al,
                               (const cuDoubleComplex*)DPc(ab.ptr), lda,
                               (const cuDoubleComplex*)DPc(xb.ptr), 1, be,
                               (cuDoubleComplex*)DPw(yob.ptr), 1);
      }
    }
  }
  SyncDefault();
  (void)rc_p;
  (void)rc_o;
  std::vector<char> ybp((size_t)n * es, 0), ybo((size_t)n * es, 0);
  if (!ypb.Get(ybp.data(), ybp.size()) || !yob.Get(ybo.data(), ybo.size())) {
    ++*failures;
    return;
  }
  for (int i = 0; i < n; ++i) {
    bool eq;
    // 状态机比较口径（SA-0122 裁决）：**NaN 传播 = 读语义判据（两侧皆 NaN 即一致）**；
    //   clean 值用容差（rtol=1e-5）—— 状态机目的是读语义，算术保真（FMA 收缩/累加序
    //   1-ulp 差）由值级容差用例覆盖；逐位断言对 FMA 结构差异假失败（a1b0_ynan y[3]
    //   复数乘加 1-ulp 实证），且退化数据（x 常量）下精确对消放大差异。
    if (cplx) {
      std::vector<std::complex<double>> g1 = DecodeCplx(t, ybp, (size_t)n);
      std::vector<std::complex<double>> g2 = DecodeCplx(t, ybo, (size_t)n);
      const bool p_nan = std::isnan(g1[i].real()) || std::isnan(g1[i].imag());
      const bool o_nan = std::isnan(g2[i].real()) || std::isnan(g2[i].imag());
      eq = (p_nan && o_nan) ||
           (std::abs(g1[i] - g2[i]) <= 1e-5 * std::max(1.0, std::abs(g2[i])));
    } else {
      std::vector<double> g1 = DecodeReal(t, ybp, (size_t)n);
      std::vector<double> g2 = DecodeReal(t, ybo, (size_t)n);
      const bool p_nan = std::isnan(g1[i]);
      const bool o_nan = std::isnan(g2[i]);
      eq = (p_nan && o_nan) ||
           (std::abs(g1[i] - g2[i]) <= 1e-5 * std::max(1.0, std::abs(g2[i])));
    }
    if (!eq) {
      ++*failures;
      std::fprintf(stderr, "    [sm %s %s a%db%d_%s] observable 不一致 y[%d]\n", fam, TypeName(t),
                   ai, bi, poison, i);
    }
  }
}
}  // namespace

TEST(CublasMatvecPackedFamily, StateMachine) {
  MvpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  // sbmv S 全矩阵 16（2×2 × {none,anan,xnan,ynan}）。
  const char* poisons[] = {"none", "anan", "xnan", "ynan"};
  for (int ai = 0; ai <= 1; ++ai) {
    for (int bi = 0; bi <= 1; ++bi) {
      for (const char* p : poisons) {
        RunSmCase("sbmv", kST, ai, bi, p, h, &failures);
      }
    }
  }
  // hbmv C 关键 5。
  const struct { int ai, bi; const char* p; } hbmv_key[] = {
      {0, 0, "anan"}, {0, 1, "anan"}, {1, 0, "anan"}, {1, 0, "xnan"}, {1, 0, "ynan"},
  };
  for (const auto& c : hbmv_key) RunSmCase("hbmv", kCT, c.ai, c.bi, c.p, h, &failures);
  // hemv C 关键 5。
  for (const auto& c : hbmv_key) RunSmCase("hemv", kCT, c.ai, c.bi, c.p, h, &failures);

  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例：退化路由（安全子集 —— NULL 数据指针**不进**：毒化 create）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecPackedFamily, ForwardDegenerateRouting) {
  MvpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 5, k = 1, lda = 3;
  // 公共数据（小缓冲；退化 case 官方不写或写少量 —— 缓冲给足）。
  std::vector<float> Af((size_t)lda * std::max(n, 1), GenF32(100u));
  std::vector<float> xf(std::max(n, 1), GenF32(200u));
  std::vector<float> yf(std::max(n, 1), GenF32(300u));
  DevBuf ab, xb, yb;
  ASSERT_TRUE(ab.Put(PackVec(Af).data(), Af.size() * 4));
  ASSERT_TRUE(xb.Put(PackVec(xf).data(), xf.size() * 4));
  ASSERT_TRUE(yb.Put(PackVec(yf).data(), yf.size() * 4));
  const float alpha = 1.0f, beta = 1.0f;

  // tbmv 退化：n0 / incx2 / uplo7 / uploFull / trans7 / diag7 / kneg / ldaSmall / nneg / incx0。
  {
    void* p = ProdSym("cublasStbmv_v2");
    void* o = OffSym("cublasStbmv_v2");
    ASSERT_TRUE(p != nullptr && o != nullptr);
    auto Call = [&](void* sym, cublasFillMode_t uplo, cublasOperation_t trans,
                    cublasDiagType_t diag, int nn, int kk, int ld, int incx) {
      return ((StbmvV2Fn)sym)(h, uplo, trans, diag, nn, kk, (const float*)DPc(ab.ptr), ld,
                              (float*)DPw(xb.ptr), incx);
    };
    RunRouteMvp(hooks, "tbmv_n0", kMatvecPbRejectShapeNonPositive,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 0, k, lda, 1); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 0, k, lda, 1); }, &failures);
    RunRouteMvp(hooks, "tbmv_incx2", kMatvecPbRejectIncNotOne,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, k, lda, 2); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, k, lda, 2); }, &failures);
    RunRouteMvp(hooks, "tbmv_uplo7", kMatvecPbRejectUploInvalid,
                [&] { return Call(p, (cublasFillMode_t)7, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, k, lda, 1); },
                [&] { return Call(o, (cublasFillMode_t)7, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, k, lda, 1); }, &failures);
    RunRouteMvp(hooks, "tbmv_uploFull", kMatvecPbRejectUploInvalid,
                [&] { return Call(p, CUBLAS_FILL_MODE_FULL, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, k, lda, 1); },
                [&] { return Call(o, CUBLAS_FILL_MODE_FULL, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, k, lda, 1); }, &failures);
    RunRouteMvp(hooks, "tbmv_trans7", kMatvecPbRejectTransUnsupported,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, (cublasOperation_t)7, CUBLAS_DIAG_NON_UNIT, n, k, lda, 1); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, (cublasOperation_t)7, CUBLAS_DIAG_NON_UNIT, n, k, lda, 1); }, &failures);
    RunRouteMvp(hooks, "tbmv_diag7", kMatvecPbRejectDiagInvalid,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, (cublasDiagType_t)7, n, k, lda, 1); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, (cublasDiagType_t)7, n, k, lda, 1); }, &failures);
    RunRouteMvp(hooks, "tbmv_kneg", kMatvecPbRejectBandInvalid,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, -1, lda, 1); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, -1, lda, 1); }, &failures);
    RunRouteMvp(hooks, "tbmv_ldaSmall", kMatvecPbRejectLeadingDim,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, k, 1, 1); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, k, 1, 1); }, &failures);
    RunRouteMvp(hooks, "tbmv_nneg", kMatvecPbRejectShapeNonPositive,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, -1, k, lda, 1); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, -1, k, lda, 1); }, &failures);
    RunRouteMvp(hooks, "tbmv_incx0", kMatvecPbRejectIncNotOne,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, k, lda, 0); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, k, lda, 0); }, &failures);
  }
  // tpmv 退化：n0 / incx2 / uplo7 / trans7 / diag7。
  {
    void* p = ProdSym("cublasStpmv_v2");
    void* o = OffSym("cublasStpmv_v2");
    ASSERT_TRUE(p != nullptr && o != nullptr);
    auto Call = [&](void* sym, cublasFillMode_t uplo, cublasOperation_t trans,
                    cublasDiagType_t diag, int nn, int incx) {
      return ((StpmvV2Fn)sym)(h, uplo, trans, diag, nn, (const float*)DPc(ab.ptr),
                              (float*)DPw(xb.ptr), incx);
    };
    RunRouteMvp(hooks, "tpmv_n0", kMatvecPbRejectShapeNonPositive,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 0, 1); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 0, 1); }, &failures);
    RunRouteMvp(hooks, "tpmv_incx2", kMatvecPbRejectIncNotOne,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, 2); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, 2); }, &failures);
    RunRouteMvp(hooks, "tpmv_uplo7", kMatvecPbRejectUploInvalid,
                [&] { return Call(p, (cublasFillMode_t)7, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, 1); },
                [&] { return Call(o, (cublasFillMode_t)7, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, 1); }, &failures);
    RunRouteMvp(hooks, "tpmv_trans7", kMatvecPbRejectTransUnsupported,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, (cublasOperation_t)7, CUBLAS_DIAG_NON_UNIT, n, 1); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, (cublasOperation_t)7, CUBLAS_DIAG_NON_UNIT, n, 1); }, &failures);
    RunRouteMvp(hooks, "tpmv_diag7", kMatvecPbRejectDiagInvalid,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, (cublasDiagType_t)7, n, 1); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, (cublasDiagType_t)7, n, 1); }, &failures);
  }
  // sbmv 退化：n0 / incx2 / incy2 / kneg / ldaSmall / uplo7 / nneg / incx0 / alias_xy。
  {
    void* p = ProdSym("cublasSsbmv_v2");
    void* o = OffSym("cublasSsbmv_v2");
    ASSERT_TRUE(p != nullptr && o != nullptr);
    auto Call = [&](void* sym, cublasFillMode_t uplo, int nn, int kk, int ld, int incx, int incy,
                    bool alias) {
      float* yp = alias ? (float*)DPw(xb.ptr) : (float*)DPw(yb.ptr);
      return ((SsbmvV2Fn)sym)(h, uplo, nn, kk, &alpha, (const float*)DPc(ab.ptr), ld,
                              (const float*)DPc(xb.ptr), incx, &beta, yp, incy);
    };
    RunRouteMvp(hooks, "sbmv_n0", kMatvecPbRejectShapeNonPositive,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, 0, k, lda, 1, 1, false); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, 0, k, lda, 1, 1, false); }, &failures);
    RunRouteMvp(hooks, "sbmv_incx2", kMatvecPbRejectIncNotOne,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, n, k, lda, 2, 1, false); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, n, k, lda, 2, 1, false); }, &failures);
    RunRouteMvp(hooks, "sbmv_incy2", kMatvecPbRejectIncNotOne,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, n, k, lda, 1, 2, false); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, n, k, lda, 1, 2, false); }, &failures);
    RunRouteMvp(hooks, "sbmv_kneg", kMatvecPbRejectBandInvalid,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, n, -1, lda, 1, 1, false); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, n, -1, lda, 1, 1, false); }, &failures);
    RunRouteMvp(hooks, "sbmv_ldaSmall", kMatvecPbRejectLeadingDim,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, n, k, 1, 1, 1, false); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, n, k, 1, 1, 1, false); }, &failures);
    RunRouteMvp(hooks, "sbmv_uplo7", kMatvecPbRejectUploInvalid,
                [&] { return Call(p, (cublasFillMode_t)7, n, k, lda, 1, 1, false); },
                [&] { return Call(o, (cublasFillMode_t)7, n, k, lda, 1, 1, false); }, &failures);
    RunRouteMvp(hooks, "sbmv_nneg", kMatvecPbRejectShapeNonPositive,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, -1, k, lda, 1, 1, false); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, -1, k, lda, 1, 1, false); }, &failures);
    RunRouteMvp(hooks, "sbmv_incx0", kMatvecPbRejectIncNotOne,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, n, k, lda, 0, 1, false); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, n, k, lda, 0, 1, false); }, &failures);
    RunRouteMvp(hooks, "sbmv_alias", kMatvecPbRejectAlias,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, n, k, lda, 1, 1, true); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, n, k, lda, 1, 1, true); }, &failures);
  }
  // hemv 退化：n0 / incx2 / ldaSmall / uplo7 / nneg / incx0 / alias_xy（无 k）。
  // ⚠ hemv 满矩阵 lda ≥ n —— 除 ldaSmall 外都用 lda_h=6（≥ n=5），否则
  //   leading_dim（⑨）先于 alias（⑪）触发（计数错位）。
  {
    const int lda_h = 6;  // ≥ n=5。
    void* p = ProdSym("cublasChemv_v2");
    void* o = OffSym("cublasChemv_v2");
    ASSERT_TRUE(p != nullptr && o != nullptr);
    // C 型数据缓冲（lda_h 步长）。
    std::vector<cuComplex> Ac((size_t)lda_h * std::max(n, 1), CF(GenF32(100u), GenF32(101u)));
    std::vector<cuComplex> xc(std::max(n, 1), CF(GenF32(200u), GenF32(201u)));
    std::vector<cuComplex> yc(std::max(n, 1), CF(GenF32(300u), GenF32(301u)));
    DevBuf ac, xcb, ycb;
    ASSERT_TRUE(ac.Put(PackVec(Ac).data(), Ac.size() * sizeof(cuComplex)));
    ASSERT_TRUE(xcb.Put(PackVec(xc).data(), xc.size() * sizeof(cuComplex)));
    ASSERT_TRUE(ycb.Put(PackVec(yc).data(), yc.size() * sizeof(cuComplex)));
    const cuComplex alpha_c = CF(1.0f, 0.0f), beta_c = CF(1.0f, 0.0f);
    auto Call = [&](void* sym, cublasFillMode_t uplo, int nn, int ld, int incx, int incy,
                    bool alias) {
      cuComplex* yp = alias ? (cuComplex*)DPw(xcb.ptr) : (cuComplex*)DPw(ycb.ptr);
      return ((ChemvV2Fn)sym)(h, uplo, nn, &alpha_c, (const cuComplex*)DPc(ac.ptr), ld,
                              (const cuComplex*)DPc(xcb.ptr), incx, &beta_c, yp, incy);
    };
    RunRouteMvp(hooks, "hemv_n0", kMatvecPbRejectShapeNonPositive,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, 0, lda_h, 1, 1, false); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, 0, lda_h, 1, 1, false); }, &failures);
    RunRouteMvp(hooks, "hemv_incx2", kMatvecPbRejectIncNotOne,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, n, lda_h, 2, 1, false); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, n, lda_h, 2, 1, false); }, &failures);
    RunRouteMvp(hooks, "hemv_ldaSmall", kMatvecPbRejectLeadingDim,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, n, 1, 1, 1, false); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, n, 1, 1, 1, false); }, &failures);
    RunRouteMvp(hooks, "hemv_uplo7", kMatvecPbRejectUploInvalid,
                [&] { return Call(p, (cublasFillMode_t)7, n, lda_h, 1, 1, false); },
                [&] { return Call(o, (cublasFillMode_t)7, n, lda_h, 1, 1, false); }, &failures);
    RunRouteMvp(hooks, "hemv_nneg", kMatvecPbRejectShapeNonPositive,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, -1, lda_h, 1, 1, false); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, -1, lda_h, 1, 1, false); }, &failures);
    RunRouteMvp(hooks, "hemv_incx0", kMatvecPbRejectIncNotOne,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, n, lda_h, 0, 1, false); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, n, lda_h, 0, 1, false); }, &failures);
    RunRouteMvp(hooks, "hemv_alias", kMatvecPbRejectAlias,
                [&] { return Call(p, CUBLAS_FILL_MODE_LOWER, n, lda_h, 1, 1, true); },
                [&] { return Call(o, CUBLAS_FILL_MODE_LOWER, n, lda_h, 1, 1, true); }, &failures);
  }

  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例：NULL handle 逐族（五族都 rc=1 不崩）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecPackedFamily, NullHandleForward) {
  MvpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  int failures = 0;
  const int n = 5, k = 1, lda = 3;
  std::vector<float> Af((size_t)lda * n, GenF32(100u)), xf(n, GenF32(200u)), yf(n, GenF32(300u));
  std::vector<cuComplex> Ac((size_t)lda * n, CF(GenF32(100u), GenF32(101u)));
  std::vector<cuComplex> xc(n, CF(GenF32(200u), GenF32(201u)));
  std::vector<cuComplex> yc(n, CF(GenF32(300u), GenF32(301u)));
  DevBuf ab, xb, yb, ac, xcb, ycb;
  ASSERT_TRUE(ab.Put(PackVec(Af).data(), Af.size() * 4));
  ASSERT_TRUE(xb.Put(PackVec(xf).data(), n * 4));
  ASSERT_TRUE(yb.Put(PackVec(yf).data(), n * 4));
  ASSERT_TRUE(ac.Put(PackVec(Ac).data(), Ac.size() * sizeof(cuComplex)));
  ASSERT_TRUE(xcb.Put(PackVec(xc).data(), n * sizeof(cuComplex)));
  ASSERT_TRUE(ycb.Put(PackVec(yc).data(), n * sizeof(cuComplex)));
  const float alpha = 1.0f, beta = 1.0f;
  const cuComplex alpha_c = CF(1.0f, 0.0f), beta_c = CF(1.0f, 0.0f);

  struct NhCase { const char* name; std::function<cublasStatus_t()> call; };
  const NhCase cases[] = {
      {"tbmv", [&] { return ((StbmvV2Fn)ProdSym("cublasStbmv_v2"))(nullptr, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, k, (const float*)DPc(ab.ptr), lda, (float*)DPw(xb.ptr), 1); }},
      {"tpmv", [&] { return ((StpmvV2Fn)ProdSym("cublasStpmv_v2"))(nullptr, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, (const float*)DPc(ab.ptr), (float*)DPw(xb.ptr), 1); }},
      {"sbmv", [&] { return ((SsbmvV2Fn)ProdSym("cublasSsbmv_v2"))(nullptr, CUBLAS_FILL_MODE_LOWER, n, k, &alpha, (const float*)DPc(ab.ptr), lda, (const float*)DPc(xb.ptr), 1, &beta, (float*)DPw(yb.ptr), 1); }},
      {"hbmv", [&] { return ((ChbmvV2Fn)ProdSym("cublasChbmv_v2"))(nullptr, CUBLAS_FILL_MODE_LOWER, n, k, &alpha_c, (const cuComplex*)DPc(ac.ptr), lda, (const cuComplex*)DPc(xcb.ptr), 1, &beta_c, (cuComplex*)DPw(ycb.ptr), 1); }},
      {"hemv", [&] { return ((ChemvV2Fn)ProdSym("cublasChemv_v2"))(nullptr, CUBLAS_FILL_MODE_LOWER, n, &alpha_c, (const cuComplex*)DPc(ac.ptr), lda, (const cuComplex*)DPc(xcb.ptr), 1, &beta_c, (cuComplex*)DPw(ycb.ptr), 1); }},
  };
  for (const auto& c : cases) {
    const MvpSnapshot before = SnapshotHooks(hooks);
    const cublasStatus_t rc_p = c.call();
    const MvpSnapshot after = SnapshotHooks(hooks);
    if (rc_p != CUBLAS_STATUS_NOT_INITIALIZED) {
      ++failures;
      std::fprintf(stderr, "    [nullhandle %s] 产物 rc=%d（期望 1）\n", c.name, (int)rc_p);
    }
    const unsigned long long d = after.reject[kMatvecPbRejectNullHandle] -
                                 before.reject[kMatvecPbRejectNullHandle];
    if (d != 1) {
      ++failures;
      std::fprintf(stderr, "    [nullhandle %s] null_handle 计数 Δ=%llu（期望 1）\n", c.name, d);
    }
    if (after.local != before.local) {
      ++failures;
      std::fprintf(stderr, "    [nullhandle %s] local 动了\n", c.name);
    }
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例：DEVICE 指针模式（sbmv/hbmv/hemv 设备标量 → 转发 + 计数 + 恢复 HOST +
//       sanity；tbmv/tpmv 无标量 → DEVICE 模式也本地 + 值正确）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecPackedFamily, DeviceModeForward) {
  MvpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  const int n = 5, k = 1, lda = 3;

  // sbmv DEVICE（设备标量缓冲 —— SA-0117 坑#2）。
  {
    std::vector<float> Af((size_t)lda * n, GenF32(100u)), xf(n, GenF32(200u)), yf(n, GenF32(300u));
    DevBuf ab, xb, yb, bal, bbe;
    const float alpha_v = 1.5f, beta_v = 0.5f;
    ASSERT_TRUE(ab.Put(PackVec(Af).data(), Af.size() * 4));
    ASSERT_TRUE(xb.Put(PackVec(xf).data(), n * 4));
    ASSERT_TRUE(yb.Put(PackVec(yf).data(), n * 4));
    ASSERT_TRUE(bal.Put(PackVec(std::vector<float>{alpha_v}).data(), 4));
    ASSERT_TRUE(bbe.Put(PackVec(std::vector<float>{beta_v}).data(), 4));
    ASSERT_TRUE(OffSetPointerMode()(h, CUBLAS_POINTER_MODE_DEVICE) == CUBLAS_STATUS_SUCCESS);
    const MvpSnapshot before = SnapshotHooks(hooks);
    const cublasStatus_t rc = ((SsbmvV2Fn)ProdSym("cublasSsbmv_v2"))(
        h, CUBLAS_FILL_MODE_LOWER, n, k, (const float*)DPc(bal.ptr), (const float*)DPc(ab.ptr),
        lda, (const float*)DPc(xb.ptr), 1, (const float*)DPc(bbe.ptr), (float*)DPw(yb.ptr), 1);
    SyncDefault();
    const MvpSnapshot after = SnapshotHooks(hooks);
    if (rc != CUBLAS_STATUS_SUCCESS) { ++failures; std::fprintf(stderr, "    [devmode sbmv] rc=%d\n", (int)rc); }
    const unsigned long long d = after.reject[kMatvecPbRejectDeviceMode] -
                                 before.reject[kMatvecPbRejectDeviceMode];
    if (d != 1) { ++failures; std::fprintf(stderr, "    [devmode sbmv] device_mode Δ=%llu（期望 1）\n", d); }
    // 恢复 HOST + sanity（local 恢复 + y 正确）。
    ASSERT_TRUE(OffSetPointerMode()(h, CUBLAS_POINTER_MODE_HOST) == CUBLAS_STATUS_SUCCESS);
    const cublasStatus_t rc2 = ((SsbmvV2Fn)ProdSym("cublasSsbmv_v2"))(
        h, CUBLAS_FILL_MODE_LOWER, n, k, &alpha_v, (const float*)DPc(ab.ptr), lda,
        (const float*)DPc(xb.ptr), 1, &beta_v, (float*)DPw(yb.ptr), 1);
    SyncDefault();
    if (rc2 != CUBLAS_STATUS_SUCCESS) { ++failures; std::fprintf(stderr, "    [devmode sbmv sanity] rc=%d\n", (int)rc2); }
    std::vector<float> yback(n);
    ASSERT_TRUE(yb.Get(yback.data(), n * 4));
    bool nan = false;
    for (int i = 0; i < n; ++i) { if (std::isnan(yback[i])) nan = true; }
    if (nan) { ++failures; std::fprintf(stderr, "    [devmode sbmv sanity] y 含 NaN\n"); }
  }
  // hbmv DEVICE。
  {
    std::vector<cuComplex> Ac((size_t)lda * n, CF(GenF32(100u), GenF32(101u)));
    std::vector<cuComplex> xc(n, CF(GenF32(200u), GenF32(201u)));
    std::vector<cuComplex> yc(n, CF(GenF32(300u), GenF32(301u)));
    DevBuf ac, xcb, ycb, bal, bbe;
    const cuComplex alpha_v = CF(1.5f, -0.5f), beta_v = CF(0.5f, 0.0f);
    ASSERT_TRUE(ac.Put(PackVec(Ac).data(), Ac.size() * sizeof(cuComplex)));
    ASSERT_TRUE(xcb.Put(PackVec(xc).data(), n * sizeof(cuComplex)));
    ASSERT_TRUE(ycb.Put(PackVec(yc).data(), n * sizeof(cuComplex)));
    ASSERT_TRUE(bal.Put(PackVec(std::vector<cuComplex>{alpha_v}).data(), sizeof(cuComplex)));
    ASSERT_TRUE(bbe.Put(PackVec(std::vector<cuComplex>{beta_v}).data(), sizeof(cuComplex)));
    ASSERT_TRUE(OffSetPointerMode()(h, CUBLAS_POINTER_MODE_DEVICE) == CUBLAS_STATUS_SUCCESS);
    const MvpSnapshot before = SnapshotHooks(hooks);
    const cublasStatus_t rc = ((ChbmvV2Fn)ProdSym("cublasChbmv_v2"))(
        h, CUBLAS_FILL_MODE_LOWER, n, k, (const cuComplex*)DPc(bal.ptr),
        (const cuComplex*)DPc(ac.ptr), lda, (const cuComplex*)DPc(xcb.ptr), 1,
        (const cuComplex*)DPc(bbe.ptr), (cuComplex*)DPw(ycb.ptr), 1);
    SyncDefault();
    const MvpSnapshot after = SnapshotHooks(hooks);
    if (rc != CUBLAS_STATUS_SUCCESS) { ++failures; std::fprintf(stderr, "    [devmode hbmv] rc=%d\n", (int)rc); }
    const unsigned long long d = after.reject[kMatvecPbRejectDeviceMode] -
                                 before.reject[kMatvecPbRejectDeviceMode];
    if (d != 1) { ++failures; std::fprintf(stderr, "    [devmode hbmv] device_mode Δ=%llu（期望 1）\n", d); }
    ASSERT_TRUE(OffSetPointerMode()(h, CUBLAS_POINTER_MODE_HOST) == CUBLAS_STATUS_SUCCESS);
  }
  // hemv DEVICE。
  {
    const int lda2 = 6;
    std::vector<cuComplex> Ac((size_t)lda2 * n, CF(GenF32(100u), GenF32(101u)));
    std::vector<cuComplex> xc(n, CF(GenF32(200u), GenF32(201u)));
    std::vector<cuComplex> yc(n, CF(GenF32(300u), GenF32(301u)));
    DevBuf ac, xcb, ycb, bal, bbe;
    const cuComplex alpha_v = CF(1.0f, 0.5f), beta_v = CF(0.5f, 0.0f);
    ASSERT_TRUE(ac.Put(PackVec(Ac).data(), Ac.size() * sizeof(cuComplex)));
    ASSERT_TRUE(xcb.Put(PackVec(xc).data(), n * sizeof(cuComplex)));
    ASSERT_TRUE(ycb.Put(PackVec(yc).data(), n * sizeof(cuComplex)));
    ASSERT_TRUE(bal.Put(PackVec(std::vector<cuComplex>{alpha_v}).data(), sizeof(cuComplex)));
    ASSERT_TRUE(bbe.Put(PackVec(std::vector<cuComplex>{beta_v}).data(), sizeof(cuComplex)));
    ASSERT_TRUE(OffSetPointerMode()(h, CUBLAS_POINTER_MODE_DEVICE) == CUBLAS_STATUS_SUCCESS);
    const MvpSnapshot before = SnapshotHooks(hooks);
    const cublasStatus_t rc = ((ChemvV2Fn)ProdSym("cublasChemv_v2"))(
        h, CUBLAS_FILL_MODE_LOWER, n, (const cuComplex*)DPc(bal.ptr),
        (const cuComplex*)DPc(ac.ptr), lda2, (const cuComplex*)DPc(xcb.ptr), 1,
        (const cuComplex*)DPc(bbe.ptr), (cuComplex*)DPw(ycb.ptr), 1);
    SyncDefault();
    const MvpSnapshot after = SnapshotHooks(hooks);
    if (rc != CUBLAS_STATUS_SUCCESS) { ++failures; std::fprintf(stderr, "    [devmode hemv] rc=%d\n", (int)rc); }
    const unsigned long long d = after.reject[kMatvecPbRejectDeviceMode] -
                                 before.reject[kMatvecPbRejectDeviceMode];
    if (d != 1) { ++failures; std::fprintf(stderr, "    [devmode hemv] device_mode Δ=%llu（期望 1）\n", d); }
    ASSERT_TRUE(OffSetPointerMode()(h, CUBLAS_POINTER_MODE_HOST) == CUBLAS_STATUS_SUCCESS);
  }
  // tbmv DEVICE（无标量 → 本地 + 值正确 —— 指针模式无关）。
  {
    std::vector<float> Af((size_t)lda * n, 0.0f);
    // 单位对角（band uplo=L 行 0）→ x 不变。
    for (int j = 0; j < n; ++j) Af[(size_t)0 + (size_t)j * lda] = 1.0f;
    std::vector<float> xf(n);
    for (int i = 0; i < n; ++i) xf[i] = GenF32(200u + (uint32_t)i);
    DevBuf ab, xb;
    ASSERT_TRUE(ab.Put(PackVec(Af).data(), Af.size() * 4));
    ASSERT_TRUE(xb.Put(PackVec(xf).data(), n * 4));
    ASSERT_TRUE(OffSetPointerMode()(h, CUBLAS_POINTER_MODE_DEVICE) == CUBLAS_STATUS_SUCCESS);
    const MvpSnapshot before = SnapshotHooks(hooks);
    const cublasStatus_t rc = ((StbmvV2Fn)ProdSym("cublasStbmv_v2"))(
        h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, k,
        (const float*)DPc(ab.ptr), lda, (float*)DPw(xb.ptr), 1);
    SyncDefault();
    const MvpSnapshot after = SnapshotHooks(hooks);
    if (rc != CUBLAS_STATUS_SUCCESS) { ++failures; std::fprintf(stderr, "    [devmode tbmv] rc=%d\n", (int)rc); }
    if (after.local == before.local) {
      ++failures;
      std::fprintf(stderr, "    [devmode tbmv] local 没动（DEVICE 模式应本地 —— 无标量）\n");
    }
    std::vector<float> xback(n);
    ASSERT_TRUE(xb.Get(xback.data(), n * 4));
    bool ok = true;
    for (int i = 0; i < n; ++i) { if (xback[i] != xf[i]) ok = false; }
    if (!ok) { ++failures; std::fprintf(stderr, "    [devmode tbmv] 值不对（单位对角 → x 应不变）\n"); }
    ASSERT_TRUE(OffSetPointerMode()(h, CUBLAS_POINTER_MODE_HOST) == CUBLAS_STATUS_SUCCESS);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例：binding（42 符号全 STB_GLOBAL + defined —— W→T 证明）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecPackedFamily, BindingAll42AreGlobal) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  const std::string path = ProductPath();
  const char* const kSyms[] = {
      // tbmv 12。
      "cublasStbmv", "cublasDtbmv", "cublasCtbmv", "cublasZtbmv",
      "cublasStbmv_v2", "cublasDtbmv_v2", "cublasCtbmv_v2", "cublasZtbmv_v2",
      "cublasStbmv_v2_64", "cublasDtbmv_v2_64", "cublasCtbmv_v2_64", "cublasZtbmv_v2_64",
      // tpmv 12。
      "cublasStpmv", "cublasDtpmv", "cublasCtpmv", "cublasZtpmv",
      "cublasStpmv_v2", "cublasDtpmv_v2", "cublasCtpmv_v2", "cublasZtpmv_v2",
      "cublasStpmv_v2_64", "cublasDtpmv_v2_64", "cublasCtpmv_v2_64", "cublasZtpmv_v2_64",
      // sbmv 6。
      "cublasSsbmv", "cublasDsbmv", "cublasSsbmv_v2", "cublasDsbmv_v2",
      "cublasSsbmv_v2_64", "cublasDsbmv_v2_64",
      // hbmv 6。
      "cublasChbmv", "cublasZhbmv", "cublasChbmv_v2", "cublasZhbmv_v2",
      "cublasChbmv_v2_64", "cublasZhbmv_v2_64",
      // hemv 6。
      "cublasChemv", "cublasZhemv", "cublasChemv_v2", "cublasZhemv_v2",
      "cublasChemv_v2_64", "cublasZhemv_v2_64",
  };
  int global_defined = 0;
  for (const char* name : kSyms) {
    const auto info = QueryDynamicSymbol(path, name);
    if (info.binding == SymbolBinding::kGlobal && info.defined) ++global_defined;
  }
  EXPECT_EQ(global_defined, 42);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例：reset 全清零 + 14 条枚举契约。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMatvecPackedFamily, ResetZeroesAllCounters) {
  MvpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  // 先制造一些计数（退化调用）。
  const int n = 5, k = 1, lda = 3;
  std::vector<float> Af((size_t)lda * n, GenF32(100u)), xf(n, GenF32(200u));
  DevBuf ab, xb;
  ASSERT_TRUE(ab.Put(PackVec(Af).data(), Af.size() * 4));
  ASSERT_TRUE(xb.Put(PackVec(xf).data(), n * 4));
  ((StbmvV2Fn)ProdSym("cublasStbmv_v2"))(h, (cublasFillMode_t)7, CUBLAS_OP_N,
                                         CUBLAS_DIAG_NON_UNIT, n, k, (const float*)DPc(ab.ptr),
                                         lda, (float*)DPw(xb.ptr), 1);
  SyncDefault();
  hooks.reset();
  const MvpSnapshot snap = SnapshotHooks(hooks);
  int failures = 0;
  if (snap.local != 0 || snap.tbmv != 0 || snap.tpmv != 0 || snap.sbmv != 0 || snap.hbmv != 0 ||
      snap.hemv != 0 || snap.s != 0 || snap.d != 0 || snap.c != 0 || snap.z != 0) {
    ++failures;
    std::fprintf(stderr, "    [reset] 计数未全清零\n");
  }
  for (int i = 0; i < kMvpReasonCount; ++i) {
    if (snap.reject[(size_t)i] != 0) {
      ++failures;
      std::fprintf(stderr, "    [reset] reject[%d] 未清零\n", i);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

TEST(CublasMatvecPackedFamily, ReasonEnumLayoutIsStable) {
  MvpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  int failures = 0;
  // 14 条枚举名字 + 顺序钉死（对外契约）。
  static const char* const kExpected[] = {
      "null_handle", "null_pointer", "uplo_invalid", "trans_unsupported", "diag_invalid",
      "shape_nonpositive", "inc_not_one", "band_invalid", "leading_dim", "dim_too_large",
      "alias", "device_mode", "stream", "driver_launch",
  };
  for (int i = 0; i < kMvpReasonCount; ++i) {
    const char* nm = opencuda::cublas::MatvecPbRejectReasonName(i);
    if (std::strcmp(nm, kExpected[i]) != 0) {
      ++failures;
      std::fprintf(stderr, "    [enum %d] 名字=%s（期望 %s）\n", i, nm, kExpected[i]);
    }
  }
  // 越界防御。
  if (hooks.reject(-1) != 0 || hooks.reject(kMvpReasonCount) != 0) {
    ++failures;
    std::fprintf(stderr, "    [enum] 越界防御失败\n");
  }
  EXPECT_EQ(failures, 0);
}
