// OpenCuda · 单元测试 · trsm 三角求解（矩阵右端）族（SA-0126）
//
// 任务：T-cublas-v1-l2-trsm · SA-0126（阶段 3 批 3：(S|D|C|Z)trsm{,_v2,_v2_64} 12 +
// (S|D|C|Z)trsmBatched{,_64} 8 = 20 符号 W→T）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   SA-0126 给 20 个 W 符号加强定义（本地 = 新内核 trsm_kernel.cu；base 一向量一
//   线程 / batched 一矩阵一线程 grid-stride；固定序 → 跨运行逐位自洽）：
//   → 数值容差：trsm（4 类型 × side×uplo×trans×diag 代表组合 × {v2, _v2_64,
//     Batched, _64}）：产物 vs CPU 高精度参考（容差）+ 产物 vs 官方（容差）+
//     跨运行逐位自洽 + 钩子 Δ。容差（探针实测裕量 ≥170×）：fp32 输出（S/C）
//     rtol=1e-5；fp64 输出（D/Z）rtol=1e-10。
//   → **复数 trans=C = 共轭转置 A^H**（双解释对照：产物 vs 官方 + vs conj 参考
//     err≈0 + vs noconj 参考 err 大 —— SA-0121 geru 教训的值级对照）。
//   → alpha 语义：=0 良态 → X 全零（精确）；=NaN → 全 NaN（产物 + 官方）；
//     =±inf → 只断言 rc 一致（inf/nan 组成与官方不同 —— 探针 alphaspec 钉死的
//     诚实差异，病态角点无框架观测，报告 §已知限制）。
//   → **DEVICE 指针模式 → 转发（hybrid 正常面）**：pointer_mode 计数 +1 + local
//     不动 + rc 一致；恢复 HOST 后本地上 again。
//   → 退化路由（探针实证官方健康 → 转发 + 计数 + rc 一致 + local 不动）：
//     side7/uplofull/uplo7/trans3(OP_CONJG)/trans7/diag7/diag2/m0/n0/mneg/nneg/
//     lda_small/ldb_small/ldaR_small/nullhandle/nullalpha/batch0/base 混叠 A==B。
//     **排除**：nullA/nullB/base NULL 数组/条目（官方异步 fault 700 —— 污染上下文，
//     §9.2.1#3 + LU/QR 坑#4；隔离探针 deg_*/batdeg_* 覆盖）。
//   → v1 legacy：char 语义 vs CPU 参考（**值不调官方 v1** —— 沿 SA-0120 纪律；
//     探针实证 v1 不毒化 poison_clean=1）；非法 char → 转发官方 XERBLA no-op
//     （探针实证健康 b_changed=0）→ 断言 B 不变 + 计数。
//   → 奇异：rc 一致（官方 rc=0 + inf/nan —— 值比对无意义，只断言 rc + 产物含
//     非有限值）；UNIT 对角忽略（NaN 毒化 → 产物有限 + vs 官方容差）。
//   → binding：20 符号在产物 .dynsym 全部 STB_GLOBAL + defined（W→T 证明）。
//   → 计数行为：reset 全清零；15 条枚举名字 + 顺序钉死（含越界防御）。
//
// ── 排除出共享套件的路径（§9.2.1#3 + 红线 D；探针证据在 ~/sa0126/out/）────────
//   * NULL A/B（base）/ NULL 数组或条目（batched）：官方 rc=0 + **异步 fault(700)**
//     （deg_S_nullA/nullB + batdeg null* 探针 sync rc 钉死）—— 会污染上下文 →
//     后续测试假败（LU/QR 坑#4 实证）。隔离探针覆盖 + 代码评审（null_pointer/
//     device_array 准入路径）。
//   * 奇异/alpha 特殊值的 **inf/nan 组成断言**（官方与我们组成可不同 ——
//     alphaspec/alpha0/sing 探针钉死的诚实差异；只断言 rc）。
//   * A==B 混叠的 **值断言**（官方静默损坏 relerr~1.0 —— 转发后产物 == 官方，
//     只断言 rc + 计数 + 逐位一致〔都是官方算的〕）。
//
// ── 硬规矩对照（§9.2.1 + SA-0118~0125 坑）──────────────────────────────────────
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁；
//   * BLAS 向量永远设备缓冲（坑#9/SA-0117 坑#4）；alpha HOST 模式 → host 标量
//     （传值语义）；DEVICE 用例 alpha 设备缓冲（禁 host-stack 标量 —— 任务书红线）；
//   * 读回缓冲 ≤ 分配宽度（DevBuf::Get 拒绝超量 —— 坑#3）；
//   * **测试用本批符号**（坑#4：trsv/gemm 是别人家的 T）；
//   * 参考缓冲拷贝在 Gen 之后（坑#8）；dlsym name = 真符号名（坑#9）；
//   * 函数指针 typedef 宏 `(*)args` 不带外层括号（SA-0119 坑#5）；
//   * **良态三角阵**（对角 ~U(0.5,1.5)）—— trsm 是求解，病态阵 κ·eps 放大会假红；
//   * **参照 X 按 n*ldb 分配**（前导维 ldb —— 探针 side=1 全崩实证，SA-0125 坑#3
//     同款；本文件参照与探针同源已修复）；
//   * **batched/异步 API 测试模板：launch → sync → 读回/析构**（LU/QR 坑#5：
//     局部 DevBuf 在 kernel 异步写它之前析构 = use-after-free）；
//   * **batchSize=0 逐操作禁外推**（LU/QR 坑#7：getrs=13 而 trsmBatched=0 ——
//     探针 batdeg 逐操作钉死）。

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
#include "libcudart/cublas/cublas_trsm_stats.h"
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

constexpr int kTrsmReasonCount = opencuda::cublas::kTrsmRejectReasonCount;
using opencuda::cublas::kTrsmRejectNullHandle;
using opencuda::cublas::kTrsmRejectNullPointer;
using opencuda::cublas::kTrsmRejectSideInvalid;
using opencuda::cublas::kTrsmRejectUploInvalid;
using opencuda::cublas::kTrsmRejectTransInvalid;
using opencuda::cublas::kTrsmRejectDiagInvalid;
using opencuda::cublas::kTrsmRejectShapeNonPositive;
using opencuda::cublas::kTrsmRejectLeadingDim;
using opencuda::cublas::kTrsmRejectDimTooLarge;
using opencuda::cublas::kTrsmRejectPointerMode;
using opencuda::cublas::kTrsmRejectBatchNonPositive;
using opencuda::cublas::kTrsmRejectStream;
using opencuda::cublas::kTrsmRejectDeviceArray;
using opencuda::cublas::kTrsmRejectAliasing;
using opencuda::cublas::kTrsmRejectDriverLaunch;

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

// ── handle 管理 + 指针模式 setter/getter ──────────────────────────────────────
using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);
using SetPointerModeFn = decltype(&::cublasSetPointerMode_v2);
using GetPointerModeFn = decltype(&::cublasGetPointerMode_v2);
CreateFn OffCreate() { return OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2"); }
DestroyFn OffDestroy() { return OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2"); }
SetPointerModeFn OffSetPointerMode() {
  return OfficialSymbol<SetPointerModeFn>(kCublasSoname, "cublasSetPointerMode_v2");
}
GetPointerModeFn OffGetPointerMode() {
  return OfficialSymbol<GetPointerModeFn>(kCublasSoname, "cublasGetPointerMode_v2");
}

// ── 钩子 + 快照 ───────────────────────────────────────────────────────────────
using CountFn = unsigned long long (*)(int);
using TotalFn = unsigned long long (*)(void);
using ResetFn = void (*)(void);

struct TrsmHooks {
  CountFn reject = nullptr;
  TotalFn local = nullptr;
  TotalFn s = nullptr, d = nullptr, c = nullptr, z = nullptr;
  ResetFn reset = nullptr;
};
struct TrsmSnapshot {
  unsigned long long local = 0;
  unsigned long long s = 0, d = 0, c = 0, z = 0;
  std::vector<unsigned long long> reject;
};

bool ResolveTrsmHooks(TrsmHooks* h, std::string* err) {
  h->reject = (CountFn)ProdSym("opencuda_cublas_trsm_reject_count");
  h->local = (TotalFn)ProdSym("opencuda_cublas_trsm_local_count");
  h->s = (TotalFn)ProdSym("opencuda_cublas_trsm_s_local_count");
  h->d = (TotalFn)ProdSym("opencuda_cublas_trsm_d_local_count");
  h->c = (TotalFn)ProdSym("opencuda_cublas_trsm_c_local_count");
  h->z = (TotalFn)ProdSym("opencuda_cublas_trsm_z_local_count");
  h->reset = (ResetFn)ProdSym("opencuda_cublas_trsm_admit_reset_stats");
  if (!h->reject || !h->local || !h->s || !h->d || !h->c || !h->z || !h->reset) {
    *err = "产物里缺少 trsm 族强定义或钩子";
    return false;
  }
  return true;
}

TrsmSnapshot SnapshotHooks(const TrsmHooks& h) {
  TrsmSnapshot snap;
  snap.local = h.local();
  snap.s = h.s();
  snap.d = h.d();
  snap.c = h.c();
  snap.z = h.z();
  snap.reject.resize(static_cast<size_t>(kTrsmReasonCount), 0);
  for (int i = 0; i < kTrsmReasonCount; ++i) {
    snap.reject[static_cast<size_t>(i)] = h.reject(i);
  }
  return snap;
}

// 场景 A/B 双验的 guard：产物 / 改名副本 / 上下文 / 钩子任一缺失 → SKIP（不 FAIL）。
bool GpuPrerequisites(TrsmHooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveTrsmHooks(h, err);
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
inline float NanF() { float x = 0.0f; uint32_t b = 0x7fc00000u; std::memcpy(&x, &b, 4); return x; }
inline double NanD() { double x = 0.0; uint64_t b = 0x7ff8000000000000ull; std::memcpy(&x, &b, 8); return x; }
inline float InfF() { float x; uint32_t b = 0x7f800000u; std::memcpy(&x, &b, 4); return x; }
inline double InfD() { double x; uint64_t b = 0x7ff0000000000000ull; std::memcpy(&x, &b, 8); return x; }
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
enum TrsmTestType { kST = 0, kDT = 1, kCT = 2, kZT = 3 };
inline int TypeElemSize(TrsmTestType t) {
  return (t == kST) ? 4 : (t == kDT) ? 8 : (t == kCT) ? 8 : 16;
}
inline bool TypeIsCplx(TrsmTestType t) { return t == kCT || t == kZT; }
// 容差（探针实测裕量：tol_* S ≤5.9e-8 / C ≤6.9e-8 / D ≤1.6e-16 / Z ≤2.0e-16 →
// fp32 族 1e-5 ≥170×；fp64 族 1e-10 »1e5×）。
inline double TypeRtol(TrsmTestType t) { return (t == kDT || t == kZT) ? 1e-10 : 1e-5; }
inline const char* TypeName(TrsmTestType t) {
  return (t == kST) ? "S" : (t == kDT) ? "D" : (t == kCT) ? "C" : "Z";
}
inline int TypeFam(TrsmTestType t) {
  return t == kST ? opencuda::cublas::kTrsmTS
       : t == kDT ? opencuda::cublas::kTrsmTD
       : t == kCT ? opencuda::cublas::kTrsmTC
                  : opencuda::cublas::kTrsmTZ;
}

// ── 良态三角阵生成（对角 ~U(0.5,1.5)；非对角小值保 κ 温和；固定种子）──────────────
inline void GenTriReal(int k, int lda, int uplo, uint64_t seed, std::vector<double>* A) {
  A->assign((size_t)lda * k, 0.0);
  Rng rng(seed);
  for (int j = 0; j < k; ++j)
    for (int i = 0; i < k; ++i) {
      const bool in_tri = (uplo == 0) ? (i >= j) : (i <= j);
      if (!in_tri) continue;
      (*A)[(size_t)i + (size_t)j * lda] =
          (i == j) ? rng.Uniform(0.5, 1.5) : rng.Uniform(-0.25, 0.25);
    }
}
inline void GenTriCplx(int k, int lda, int uplo, uint64_t seed,
                       std::vector<std::complex<double>>* A) {
  A->assign((size_t)lda * k, std::complex<double>(0.0, 0.0));
  Rng rng(seed);
  for (int j = 0; j < k; ++j)
    for (int i = 0; i < k; ++i) {
      const bool in_tri = (uplo == 0) ? (i >= j) : (i <= j);
      if (!in_tri) continue;
      (*A)[(size_t)i + (size_t)j * lda] =
          (i == j) ? std::complex<double>(rng.Uniform(0.5, 1.5), 0.0)
                   : std::complex<double>(rng.Uniform(-0.25, 0.25), rng.Uniform(-0.25, 0.25));
    }
}
inline void GenMatReal(int m, int n, int ldb, uint64_t seed, std::vector<double>* B) {
  B->assign((size_t)ldb * n, 0.0);
  Rng rng(seed);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) (*B)[(size_t)i + (size_t)j * ldb] = rng.Uniform(-1.0, 1.0);
}
inline void GenMatCplx(int m, int n, int ldb, uint64_t seed,
                       std::vector<std::complex<double>>* B) {
  B->assign((size_t)ldb * n, std::complex<double>(0.0, 0.0));
  Rng rng(seed);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i)
      (*B)[(size_t)i + (size_t)j * ldb] =
          std::complex<double>(rng.Uniform(-1.0, 1.0), rng.Uniform(-1.0, 1.0));
}

// ── 存储打包/解码（host double/complex<double> ↔ 设备字节）───────────────────────
inline std::vector<char> PackReal(TrsmTestType t, const std::vector<double>& v) {
  std::vector<char> out(v.size() * TypeElemSize(t));
  if (t == kST) {
    float* p = reinterpret_cast<float*>(out.data());
    for (size_t i = 0; i < v.size(); ++i) p[i] = (float)v[i];
  } else {
    double* p = reinterpret_cast<double*>(out.data());
    for (size_t i = 0; i < v.size(); ++i) p[i] = v[i];
  }
  return out;
}
inline std::vector<double> DecodeReal(TrsmTestType t, const std::vector<char>& b, size_t count) {
  std::vector<double> out(count);
  if (t == kST) {
    const float* p = reinterpret_cast<const float*>(b.data());
    for (size_t i = 0; i < count; ++i) out[i] = p[i];
  } else {
    const double* p = reinterpret_cast<const double*>(b.data());
    for (size_t i = 0; i < count; ++i) out[i] = p[i];
  }
  return out;
}
inline std::vector<char> PackCplx(TrsmTestType t, const std::vector<std::complex<double>>& v) {
  std::vector<char> out(v.size() * TypeElemSize(t));
  if (t == kCT) {
    cuComplex* p = reinterpret_cast<cuComplex*>(out.data());
    for (size_t i = 0; i < v.size(); ++i) p[i] = CF((float)v[i].real(), (float)v[i].imag());
  } else {
    cuDoubleComplex* p = reinterpret_cast<cuDoubleComplex*>(out.data());
    for (size_t i = 0; i < v.size(); ++i) p[i] = CZ(v[i].real(), v[i].imag());
  }
  return out;
}
inline std::vector<std::complex<double>> DecodeCplx(TrsmTestType t, const std::vector<char>& b,
                                                    size_t count) {
  std::vector<std::complex<double>> out(count);
  if (t == kCT) {
    const cuComplex* p = reinterpret_cast<const cuComplex*>(b.data());
    for (size_t i = 0; i < count; ++i) out[i] = std::complex<double>(p[i].x, p[i].y);
  } else {
    const cuDoubleComplex* p = reinterpret_cast<const cuDoubleComplex*>(b.data());
    for (size_t i = 0; i < count; ++i) out[i] = std::complex<double>(p[i].x, p[i].y);
  }
  return out;
}

// ── CPU 参考求解（fp64 累加；trsm 全语义；与探针 sa0126_common.h 同源已修复）──────
//   side=L：X = α·op(A)⁻¹·B（逐列解 op(A)·x = b，系统阵 M=op(A)，k=m）。
//   side=R：X = α·B·op(A)⁻¹（逐行 ⟺ 对 N=op(A)ᵀ 的向量求解，k=n）。
//   ⚠ X 按「m×n 列主序、前导维 ldb」分配（n*ldb）—— 探针 side=1 全崩实证
//     （SA-0125 坑#3：前导维分配不足 = 堆溢出）。
inline bool TrsmIsForward(int side, int uplo, int trans) {
  if (side == 0) return (uplo == 0 && trans == 0) || (uplo == 1 && trans != 0);
  return (uplo == 1 && trans == 0) || (uplo == 0 && trans != 0);
}
inline std::vector<double> TrsmRefReal(int side, int uplo, int trans, int diag, int m, int n,
                                       int lda, int ldb, double alpha,
                                       const std::vector<double>& A,
                                       const std::vector<double>& B) {
  const int k = (side == 0) ? m : n;
  std::vector<double> X((size_t)n * ldb, 0.0);
  auto elt = [&](int i, int j) -> double {
    int r, c;
    if (side == 0) { r = (trans == 0) ? i : j; c = (trans == 0) ? j : i; }
    else           { r = (trans == 0) ? j : i; c = (trans == 0) ? i : j; }
    return A[(size_t)r + (size_t)c * lda];
  };
  const bool forward = TrsmIsForward(side, uplo, trans);
  const int vecs = (side == 0) ? n : m;
  for (int v = 0; v < vecs; ++v) {
    const int len = k;
    const int stride = (side == 0) ? 1 : ldb;
    const double* src = (side == 0) ? &B[(size_t)v * ldb] : &B[v];
    std::vector<double> x(len);
    for (int i = 0; i < len; ++i) x[i] = src[(size_t)i * stride];
    if (forward) {
      for (int i = 0; i < len; ++i) {
        double sum = x[i];
        for (int j = 0; j < i; ++j) sum -= elt(i, j) * x[j];
        x[i] = sum / ((diag == 1) ? 1.0 : elt(i, i));
      }
    } else {
      for (int i = len - 1; i >= 0; --i) {
        double sum = x[i];
        for (int j = i + 1; j < len; ++j) sum -= elt(i, j) * x[j];
        x[i] = sum / ((diag == 1) ? 1.0 : elt(i, i));
      }
    }
    for (int i = 0; i < len; ++i) {
      double* dst = (side == 0) ? &X[(size_t)i + (size_t)v * ldb] : &X[(size_t)v + (size_t)i * ldb];
      *dst = alpha * x[i];
    }
  }
  return X;
}
inline std::vector<std::complex<double>> TrsmRefCplx(
    int side, int uplo, int trans, int diag, int m, int n, int lda, int ldb,
    const std::complex<double>& alpha, const std::vector<std::complex<double>>& A,
    const std::vector<std::complex<double>>& B, int conj_mode) {
  const int k = (side == 0) ? m : n;
  std::vector<std::complex<double>> X((size_t)n * ldb);
  auto elt = [&](int i, int j) -> std::complex<double> {
    int r, c;
    if (side == 0) { r = (trans == 0) ? i : j; c = (trans == 0) ? j : i; }
    else           { r = (trans == 0) ? j : i; c = (trans == 0) ? i : j; }
    std::complex<double> v = A[(size_t)r + (size_t)c * lda];
    if (trans == 2 && conj_mode) v = std::conj(v);
    return v;
  };
  const bool forward = TrsmIsForward(side, uplo, trans);
  const int vecs = (side == 0) ? n : m;
  for (int v = 0; v < vecs; ++v) {
    const int len = k;
    const int stride = (side == 0) ? 1 : ldb;
    const std::complex<double>* src = (side == 0) ? &B[(size_t)v * ldb] : &B[v];
    std::vector<std::complex<double>> x(len);
    for (int i = 0; i < len; ++i) x[i] = src[(size_t)i * stride];
    if (forward) {
      for (int i = 0; i < len; ++i) {
        std::complex<double> sum = x[i];
        for (int j = 0; j < i; ++j) sum -= elt(i, j) * x[j];
        x[i] = sum / ((diag == 1) ? std::complex<double>(1.0, 0.0) : elt(i, i));
      }
    } else {
      for (int i = len - 1; i >= 0; --i) {
        std::complex<double> sum = x[i];
        for (int j = i + 1; j < len; ++j) sum -= elt(i, j) * x[j];
        x[i] = sum / ((diag == 1) ? std::complex<double>(1.0, 0.0) : elt(i, i));
      }
    }
    for (int i = 0; i < len; ++i) {
      std::complex<double>* dst =
          (side == 0) ? &X[(size_t)i + (size_t)v * ldb] : &X[(size_t)v + (size_t)i * ldb];
      *dst = alpha * x[i];
    }
  }
  return X;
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
// 有效块提取（m×n 列主序、前导维 ldb → 紧凑 m*n）。
inline std::vector<double> ValidReal(const std::vector<double>& full, int m, int n, int ldb) {
  std::vector<double> o;
  o.reserve((size_t)m * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) o.push_back(full[(size_t)i + (size_t)j * ldb]);
  return o;
}
inline std::vector<std::complex<double>> ValidCplx(
    const std::vector<std::complex<double>>& full, int m, int n, int ldb) {
  std::vector<std::complex<double>> o;
  o.reserve((size_t)m * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) o.push_back(full[(size_t)i + (size_t)j * ldb]);
  return o;
}

// ── 被测符号函数指针 typedef（⚠ `(*)args` 不带外层括号 —— SA-0119 坑#5）──────────
#define TRSM_V2(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const T*, const T*, int, T*, int);
TRSM_V2(StrsmV2, float)
TRSM_V2(DtrsmV2, double)
TRSM_V2(CtrsmV2, cuComplex)
TRSM_V2(ZtrsmV2, cuDoubleComplex)
#undef TRSM_V2
#define TRSM_64(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const T*, const T*, int64_t, T*, int64_t);
TRSM_64(Strsm64, float)
TRSM_64(Dtrsm64, double)
TRSM_64(Ctrsm64, cuComplex)
TRSM_64(Ztrsm64, cuDoubleComplex)
#undef TRSM_64
#define TRSM_BAT(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const T*, const T* const*, int, T* const*, int, int);
TRSM_BAT(StrsmBat, float)
TRSM_BAT(DtrsmBat, double)
TRSM_BAT(CtrsmBat, cuComplex)
TRSM_BAT(ZtrsmBat, cuDoubleComplex)
#undef TRSM_BAT
#define TRSM_BAT64(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const T*, const T* const*, int64_t, T* const*, int64_t, int64_t);
TRSM_BAT64(StrsmBat64, float)
TRSM_BAT64(DtrsmBat64, double)
TRSM_BAT64(CtrsmBat64, cuComplex)
TRSM_BAT64(ZtrsmBat64, cuDoubleComplex)
#undef TRSM_BAT64
// v1（cublas.h：char 参数、无 handle、alpha 传值、void 返回）。
using StrsmV1Fn = void (*)(char, char, char, char, int, int, float, const float*, int, float*, int);
using DtrsmV1Fn = void (*)(char, char, char, char, int, int, double, const double*, int, double*, int);
using CtrsmV1Fn = void (*)(char, char, char, char, int, int, cuComplex, const cuComplex*, int, cuComplex*, int);
using ZtrsmV1Fn = void (*)(char, char, char, char, int, int, cuDoubleComplex, const cuDoubleComplex*, int, cuDoubleComplex*, int);

// ⚠ 枚举直传（不钳制）—— 退化路由用例要传非法值（7/2/3…）探官方/准入行为；
//   钳制会把非法值变成合法值 → 产品正确本地 → 路由断言假败（本批自踩）。
inline cublasSideMode_t SideOf(int s) { return static_cast<cublasSideMode_t>(s); }
inline cublasFillMode_t UploOf(int u) { return static_cast<cublasFillMode_t>(u); }
inline cublasOperation_t TransOf(int t) { return static_cast<cublasOperation_t>(t); }
inline cublasDiagType_t DiagOf(int d) { return static_cast<cublasDiagType_t>(d); }

// ── 调用分派（fn = ProdSym/OffSym 的 void*；按类型 cast）─────────────────────────
inline cublasStatus_t CallV2(TrsmTestType t, void* fn, cublasHandle_t h, int side, int uplo,
                             int trans, int diag, int m, int n, const void* alpha, const void* A,
                             int lda, void* B, int ldb) {
  switch (t) {
    case kST: return ((StrsmV2Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const float*)alpha, (const float*)A, lda, (float*)B, ldb);
    case kDT: return ((DtrsmV2Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const double*)alpha, (const double*)A, lda, (double*)B, ldb);
    case kCT: return ((CtrsmV2Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const cuComplex*)alpha, (const cuComplex*)A, lda, (cuComplex*)B, ldb);
    default:  return ((ZtrsmV2Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const cuDoubleComplex*)alpha, (const cuDoubleComplex*)A, lda, (cuDoubleComplex*)B, ldb);
  }
}
inline cublasStatus_t CallV64(TrsmTestType t, void* fn, cublasHandle_t h, int side, int uplo,
                              int trans, int diag, int64_t m, int64_t n, const void* alpha,
                              const void* A, int64_t lda, void* B, int64_t ldb) {
  switch (t) {
    case kST: return ((Strsm64Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const float*)alpha, (const float*)A, lda, (float*)B, ldb);
    case kDT: return ((Dtrsm64Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const double*)alpha, (const double*)A, lda, (double*)B, ldb);
    case kCT: return ((Ctrsm64Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const cuComplex*)alpha, (const cuComplex*)A, lda, (cuComplex*)B, ldb);
    default:  return ((Ztrsm64Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const cuDoubleComplex*)alpha, (const cuDoubleComplex*)A, lda, (cuDoubleComplex*)B, ldb);
  }
}
inline cublasStatus_t CallBat(TrsmTestType t, void* fn, cublasHandle_t h, int side, int uplo,
                              int trans, int diag, int m, int n, const void* alpha,
                              const void* Aarray, int lda, void* Barray, int ldb, int batch) {
  switch (t) {
    case kST: return ((StrsmBatFn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const float*)alpha, (const float* const*)Aarray, lda, (float* const*)Barray, ldb, batch);
    case kDT: return ((DtrsmBatFn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const double*)alpha, (const double* const*)Aarray, lda, (double* const*)Barray, ldb, batch);
    case kCT: return ((CtrsmBatFn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const cuComplex*)alpha, (const cuComplex* const*)Aarray, lda, (cuComplex* const*)Barray, ldb, batch);
    default:  return ((ZtrsmBatFn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const cuDoubleComplex*)alpha, (const cuDoubleComplex* const*)Aarray, lda, (cuDoubleComplex* const*)Barray, ldb, batch);
  }
}
inline cublasStatus_t CallBat64(TrsmTestType t, void* fn, cublasHandle_t h, int side, int uplo,
                                int trans, int diag, int64_t m, int64_t n, const void* alpha,
                                const void* Aarray, int64_t lda, void* Barray, int64_t ldb,
                                int64_t batch) {
  switch (t) {
    case kST: return ((StrsmBat64Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const float*)alpha, (const float* const*)Aarray, lda, (float* const*)Barray, ldb, batch);
    case kDT: return ((DtrsmBat64Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const double*)alpha, (const double* const*)Aarray, lda, (double* const*)Barray, ldb, batch);
    case kCT: return ((CtrsmBat64Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const cuComplex*)alpha, (const cuComplex* const*)Aarray, lda, (cuComplex* const*)Barray, ldb, batch);
    default:  return ((ZtrsmBat64Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const cuDoubleComplex*)alpha, (const cuDoubleComplex* const*)Aarray, lda, (cuDoubleComplex* const*)Barray, ldb, batch);
  }
}
inline void CallV1(TrsmTestType t, void* fn, char side, char uplo, char trans, char diag, int m,
                   int n, const void* alpha, const void* A, int lda, void* B, int ldb) {
  switch (t) {
    case kST: ((StrsmV1Fn)fn)(side, uplo, trans, diag, m, n, *(const float*)alpha, (const float*)A, lda, (float*)B, ldb); break;
    case kDT: ((DtrsmV1Fn)fn)(side, uplo, trans, diag, m, n, *(const double*)alpha, (const double*)A, lda, (double*)B, ldb); break;
    case kCT: ((CtrsmV1Fn)fn)(side, uplo, trans, diag, m, n, *(const cuComplex*)alpha, (const cuComplex*)A, lda, (cuComplex*)B, ldb); break;
    default:  ((ZtrsmV1Fn)fn)(side, uplo, trans, diag, m, n, *(const cuDoubleComplex*)alpha, (const cuDoubleComplex*)A, lda, (cuDoubleComplex*)B, ldb); break;
  }
}

std::string SymName(TrsmTestType t, const char* suffix) {
  return std::string("cublas") + TypeName(t) + suffix;
}

// ── 装置：A/B 打包上传 + 读回（分配宽度 = 读回宽度，坑#3）─────────────────────────
struct TrsmRig {
  int m = 0, n = 0, k = 0, lda = 0, ldb = 0;
  int a_elems = 0, b_elems = 0;
  DevBuf aBuf, bBuf;
  std::vector<char> aSrc, bSrc;

  bool Setup(TrsmTestType t, int side, int uplo, int m_, int n_, int lda_, int ldb_,
             uint64_t seedA, uint64_t seedB) {
    m = m_; n = n_; k = (side == 0) ? m_ : n_; lda = lda_; ldb = ldb_;
    a_elems = k * lda;
    b_elems = n * ldb;
    if (TypeIsCplx(t)) {
      std::vector<std::complex<double>> Ac, Bc;
      GenTriCplx(k, lda, uplo, seedA, &Ac);
      GenMatCplx(m, n, ldb, seedB, &Bc);
      aSrc = PackCplx(t, Ac);
      bSrc = PackCplx(t, Bc);
    } else {
      std::vector<double> Ad, Bd;
      GenTriReal(k, lda, uplo, seedA, &Ad);
      GenMatReal(m, n, ldb, seedB, &Bd);
      aSrc = PackReal(t, Ad);
      bSrc = PackReal(t, Bd);
    }
    return aBuf.Put(aSrc.data(), aSrc.size()) && bBuf.Put(bSrc.data(), bSrc.size());
  }
  void ResetB() { bBuf.Put(bSrc.data(), bSrc.size()); }
  std::vector<double> ReadBReal(TrsmTestType t) const {
    std::vector<char> raw((size_t)b_elems * TypeElemSize(t), 0);
    bBuf.Get(raw.data(), raw.size());
    return DecodeReal(t, raw, b_elems);
  }
  std::vector<std::complex<double>> ReadBCplx(TrsmTestType t) const {
    std::vector<char> raw((size_t)b_elems * TypeElemSize(t), 0);
    bBuf.Get(raw.data(), raw.size());
    return DecodeCplx(t, raw, b_elems);
  }
};

// ── 退化路由小工具：产物/官方同输入 → rc 一致 + 指定原因计数 +1 + local 不动 ────
void RunRoute(const TrsmHooks& hooks, const char* name, int reason,
              const std::function<cublasStatus_t()>& prod_call,
              const std::function<cublasStatus_t()>& off_call, int* failures) {
  const TrsmSnapshot before = SnapshotHooks(hooks);
  const cublasStatus_t rc_p = prod_call();
  const cublasStatus_t rc_o = off_call();
  const TrsmSnapshot after = SnapshotHooks(hooks);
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
// 用例 1：trsm v2/_v2_64 容差（4 类型 × side×uplo×trans×diag 代表组合；
//         产物 vs CPU 参照 + vs 官方 + 跨运行逐位自洽 + 钩子 Δ）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsmFamily, V2Tolerance) {
  TrsmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  // 代表组合：side(L/R) × trans(N/T/C) × uplo/diag 交替（6 组合/类型 ——
  // 全 24 组合由 sem 探针承担；单测取判别性代表）。
  const int combos[6][4] = {
      {0, 0, 0, 0},  // L U N NON_UNIT（前代）
      {0, 1, 1, 1},  // U T UNIT（前代 · UNIT）
      {0, 0, 2, 0},  // L C NON_UNIT（回代 · 复数共轭转置）
      {1, 1, 0, 1},  // R U N UNIT（side=R 前代）
      {1, 0, 1, 0},  // R L T NON_UNIT（side=R 回代）
      {1, 1, 2, 1},  // R U C UNIT（side=R 共轭 · UNIT）
  };
  const int m = 4, n = 3;
  for (int t = 0; t < 4; ++t) {
    const TrsmTestType tt = static_cast<TrsmTestType>(t);
    for (int ci = 0; ci < 6; ++ci) {
      const int side = combos[ci][0], uplo = combos[ci][1], trans = combos[ci][2],
                diag = combos[ci][3];
      const int k = (side == 0) ? m : n;
      const int lda = k + 1, ldb = m + 1;
      TrsmRig rig;
      if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, 100u + (uint64_t)t * 10u + (uint64_t)ci,
                     900u + (uint64_t)t * 10u + (uint64_t)ci)) {
        ++failures;
        continue;
      }
      // alpha（host 标量；复数非平凡值）。
      float af = 2.0f;
      double ad = 2.0;
      cuComplex ac = CF(1.5f, -0.5f);
      cuDoubleComplex az = CZ(1.5, -0.5);
      const void* alpha = (tt == kST) ? (const void*)&af : (tt == kDT) ? (const void*)&ad
                        : (tt == kCT) ? (const void*)&ac : (const void*)&az;
      const std::string sname = SymName(tt, "trsm_v2");
      void* prod = ProdSym(sname.c_str());
      void* off = OffSym(sname.c_str());
      if (!prod || !off) { ++failures; continue; }

      // 产物 v2。
      const cublasStatus_t rc_p =
          CallV2(tt, prod, h, side, uplo, trans, diag, m, n, alpha, DPc(rig.aBuf.ptr), lda,
                 DPw(rig.bBuf.ptr), ldb);
      SyncDefault();  // launch → sync → 读回（LU/QR 坑#5 模板）
      std::vector<char> rawP((size_t)rig.b_elems * TypeElemSize(tt), 0);
      rig.bBuf.Get(rawP.data(), rawP.size());
      ++prod_calls;
      // 官方 v2（独立缓冲：重传 B）。
      rig.ResetB();
      const cublasStatus_t rc_o =
          CallV2(tt, off, h, side, uplo, trans, diag, m, n, alpha, DPc(rig.aBuf.ptr), lda,
                 DPw(rig.bBuf.ptr), ldb);
      SyncDefault();
      std::vector<char> rawO((size_t)rig.b_elems * TypeElemSize(tt), 0);
      rig.bBuf.Get(rawO.data(), rawO.size());

      if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
        ++failures;
        std::fprintf(stderr, "    [v2 %s side%d uplo%d trans%d diag%d] rc 产物=%d 官方=%d\n",
                     TypeName(tt), side, uplo, trans, diag, (int)rc_p, (int)rc_o);
        continue;
      }
      // A 只读（产物调用后 A 不变 —— inplace 探针性质）。
      // （A 快照在 rig.aSrc；读回比对。）
      std::vector<char> aAfter((size_t)rig.a_elems * TypeElemSize(tt), 0);
      rig.aBuf.Get(aAfter.data(), aAfter.size());
      if (aAfter != rig.aSrc) {
        ++failures;
        std::fprintf(stderr, "    [v2 %s] A 被写（应只读）\n", TypeName(tt));
      }

      const double rtol = TypeRtol(tt);
      // vs CPU 参照 + vs 官方（有效块）。
      if (TypeIsCplx(tt)) {
        const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
        const std::vector<std::complex<double>> srcB = DecodeCplx(tt, rig.bSrc, rig.b_elems);
        const std::complex<double> alphaC(1.5, -0.5);
        const std::vector<std::complex<double>> ref = TrsmRefCplx(
            side, uplo, trans, diag, m, n, lda, ldb, alphaC, srcA, srcB, 1);
        const std::vector<std::complex<double>> gotP =
            ValidCplx(DecodeCplx(tt, rawP, rig.b_elems), m, n, ldb);
        const std::vector<std::complex<double>> gotO =
            ValidCplx(DecodeCplx(tt, rawO, rig.b_elems), m, n, ldb);
        const std::vector<std::complex<double>> refV = ValidCplx(ref, m, n, ldb);
        const double eRef = RelErrCplx(gotP, refV);
        const double eOff = RelErrCplx(gotP, gotO);
        if (!(eRef <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [v2 %s side%d uplo%d trans%d diag%d vs ref] e=%.3e\n",
                       TypeName(tt), side, uplo, trans, diag, eRef);
        }
        if (!(eOff <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [v2 %s side%d uplo%d trans%d diag%d vs off] e=%.3e\n",
                       TypeName(tt), side, uplo, trans, diag, eOff);
        }
      } else {
        const std::vector<double> srcA = DecodeReal(tt, rig.aSrc, rig.a_elems);
        const std::vector<double> srcB = DecodeReal(tt, rig.bSrc, rig.b_elems);
        const std::vector<double> ref =
            TrsmRefReal(side, uplo, trans, diag, m, n, lda, ldb, 2.0, srcA, srcB);
        const std::vector<double> gotP = ValidReal(DecodeReal(tt, rawP, rig.b_elems), m, n, ldb);
        const std::vector<double> gotO = ValidReal(DecodeReal(tt, rawO, rig.b_elems), m, n, ldb);
        const std::vector<double> refV = ValidReal(ref, m, n, ldb);
        const double eRef = RelErrReal(gotP, refV);
        const double eOff = RelErrReal(gotP, gotO);
        if (!(eRef <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [v2 %s side%d uplo%d trans%d diag%d vs ref] e=%.3e\n",
                       TypeName(tt), side, uplo, trans, diag, eRef);
        }
        if (!(eOff <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [v2 %s side%d uplo%d trans%d diag%d vs off] e=%.3e\n",
                       TypeName(tt), side, uplo, trans, diag, eOff);
        }
      }

      // _v2_64 与 v2 逐位一致（同输入 → 同输出）。
      rig.ResetB();
      const cublasStatus_t rc_64 =
          CallV64(tt, ProdSym(SymName(tt, "trsm_v2_64").c_str()), h, side, uplo, trans, diag, m, n,
                  alpha, DPc(rig.aBuf.ptr), lda, DPw(rig.bBuf.ptr), ldb);
      SyncDefault();
      std::vector<char> raw64((size_t)rig.b_elems * TypeElemSize(tt), 0);
      rig.bBuf.Get(raw64.data(), raw64.size());
      ++prod_calls;
      if (rc_64 != CUBLAS_STATUS_SUCCESS || raw64 != rawP) {
        ++failures;
        std::fprintf(stderr, "    [v2_64 %s side%d uplo%d trans%d diag%d] 与 v2 不逐位一致\n",
                     TypeName(tt), side, uplo, trans, diag);
      }

      // 跨运行逐位自洽（重传 B → 再调产物 → 逐位一致）。
      rig.ResetB();
      CallV2(tt, prod, h, side, uplo, trans, diag, m, n, alpha, DPc(rig.aBuf.ptr), lda,
             DPw(rig.bBuf.ptr), ldb);
      SyncDefault();
      std::vector<char> rawP2((size_t)rig.b_elems * TypeElemSize(tt), 0);
      rig.bBuf.Get(rawP2.data(), rawP2.size());
      ++prod_calls;
      if (rawP != rawP2) {
        ++failures;
        std::fprintf(stderr, "    [v2 %s side%d uplo%d trans%d diag%d] 跨运行自洽失败\n",
                     TypeName(tt), side, uplo, trans, diag);
      }
    }
  }
  // 钩子 Δ：4 类型 × 6 组合 × 3 产物调用（v2 + _64 + 自洽）= 72 local；分类型各 18。
  const TrsmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 72 || snap.s != 18 || snap.d != 18 || snap.c != 18 || snap.z != 18) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 72/18/18/18/18）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 2：trsm Batched/_64 容差（4 类型 × batch=3；vs CPU 参照 + vs 官方 +
//         Batched_64 ≡ Batched 逐位 + 自洽 + 钩子 Δ）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsmFamily, BatchedTolerance) {
  TrsmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  const int m = 4, n = 3, batch = 3;
  const int side = 0, uplo = 0, trans = 0, diag = 0;  // 代表组合（L U N NON_UNIT）
  const int k = m, lda = k + 1, ldb = m + 1;
  const int es = 0;  // 占位（下面按类型算）
  (void)es;
  for (int t = 0; t < 4; ++t) {
    const TrsmTestType tt = static_cast<TrsmTestType>(t);
    const int elemSize = TypeElemSize(tt);
    // batch 个独立矩阵（连续设备缓冲 + 指针数组）。
    std::vector<char> aAll, bAll;
    std::vector<uintptr_t> aPtrs(batch, 0), bPtrs(batch, 0);
    for (int b = 0; b < batch; ++b) {
      TrsmRig rig;
      if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, 200u + (uint64_t)b, 300u + (uint64_t)b)) {
        ++failures;
        continue;
      }
      aAll.insert(aAll.end(), rig.aSrc.begin(), rig.aSrc.end());
      bAll.insert(bAll.end(), rig.bSrc.begin(), rig.bSrc.end());
    }
    DevBuf aBuf, bBuf, aArr, bArr;
    if (!aBuf.Put(aAll.data(), aAll.size()) || !bBuf.Put(bAll.data(), bAll.size())) {
      ++failures;
      continue;
    }
    for (int b = 0; b < batch; ++b) {
      aPtrs[b] = static_cast<uintptr_t>(aBuf.ptr) + (size_t)b * k * lda * elemSize;
      bPtrs[b] = static_cast<uintptr_t>(bBuf.ptr) + (size_t)b * n * ldb * elemSize;
    }
    if (!aArr.Put(aPtrs.data(), (size_t)batch * sizeof(uintptr_t)) ||
        !bArr.Put(bPtrs.data(), (size_t)batch * sizeof(uintptr_t))) {
      ++failures;
      continue;
    }
    float af = 2.0f;
    double ad = 2.0;
    cuComplex ac = CF(1.5f, -0.5f);
    cuDoubleComplex az = CZ(1.5, -0.5);
    const void* alpha = (tt == kST) ? (const void*)&af : (tt == kDT) ? (const void*)&ad
                      : (tt == kCT) ? (const void*)&ac : (const void*)&az;

    // 产物 Batched。
    const std::string sname = SymName(tt, "trsmBatched");
    void* prod = ProdSym(sname.c_str());
    void* off = OffSym(sname.c_str());
    if (!prod || !off) { ++failures; continue; }
    const cublasStatus_t rc_p =
        CallBat(tt, prod, h, side, uplo, trans, diag, m, n, alpha, DPc(aArr.ptr), lda,
                DPw(bArr.ptr), ldb, batch);
    SyncDefault();
    std::vector<char> outP((size_t)batch * n * ldb * elemSize, 0);
    bBuf.Get(outP.data(), outP.size());
    ++prod_calls;
    // 官方 Batched（独立 B）。
    DevBuf bBuf2, bArr2;
    std::vector<uintptr_t> bPtrs2(batch, 0);
    if (!bBuf2.Put(bAll.data(), bAll.size())) { ++failures; continue; }
    for (int b = 0; b < batch; ++b)
      bPtrs2[b] = static_cast<uintptr_t>(bBuf2.ptr) + (size_t)b * n * ldb * elemSize;
    if (!bArr2.Put(bPtrs2.data(), (size_t)batch * sizeof(uintptr_t))) { ++failures; continue; }
    const cublasStatus_t rc_o =
        CallBat(tt, off, h, side, uplo, trans, diag, m, n, alpha, DPc(aArr.ptr), lda,
                DPw(bArr2.ptr), ldb, batch);
    SyncDefault();
    std::vector<char> outO((size_t)batch * n * ldb * elemSize, 0);
    bBuf2.Get(outO.data(), outO.size());
    // Batched_64（独立 B）。
    DevBuf bBuf3, bArr3;
    std::vector<uintptr_t> bPtrs3(batch, 0);
    if (!bBuf3.Put(bAll.data(), bAll.size())) { ++failures; continue; }
    for (int b = 0; b < batch; ++b)
      bPtrs3[b] = static_cast<uintptr_t>(bBuf3.ptr) + (size_t)b * n * ldb * elemSize;
    if (!bArr3.Put(bPtrs3.data(), (size_t)batch * sizeof(uintptr_t))) { ++failures; continue; }
    const cublasStatus_t rc_64 =
        CallBat64(tt, ProdSym(SymName(tt, "trsmBatched_64").c_str()), h, side, uplo, trans, diag,
                  m, n, alpha, DPc(aArr.ptr), lda, DPw(bArr3.ptr), ldb, batch);
    SyncDefault();
    std::vector<char> out64((size_t)batch * n * ldb * elemSize, 0);
    bBuf3.Get(out64.data(), out64.size());
    ++prod_calls;

    if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS ||
        rc_64 != CUBLAS_STATUS_SUCCESS) {
      ++failures;
      std::fprintf(stderr, "    [bat %s] rc 产物=%d 官方=%d _64=%d\n", TypeName(tt), (int)rc_p,
                   (int)rc_o, (int)rc_64);
      continue;
    }
    // Batched_64 ≡ Batched 逐位（var264/bat 探针性质）。
    if (out64 != outP) {
      ++failures;
      std::fprintf(stderr, "    [bat %s] _64 与 Batched 不逐位一致\n", TypeName(tt));
    }
    // 逐矩阵 vs CPU 参照 + vs 官方。
    const double rtol = TypeRtol(tt);
    for (int b = 0; b < batch; ++b) {
      const size_t off = (size_t)b * n * ldb * elemSize;
      TrsmRig rig;
      rig.Setup(tt, side, uplo, m, n, lda, ldb, 200u + (uint64_t)b, 300u + (uint64_t)b);
      if (TypeIsCplx(tt)) {
        const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
        const std::vector<std::complex<double>> srcB = DecodeCplx(tt, rig.bSrc, rig.b_elems);
        const std::vector<std::complex<double>> ref = TrsmRefCplx(
            side, uplo, trans, diag, m, n, lda, ldb, std::complex<double>(1.5, -0.5), srcA, srcB, 1);
        std::vector<char> oneP(outP.begin() + off, outP.begin() + off + (size_t)n * ldb * elemSize);
        std::vector<char> oneO(outO.begin() + off, outO.begin() + off + (size_t)n * ldb * elemSize);
        const std::vector<std::complex<double>> gotP =
            ValidCplx(DecodeCplx(tt, oneP, (size_t)n * ldb), m, n, ldb);
        const std::vector<std::complex<double>> gotO =
            ValidCplx(DecodeCplx(tt, oneO, (size_t)n * ldb), m, n, ldb);
        const std::vector<std::complex<double>> refV = ValidCplx(ref, m, n, ldb);
        if (!(RelErrCplx(gotP, refV) <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [bat %s b%d vs ref] e=%.3e\n", TypeName(tt), b,
                       RelErrCplx(gotP, refV));
        }
        if (!(RelErrCplx(gotP, gotO) <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [bat %s b%d vs off] e=%.3e\n", TypeName(tt), b,
                       RelErrCplx(gotP, gotO));
        }
      } else {
        const std::vector<double> srcA = DecodeReal(tt, rig.aSrc, rig.a_elems);
        const std::vector<double> srcB = DecodeReal(tt, rig.bSrc, rig.b_elems);
        const std::vector<double> ref =
            TrsmRefReal(side, uplo, trans, diag, m, n, lda, ldb, 2.0, srcA, srcB);
        std::vector<char> oneP(outP.begin() + off, outP.begin() + off + (size_t)n * ldb * elemSize);
        std::vector<char> oneO(outO.begin() + off, outO.begin() + off + (size_t)n * ldb * elemSize);
        const std::vector<double> gotP = ValidReal(DecodeReal(tt, oneP, (size_t)n * ldb), m, n, ldb);
        const std::vector<double> gotO = ValidReal(DecodeReal(tt, oneO, (size_t)n * ldb), m, n, ldb);
        const std::vector<double> refV = ValidReal(ref, m, n, ldb);
        if (!(RelErrReal(gotP, refV) <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [bat %s b%d vs ref] e=%.3e\n", TypeName(tt), b,
                       RelErrReal(gotP, refV));
        }
        if (!(RelErrReal(gotP, gotO) <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [bat %s b%d vs off] e=%.3e\n", TypeName(tt), b,
                       RelErrReal(gotP, gotO));
        }
      }
    }
    // 跨运行逐位自洽（重传 B → 再调产物 Batched → 逐位一致）。
    bBuf.Put(bAll.data(), bAll.size());
    CallBat(tt, prod, h, side, uplo, trans, diag, m, n, alpha, DPc(aArr.ptr), lda, DPw(bArr.ptr),
            ldb, batch);
    SyncDefault();
    std::vector<char> outP2((size_t)batch * n * ldb * elemSize, 0);
    bBuf.Get(outP2.data(), outP2.size());
    ++prod_calls;
    if (outP != outP2) {
      ++failures;
      std::fprintf(stderr, "    [bat %s] 跨运行自洽失败\n", TypeName(tt));
    }
  }
  // 钩子 Δ：4 类型 × 3 产物调用（Batched + _64 + 自洽）= 12 local；分类型各 3。
  const TrsmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 12 || snap.s != 3 || snap.d != 3 || snap.c != 3 || snap.z != 3) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 12/3/3/3/3）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 3：复数 trans=C 双解释对照（产物 vs 官方 + vs conj 参考 err≈0 +
//         vs noconj 参考 err 大 —— SA-0121 geru 教训的值级对照）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsmFamily, CplxTransC) {
  TrsmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  const int m = 4, n = 3;
  for (int t = 2; t < 4; ++t) {  // C/Z
    const TrsmTestType tt = static_cast<TrsmTestType>(t);
    for (int side = 0; side < 2; ++side) {
      for (int uplo = 0; uplo < 2; ++uplo) {
        const int trans = 2, diag = (side + uplo) % 2;
        const int k = (side == 0) ? m : n;
        const int lda = k + 1, ldb = m + 1;
        TrsmRig rig;
        if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, 400u + (uint64_t)t * 10u + (uint64_t)side * 2u + (uint64_t)uplo,
                       500u + (uint64_t)t)) {
          ++failures;
          continue;
        }
        cuComplex ac = CF(1.5f, -0.5f);
        cuDoubleComplex az = CZ(1.5, -0.5);
        const void* alpha = (tt == kCT) ? (const void*)&ac : (const void*)&az;
        const std::string sname = SymName(tt, "trsm_v2");
        void* prod = ProdSym(sname.c_str());
        void* off = OffSym(sname.c_str());
        if (!prod || !off) { ++failures; continue; }
        const cublasStatus_t rc_p =
            CallV2(tt, prod, h, side, uplo, trans, diag, m, n, alpha, DPc(rig.aBuf.ptr), lda,
                   DPw(rig.bBuf.ptr), ldb);
        SyncDefault();
        std::vector<char> rawP((size_t)rig.b_elems * TypeElemSize(tt), 0);
        rig.bBuf.Get(rawP.data(), rawP.size());
        ++prod_calls;
        rig.ResetB();
        const cublasStatus_t rc_o =
            CallV2(tt, off, h, side, uplo, trans, diag, m, n, alpha, DPc(rig.aBuf.ptr), lda,
                   DPw(rig.bBuf.ptr), ldb);
        SyncDefault();
        std::vector<char> rawO((size_t)rig.b_elems * TypeElemSize(tt), 0);
        rig.bBuf.Get(rawO.data(), rawO.size());
        if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
          ++failures;
          std::fprintf(stderr, "    [transC %s side%d uplo%d] rc 产物=%d 官方=%d\n", TypeName(tt),
                       side, uplo, (int)rc_p, (int)rc_o);
          continue;
        }
        // 双解释。
        const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
        const std::vector<std::complex<double>> srcB = DecodeCplx(tt, rig.bSrc, rig.b_elems);
        const std::complex<double> alphaC(1.5, -0.5);
        const std::vector<std::complex<double>> refConj =
            TrsmRefCplx(side, uplo, trans, diag, m, n, lda, ldb, alphaC, srcA, srcB, 1);
        const std::vector<std::complex<double>> refNo =
            TrsmRefCplx(side, uplo, trans, diag, m, n, lda, ldb, alphaC, srcA, srcB, 0);
        const std::vector<std::complex<double>> gotP =
            ValidCplx(DecodeCplx(tt, rawP, rig.b_elems), m, n, ldb);
        const std::vector<std::complex<double>> gotO =
            ValidCplx(DecodeCplx(tt, rawO, rig.b_elems), m, n, ldb);
        const double eConj = RelErrCplx(gotP, ValidCplx(refConj, m, n, ldb));
        const double eNo = RelErrCplx(gotP, ValidCplx(refNo, m, n, ldb));
        const double eOff = RelErrCplx(gotP, gotO);
        const double rtol = TypeRtol(tt);
        if (!(eConj <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [transC %s side%d uplo%d vs conj] e=%.3e\n", TypeName(tt),
                       side, uplo, eConj);
        }
        if (!(eNo > 100 * rtol)) {
          ++failures;
          std::fprintf(stderr, "    [transC %s side%d uplo%d] noconj 未分离（e=%.3e —— 判别失败）\n",
                       TypeName(tt), side, uplo, eNo);
        }
        if (!(eOff <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [transC %s side%d uplo%d vs off] e=%.3e\n", TypeName(tt),
                       side, uplo, eOff);
        }
      }
    }
  }
  // 钩子 Δ：2 类型 × 2 side × 2 uplo × 1 产物调用 = 8 local；C/Z 各 4。
  const TrsmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 8 || snap.c != 4 || snap.z != 4) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu c=%llu z=%llu（期望 8/4/4）\n", snap.local,
                 snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 4：alpha 语义（=0 良态 → X 全零精确；=NaN → 全 NaN〔产物+官方〕；
//         =±inf → 只断言 rc 一致〔组成差异诚实标注〕）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsmFamily, AlphaSemantics) {
  TrsmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  const int m = 4, n = 3, side = 0, uplo = 0, trans = 0, diag = 0;
  const int k = m, lda = k + 1, ldb = m + 1;
  for (int t = 0; t < 4; ++t) {
    const TrsmTestType tt = static_cast<TrsmTestType>(t);
    const std::string sname = SymName(tt, "trsm_v2");
    void* prod = ProdSym(sname.c_str());
    void* off = OffSym(sname.c_str());
    if (!prod || !off) { ++failures; continue; }

    // (1) alpha=0 良态 → X 全零（精确；产物 + 官方）。
    {
      TrsmRig rig;
      if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, 600u + (uint64_t)t, 601u + (uint64_t)t)) {
        ++failures;
        continue;
      }
      float zf = 0.0f; double zd = 0.0; cuComplex zc = CF(0, 0); cuDoubleComplex zz = CZ(0, 0);
      const void* alpha = (tt == kST) ? (const void*)&zf : (tt == kDT) ? (const void*)&zd
                        : (tt == kCT) ? (const void*)&zc : (const void*)&zz;
      const cublasStatus_t rc_p =
          CallV2(tt, prod, h, side, uplo, trans, diag, m, n, alpha, DPc(rig.aBuf.ptr), lda,
                 DPw(rig.bBuf.ptr), ldb);
      SyncDefault();
      ++prod_calls;
      rig.ResetB();
      CallV2(tt, off, h, side, uplo, trans, diag, m, n, alpha, DPc(rig.aBuf.ptr), lda,
             DPw(rig.bBuf.ptr), ldb);
      SyncDefault();
      if (rc_p != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
      // 有效块全零。
      bool allZero = true;
      if (TypeIsCplx(tt)) {
        const std::vector<std::complex<double>> got =
            ValidCplx(rig.ReadBCplx(tt), m, n, ldb);
        for (const auto& v : got)
          if (v.real() != 0.0 || v.imag() != 0.0) allZero = false;
      } else {
        const std::vector<double> got = ValidReal(rig.ReadBReal(tt), m, n, ldb);
        for (double v : got)
          if (v != 0.0) allZero = false;
      }
      if (!allZero) {
        ++failures;
        std::fprintf(stderr, "    [alpha0 %s] X 非全零（官方行为：全零 —— alpha0 探针）\n",
                     TypeName(tt));
      }
    }
    // (2) alpha=NaN → 全 NaN（产物 + 官方 —— alphaspec 探针钉死官方全 NaN）。
    {
      TrsmRig rig;
      if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, 610u + (uint64_t)t, 611u + (uint64_t)t)) {
        ++failures;
        continue;
      }
      const float nanf = NanF();
      const double nad = NanD();
      cuComplex nc = CF(nanf, 0.0f);
      cuDoubleComplex nz = CZ(nad, 0.0);
      const void* alpha = (tt == kST) ? (const void*)&nanf : (tt == kDT) ? (const void*)&nad
                        : (tt == kCT) ? (const void*)&nc : (const void*)&nz;
      const cublasStatus_t rc_p =
          CallV2(tt, prod, h, side, uplo, trans, diag, m, n, alpha, DPc(rig.aBuf.ptr), lda,
                 DPw(rig.bBuf.ptr), ldb);
      SyncDefault();
      ++prod_calls;
      if (rc_p != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
      bool allNan = true;
      if (TypeIsCplx(tt)) {
        const std::vector<std::complex<double>> got =
            ValidCplx(rig.ReadBCplx(tt), m, n, ldb);
        for (const auto& v : got)
          if (!std::isnan(v.real()) && !std::isnan(v.imag())) allNan = false;
      } else {
        const std::vector<double> got = ValidReal(rig.ReadBReal(tt), m, n, ldb);
        for (double v : got)
          if (!std::isnan(v)) allNan = false;
      }
      if (!allNan) {
        ++failures;
        std::fprintf(stderr, "    [alphaNaN %s] X 非全 NaN\n", TypeName(tt));
      }
    }
    // (3) alpha=±inf → 只断言 rc 一致（inf/nan 组成与官方不同 —— 诚实差异；
    //     产物 solve-then-scale 全 ±inf；官方混合组成 —— alphaspec 探针钉死）。
    {
      TrsmRig rig;
      if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, 620u + (uint64_t)t, 621u + (uint64_t)t)) {
        ++failures;
        continue;
      }
      const float pinf = InfF();
      const double pid = InfD();
      cuComplex pc = CF(pinf, 0.0f);
      cuDoubleComplex pz = CZ(pid, 0.0);
      const void* alpha = (tt == kST) ? (const void*)&pinf : (tt == kDT) ? (const void*)&pid
                        : (tt == kCT) ? (const void*)&pc : (const void*)&pz;
      const cublasStatus_t rc_p =
          CallV2(tt, prod, h, side, uplo, trans, diag, m, n, alpha, DPc(rig.aBuf.ptr), lda,
                 DPw(rig.bBuf.ptr), ldb);
      SyncDefault();
      ++prod_calls;
      rig.ResetB();
      const cublasStatus_t rc_o =
          CallV2(tt, off, h, side, uplo, trans, diag, m, n, alpha, DPc(rig.aBuf.ptr), lda,
                 DPw(rig.bBuf.ptr), ldb);
      SyncDefault();
      if (rc_p != rc_o) {
        ++failures;
        std::fprintf(stderr, "    [alphaInf %s] rc 不一致：产物=%d 官方=%d\n", TypeName(tt),
                     (int)rc_p, (int)rc_o);
      }
    }
  }
  // 钩子 Δ：4 类型 × 3 产物调用 = 12 local；分类型各 3。
  const TrsmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 12 || snap.s != 3 || snap.d != 3 || snap.c != 3 || snap.z != 3) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu（期望 12）\n", snap.local);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 5：DEVICE 指针模式 → 转发（hybrid 正常面，非 EP）：pointer_mode 计数 +1 +
//         local 不动 + rc 一致；恢复 HOST 后本地上。⚠ alpha 设备缓冲（禁 host-stack）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsmFamily, PointerModeDeviceForward) {
  TrsmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int m = 4, n = 3, side = 0, uplo = 0, trans = 0, diag = 0;
  const int k = m, lda = k + 1, ldb = m + 1;
  SetPointerModeFn setMode = OffSetPointerMode();
  GetPointerModeFn getMode = OffGetPointerMode();
  if (!setMode || !getMode) {
    OffDestroy()(h);
    SKIP_TEST("SetPointerMode/GetPointerMode 不可用");
    return;
  }
  for (int t = 0; t < 4; ++t) {
    const TrsmTestType tt = static_cast<TrsmTestType>(t);
    TrsmRig rig;
    if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, 700u + (uint64_t)t, 701u + (uint64_t)t)) {
      ++failures;
      continue;
    }
    // alpha 设备缓冲（DEVICE 模式语义 —— 任务书红线：禁 host-stack 标量）。
    DevBuf aDev;
    float vf = 2.0f; double vd = 2.0; cuComplex vc = CF(1.5f, -0.5f); cuDoubleComplex vz = CZ(1.5, -0.5);
    const void* aHost = (tt == kST) ? (const void*)&vf : (tt == kDT) ? (const void*)&vd
                     : (tt == kCT) ? (const void*)&vc : (const void*)&vz;
    if (!aDev.Put(aHost, (size_t)TypeElemSize(tt))) { ++failures; continue; }
    // 设 DEVICE 模式（官方 handle —— 产物的准入读同一 handle 的指针模式）。
    if (setMode(h, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    cublasPointerMode_t mode = CUBLAS_POINTER_MODE_HOST;
    getMode(h, &mode);
    if (mode != CUBLAS_POINTER_MODE_DEVICE) { ++failures; continue; }

    const std::string sname = SymName(tt, "trsm_v2");
    void* prod = ProdSym(sname.c_str());
    void* off = OffSym(sname.c_str());
    if (!prod || !off) { ++failures; continue; }
    const TrsmSnapshot before = SnapshotHooks(hooks);
    const cublasStatus_t rc_p =
        CallV2(tt, prod, h, side, uplo, trans, diag, m, n, DPc(aDev.ptr), DPc(rig.aBuf.ptr),
               lda, DPw(rig.bBuf.ptr), ldb);
    SyncDefault();
    const cublasStatus_t rc_o =
        CallV2(tt, off, h, side, uplo, trans, diag, m, n, DPc(aDev.ptr), DPc(rig.aBuf.ptr),
               lda, DPw(rig.bBuf.ptr), ldb);
    SyncDefault();
    const TrsmSnapshot after = SnapshotHooks(hooks);
    if (rc_p != rc_o) {
      ++failures;
      std::fprintf(stderr, "    [ptrmode %s] rc 不一致：产物=%d 官方=%d\n", TypeName(tt),
                   (int)rc_p, (int)rc_o);
    }
    const unsigned long long dMode =
        after.reject[kTrsmRejectPointerMode] - before.reject[kTrsmRejectPointerMode];
    if (dMode != 1) {
      ++failures;
      std::fprintf(stderr, "    [ptrmode %s] pointer_mode 计数 Δ=%llu（期望 1）\n", TypeName(tt),
                   dMode);
    }
    if (after.local != before.local) {
      ++failures;
      std::fprintf(stderr, "    [ptrmode %s] local 动了（应转发不本地）\n", TypeName(tt));
    }
    // 恢复 HOST → 产物本地上（local +1）。
    setMode(h, CUBLAS_POINTER_MODE_HOST);
    rig.ResetB();
    const TrsmSnapshot before2 = SnapshotHooks(hooks);
    const cublasStatus_t rc_h =
        CallV2(tt, prod, h, side, uplo, trans, diag, m, n, aHost, DPc(rig.aBuf.ptr), lda,
               DPw(rig.bBuf.ptr), ldb);
    SyncDefault();
    const TrsmSnapshot after2 = SnapshotHooks(hooks);
    if (rc_h != CUBLAS_STATUS_SUCCESS || after2.local != before2.local + 1) {
      ++failures;
      std::fprintf(stderr, "    [ptrmode %s] 恢复 HOST 后未本地（rc=%d localΔ=%llu）\n",
                   TypeName(tt), (int)rc_h, after2.local - before2.local);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 6：退化路由（官方健康路径 → 转发 + 计数 + rc 一致 + local 不动）
//   ⚠ 排除 nullA/nullB/NULL 数组/条目（官方异步 fault 700 污染上下文 ——
//     隔离探针 deg_*/batdeg_* 覆盖）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsmFamily, ForwardDegenerateRouting) {
  TrsmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const TrsmTestType tt = kST;  // 代表类型（S；rc 行为 dtype 无关 —— deg_Z 抽查探针）
  const int m = 4, n = 3;
  const int k = m, lda0 = k + 1, ldb0 = m + 1;
  const std::string sname = SymName(tt, "trsm_v2");
  void* prod = ProdSym(sname.c_str());
  void* off = OffSym(sname.c_str());
  if (!prod || !off) { EXPECT_EQ(1, 0); OffDestroy()(h); return; }

  TrsmRig rig;
  if (!rig.Setup(tt, 0, 0, m, n, lda0, ldb0, 800u, 801u)) { EXPECT_EQ(1, 0); OffDestroy()(h); return; }
  float af = 1.0f;
  const void* alpha = (const void*)&af;
  const void* A = DPc(rig.aBuf.ptr);
  void* B = DPw(rig.bBuf.ptr);

  // 通用路由 case lambda。
  auto route = [&](const char* name, int reason, int side, int uplo, int trans, int diag, int mm,
                   int nn, int lda, int ldb, const void* a, void* b, const void* al,
                   cublasHandle_t hh) {
    RunRoute(hooks, name, reason,
             [&]() { return CallV2(tt, prod, hh, side, uplo, trans, diag, mm, nn, al, a, lda, b, ldb); },
             [&]() { return CallV2(tt, off, hh, side, uplo, trans, diag, mm, nn, al, a, lda, b, ldb); },
             &failures);
    SyncDefault();  // 每 case 后 sync（官方健康路径 sync=0；防异步残留 —— 坑#4 纪律）
  };

  route("side7", kTrsmRejectSideInvalid, 7, 0, 0, 0, m, n, lda0, ldb0, A, B, alpha, h);
  route("uplofull", kTrsmRejectUploInvalid, 0, 2, 0, 0, m, n, lda0, ldb0, A, B, alpha, h);
  route("uplo7", kTrsmRejectUploInvalid, 0, 7, 0, 0, m, n, lda0, ldb0, A, B, alpha, h);
  route("trans3", kTrsmRejectTransInvalid, 0, 0, 3, 0, m, n, lda0, ldb0, A, B, alpha, h);
  route("trans7", kTrsmRejectTransInvalid, 0, 0, 7, 0, m, n, lda0, ldb0, A, B, alpha, h);
  route("diag7", kTrsmRejectDiagInvalid, 0, 0, 0, 7, m, n, lda0, ldb0, A, B, alpha, h);
  route("diag2", kTrsmRejectDiagInvalid, 0, 0, 0, 2, m, n, lda0, ldb0, A, B, alpha, h);
  route("m0", kTrsmRejectShapeNonPositive, 0, 0, 0, 0, 0, n, lda0, ldb0, A, B, alpha, h);
  route("n0", kTrsmRejectShapeNonPositive, 0, 0, 0, 0, m, 0, lda0, ldb0, A, B, alpha, h);
  route("mneg", kTrsmRejectShapeNonPositive, 0, 0, 0, 0, -1, n, lda0, ldb0, A, B, alpha, h);
  route("nneg", kTrsmRejectShapeNonPositive, 0, 0, 0, 0, m, -1, lda0, ldb0, A, B, alpha, h);
  route("lda_small", kTrsmRejectLeadingDim, 0, 0, 0, 0, m, n, k - 1, ldb0, A, B, alpha, h);
  route("ldb_small", kTrsmRejectLeadingDim, 0, 0, 0, 0, m, n, lda0, m - 1, A, B, alpha, h);
  route("nullhandle", kTrsmRejectNullHandle, 0, 0, 0, 0, m, n, lda0, ldb0, A, B, alpha, nullptr);
  route("nullalpha", kTrsmRejectNullPointer, 0, 0, 0, 0, m, n, lda0, ldb0, A, B, nullptr, h);

  // batched batch0（官方 rc=0 no-op —— ≠ getrs 的 13；逐操作禁外推）。
  {
    const std::string bname = SymName(tt, "trsmBatched");
    void* bprod = ProdSym(bname.c_str());
    void* boff = OffSym(bname.c_str());
    if (bprod && boff) {
      DevBuf aArr, bArr;
      std::vector<uintptr_t> ap(1, static_cast<uintptr_t>(rig.aBuf.ptr));
      std::vector<uintptr_t> bp(1, static_cast<uintptr_t>(rig.bBuf.ptr));
      if (aArr.Put(ap.data(), 8) && bArr.Put(bp.data(), 8)) {
        RunRoute(hooks, "batch0", kTrsmRejectBatchNonPositive,
                 [&]() { return CallBat(tt, bprod, h, 0, 0, 0, 0, m, n, alpha, DPc(aArr.ptr), lda0, DPw(bArr.ptr), ldb0, 0); },
                 [&]() { return CallBat(tt, boff, h, 0, 0, 0, 0, m, n, alpha, DPc(aArr.ptr), lda0, DPw(bArr.ptr), ldb0, 0); },
                 &failures);
        SyncDefault();
      }
    }
  }
  // base 混叠 A==B（官方静默损坏 rc=0 → 转发忠实；断言 rc + 计数 + local 不动 +
  // 产物输出 == 官方输出〔都是官方算的〕逐位）。⚠ 产物/官方各自独立缓冲 ——
  // 共用缓冲会让第一次调用的输出（损坏的 B 覆写 A）成为第二次的输入 → 假不等。
  {
    DevBuf abP, abO;
    if (abP.Put(rig.aSrc.data(), rig.aSrc.size()) &&
        abO.Put(rig.aSrc.data(), rig.aSrc.size())) {
      const TrsmSnapshot before = SnapshotHooks(hooks);
      const cublasStatus_t rc_p =
          CallV2(tt, prod, h, 0, 0, 0, 0, m, n, alpha, DPc(abP.ptr), lda0, DPw(abP.ptr), ldb0);
      SyncDefault();
      std::vector<char> outP((size_t)rig.a_elems * TypeElemSize(tt), 0);
      abP.Get(outP.data(), outP.size());
      const cublasStatus_t rc_o =
          CallV2(tt, off, h, 0, 0, 0, 0, m, n, alpha, DPc(abO.ptr), lda0, DPw(abO.ptr), ldb0);
      SyncDefault();
      std::vector<char> outO((size_t)rig.a_elems * TypeElemSize(tt), 0);
      abO.Get(outO.data(), outO.size());
      const TrsmSnapshot after = SnapshotHooks(hooks);
      if (rc_p != rc_o) {
        ++failures;
        std::fprintf(stderr, "    [alias] rc 不一致：产物=%d 官方=%d\n", (int)rc_p, (int)rc_o);
      }
      const unsigned long long dAlias =
          after.reject[kTrsmRejectAliasing] - before.reject[kTrsmRejectAliasing];
      if (dAlias != 1) {
        ++failures;
        std::fprintf(stderr, "    [alias] aliasing 计数 Δ=%llu（期望 1）\n", dAlias);
      }
      if (after.local != before.local) {
        ++failures;
        std::fprintf(stderr, "    [alias] local 动了（应转发）\n");
      }
      if (outP != outO) {
        ++failures;
        std::fprintf(stderr, "    [alias] 产物输出 != 官方输出（转发应逐位一致）\n");
      }
    }
  }

  // 计数向量精确匹配（15 维 —— 除上述 case 外全 0）。
  const TrsmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu（期望 0 —— 全转发）\n", snap.local);
  }
  const unsigned long long expectReject[15] = {
      /*null_handle*/ 1, /*null_pointer*/ 1, /*side_invalid*/ 1, /*uplo_invalid*/ 2,
      /*trans_invalid*/ 2, /*diag_invalid*/ 2, /*shape_nonpositive*/ 4, /*leading_dim*/ 2,
      /*dim_too_large*/ 0, /*pointer_mode*/ 0, /*batch_nonpositive*/ 1, /*stream*/ 0,
      /*device_array*/ 0, /*aliasing*/ 1, /*driver_launch*/ 0};
  for (int i = 0; i < 15; ++i) {
    if (snap.reject[static_cast<size_t>(i)] != expectReject[i]) {
      ++failures;
      std::fprintf(stderr, "    [hooks] reject[%d]=%llu（期望 %llu）\n", i,
                   snap.reject[static_cast<size_t>(i)], expectReject[i]);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 7：v1 legacy（char 语义 vs CPU 参考 —— 值不调官方 v1〔SA-0120 纪律〕；
//         非法 char → 转发官方 XERBLA no-op〔探针实证健康〕→ B 不变 + 计数）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsmFamily, V1LegacySemantics) {
  TrsmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  const int m = 4, n = 3, side = 0, uplo = 0, trans = 0, diag = 0;
  const int k = m, lda = k + 1, ldb = m + 1;
  for (int t = 0; t < 4; ++t) {
    const TrsmTestType tt = static_cast<TrsmTestType>(t);
    TrsmRig rig;
    if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, 850u + (uint64_t)t, 851u + (uint64_t)t)) {
      ++failures;
      continue;
    }
    const std::string sname = SymName(tt, "trsm");  // v1 base 名（cublas<t>trsm）
    void* prod = ProdSym(sname.c_str());
    if (!prod) { ++failures; continue; }
    float af = 2.0f; double ad = 2.0; cuComplex ac = CF(1.5f, -0.5f); cuDoubleComplex az = CZ(1.5, -0.5);
    const void* alpha = (tt == kST) ? (const void*)&af : (tt == kDT) ? (const void*)&ad
                      : (tt == kCT) ? (const void*)&ac : (const void*)&az;
    // v1 调用（'l','l','n','n' = side L / uplo L / trans N / diag NON_UNIT）。
    CallV1(tt, prod, 'l', 'l', 'n', 'n', m, n, alpha, DPc(rig.aBuf.ptr), lda, DPw(rig.bBuf.ptr), ldb);
    SyncDefault();
    ++prod_calls;
    // vs CPU 参考（有效块）。
    const double rtol = TypeRtol(tt);
    if (TypeIsCplx(tt)) {
      const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
      const std::vector<std::complex<double>> srcB = DecodeCplx(tt, rig.bSrc, rig.b_elems);
      const std::vector<std::complex<double>> ref =
          TrsmRefCplx(side, uplo, trans, diag, m, n, lda, ldb, std::complex<double>(1.5, -0.5), srcA, srcB, 1);
      const std::vector<std::complex<double>> got =
          ValidCplx(rig.ReadBCplx(tt), m, n, ldb);
      const double e = RelErrCplx(got, ValidCplx(ref, m, n, ldb));
      if (!(e <= rtol)) {
        ++failures;
        std::fprintf(stderr, "    [v1 %s vs ref] e=%.3e\n", TypeName(tt), e);
      }
    } else {
      const std::vector<double> srcA = DecodeReal(tt, rig.aSrc, rig.a_elems);
      const std::vector<double> srcB = DecodeReal(tt, rig.bSrc, rig.b_elems);
      const std::vector<double> ref = TrsmRefReal(side, uplo, trans, diag, m, n, lda, ldb, 2.0, srcA, srcB);
      const std::vector<double> got = ValidReal(rig.ReadBReal(tt), m, n, ldb);
      const double e = RelErrReal(got, ValidReal(ref, m, n, ldb));
      if (!(e <= rtol)) {
        ++failures;
        std::fprintf(stderr, "    [v1 %s vs ref] e=%.3e\n", TypeName(tt), e);
      }
    }
    // 非法 char（diag 'd'）→ 转发官方 XERBLA no-op → B 不变 + diag_invalid 计数 +1。
    {
      rig.ResetB();
      const std::vector<char> bBefore = rig.bSrc;
      const TrsmSnapshot before = SnapshotHooks(hooks);
      CallV1(tt, prod, 'l', 'l', 'n', 'd', m, n, alpha, DPc(rig.aBuf.ptr), lda, DPw(rig.bBuf.ptr), ldb);
      SyncDefault();
      std::vector<char> bAfter((size_t)rig.b_elems * TypeElemSize(tt), 0);
      rig.bBuf.Get(bAfter.data(), bAfter.size());
      const TrsmSnapshot after = SnapshotHooks(hooks);
      if (bBefore != bAfter) {
        ++failures;
        std::fprintf(stderr, "    [v1deg %s] B 被写（官方 XERBLA no-op 应不变）\n", TypeName(tt));
      }
      const unsigned long long dDiag =
          after.reject[kTrsmRejectDiagInvalid] - before.reject[kTrsmRejectDiagInvalid];
      if (dDiag != 1) {
        ++failures;
        std::fprintf(stderr, "    [v1deg %s] diag_invalid 计数 Δ=%llu（期望 1）\n", TypeName(tt), dDiag);
      }
      if (after.local != before.local) {
        ++failures;
        std::fprintf(stderr, "    [v1deg %s] local 动了（应转发）\n", TypeName(tt));
      }
    }
  }
  // 钩子 Δ：4 类型 × 1 本地 v1 调用 = 4 local；分类型各 1。（非法 char 走转发不计 local。）
  const TrsmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 4 || snap.s != 1 || snap.d != 1 || snap.c != 1 || snap.z != 1) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu（期望 4）\n", snap.local);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 8：奇异（零对角 NON_UNIT）→ rc 一致（官方 rc=0 + inf/nan —— 值比对无意义，
//         只断言 rc + 产物含非有限值）；UNIT 对角忽略（NaN 毒化 → 产物有限 +
//         vs 官方容差）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsmFamily, SingularAndUnit) {
  TrsmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  const int m = 4, n = 3, side = 0, uplo = 0, trans = 0;
  const int k = m, lda = k + 1, ldb = m + 1;
  for (int t = 0; t < 4; ++t) {
    const TrsmTestType tt = static_cast<TrsmTestType>(t);
    const std::string sname = SymName(tt, "trsm_v2");
    void* prod = ProdSym(sname.c_str());
    void* off = OffSym(sname.c_str());
    if (!prod || !off) { ++failures; continue; }
    float af = 1.0f; double ad = 1.0; cuComplex ac = CF(1.0f, 0.0f); cuDoubleComplex az = CZ(1.0, 0.0);
    const void* alpha = (tt == kST) ? (const void*)&af : (tt == kDT) ? (const void*)&ad
                      : (tt == kCT) ? (const void*)&ac : (const void*)&az;

    // (1) 奇异：A(0,0)=0（NON_UNIT）→ rc 一致 + 产物含非有限值。
    {
      TrsmRig rig;
      if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, 860u + (uint64_t)t, 861u + (uint64_t)t)) {
        ++failures;
        continue;
      }
      // 零对角（解码 → 改 → 重打包 → 重传）。
      if (TypeIsCplx(tt)) {
        std::vector<std::complex<double>> Ac = DecodeCplx(tt, rig.aSrc, rig.a_elems);
        Ac[0] = std::complex<double>(0.0, 0.0);
        rig.aSrc = PackCplx(tt, Ac);
      } else {
        std::vector<double> Ad = DecodeReal(tt, rig.aSrc, rig.a_elems);
        Ad[0] = 0.0;
        rig.aSrc = PackReal(tt, Ad);
      }
      rig.aBuf.Put(rig.aSrc.data(), rig.aSrc.size());
      const cublasStatus_t rc_p =
          CallV2(tt, prod, h, side, uplo, trans, 0, m, n, alpha, DPc(rig.aBuf.ptr), lda,
                 DPw(rig.bBuf.ptr), ldb);
      SyncDefault();
      ++prod_calls;
      rig.ResetB();
      // 重传奇异 A 给官方（ResetB 只重置 B —— A 仍需重传？A 未被写（只读）→ 不需）。
      const cublasStatus_t rc_o =
          CallV2(tt, off, h, side, uplo, trans, 0, m, n, alpha, DPc(rig.aBuf.ptr), lda,
                 DPw(rig.bBuf.ptr), ldb);
      SyncDefault();
      if (rc_p != rc_o || rc_p != CUBLAS_STATUS_SUCCESS) {
        ++failures;
        std::fprintf(stderr, "    [sing %s] rc 不一致：产物=%d 官方=%d\n", TypeName(tt),
                     (int)rc_p, (int)rc_o);
        continue;
      }
      // 产物含非有限值（朴素除零复刻 —— 不断言具体组成）。
      bool hasNonFinite = false;
      if (TypeIsCplx(tt)) {
        const std::vector<std::complex<double>> got = ValidCplx(rig.ReadBCplx(tt), m, n, ldb);
        for (const auto& v : got)
          if (std::isnan(v.real()) || std::isnan(v.imag()) || std::isinf(v.real()) || std::isinf(v.imag()))
            hasNonFinite = true;
      } else {
        const std::vector<double> got = ValidReal(rig.ReadBReal(tt), m, n, ldb);
        for (double v : got)
          if (std::isnan(v) || std::isinf(v)) hasNonFinite = true;
      }
      if (!hasNonFinite) {
        ++failures;
        std::fprintf(stderr, "    [sing %s] 产物无非有限值（奇异应 inf/nan）\n", TypeName(tt));
      }
    }
    // (2) UNIT 对角忽略：存储对角 NaN 毒化 → 产物有限 + vs 官方容差。
    {
      TrsmRig rig;
      if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, 870u + (uint64_t)t, 871u + (uint64_t)t)) {
        ++failures;
        continue;
      }
      if (TypeIsCplx(tt)) {
        std::vector<std::complex<double>> Ac = DecodeCplx(tt, rig.aSrc, rig.a_elems);
        for (int i = 0; i < k; ++i)
          Ac[(size_t)i + (size_t)i * lda] = std::complex<double>(std::nan(""), 0.0);
        rig.aSrc = PackCplx(tt, Ac);
      } else {
        std::vector<double> Ad = DecodeReal(tt, rig.aSrc, rig.a_elems);
        for (int i = 0; i < k; ++i) Ad[(size_t)i + (size_t)i * lda] = NanD();
        rig.aSrc = PackReal(tt, Ad);
      }
      rig.aBuf.Put(rig.aSrc.data(), rig.aSrc.size());
      const cublasStatus_t rc_p =
          CallV2(tt, prod, h, side, uplo, trans, 1, m, n, alpha, DPc(rig.aBuf.ptr), lda,
                 DPw(rig.bBuf.ptr), ldb);
      SyncDefault();
      ++prod_calls;
      std::vector<char> rawP((size_t)rig.b_elems * TypeElemSize(tt), 0);
      rig.bBuf.Get(rawP.data(), rawP.size());
      rig.ResetB();
      // 官方同输入（A 毒化对角仍在设备 —— A 只读未变）。
      const cublasStatus_t rc_o =
          CallV2(tt, off, h, side, uplo, trans, 1, m, n, alpha, DPc(rig.aBuf.ptr), lda,
                 DPw(rig.bBuf.ptr), ldb);
      SyncDefault();
      std::vector<char> rawO((size_t)rig.b_elems * TypeElemSize(tt), 0);
      rig.bBuf.Get(rawO.data(), rawO.size());
      if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
        ++failures;
        continue;
      }
      const double rtol = TypeRtol(tt);
      // 产物有限（UNIT 忽略 NaN 对角）。
      bool allFinite = true;
      if (TypeIsCplx(tt)) {
        const std::vector<std::complex<double>> gotP = ValidCplx(DecodeCplx(tt, rawP, rig.b_elems), m, n, ldb);
        const std::vector<std::complex<double>> gotO = ValidCplx(DecodeCplx(tt, rawO, rig.b_elems), m, n, ldb);
        for (const auto& v : gotP)
          if (std::isnan(v.real()) || std::isnan(v.imag()) || std::isinf(v.real()) || std::isinf(v.imag()))
            allFinite = false;
        if (!(RelErrCplx(gotP, gotO) <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [unit %s vs off] e=%.3e\n", TypeName(tt),
                       RelErrCplx(gotP, gotO));
        }
      } else {
        const std::vector<double> gotP = ValidReal(DecodeReal(tt, rawP, rig.b_elems), m, n, ldb);
        const std::vector<double> gotO = ValidReal(DecodeReal(tt, rawO, rig.b_elems), m, n, ldb);
        for (double v : gotP)
          if (std::isnan(v) || std::isinf(v)) allFinite = false;
        if (!(RelErrReal(gotP, gotO) <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [unit %s vs off] e=%.3e\n", TypeName(tt),
                       RelErrReal(gotP, gotO));
        }
      }
      if (!allFinite) {
        ++failures;
        std::fprintf(stderr, "    [unit %s] 产物含非有限值（UNIT 应忽略 NaN 对角）\n", TypeName(tt));
      }
    }
  }
  // 钩子 Δ：4 类型 × 2 产物调用 = 8 local；分类型各 2。
  const TrsmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 8 || snap.s != 2 || snap.d != 2 || snap.c != 2 || snap.z != 2) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu（期望 8）\n", snap.local);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 9：binding 申报（20 符号 STB_GLOBAL + defined；8 钩子存在）—— 仅需产物
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsmFamily, BindingAll20AreGlobal) {
  const std::string product = ProductPath();
  if (product.empty() || !opencuda::common::FileExists(product)) SKIP_TEST("找不到产物");
  int failures = 0;
  const char* suffixes[5] = {"trsm", "trsm_v2", "trsm_v2_64", "trsmBatched", "trsmBatched_64"};
  for (int t = 0; t < 4; ++t) {
    const TrsmTestType tt = static_cast<TrsmTestType>(t);
    for (int s = 0; s < 5; ++s) {
      const std::string name = SymName(tt, suffixes[s]);
      const opencuda::cublas_test::DynamicSymbolInfo info =
          QueryDynamicSymbol(product, name);
      if (info.binding != SymbolBinding::kGlobal || !info.defined || !info.is_function) {
        ++failures;
        std::fprintf(stderr, "    [binding] %s binding=%d defined=%d func=%d\n", name.c_str(),
                     (int)info.binding, (int)info.defined, (int)info.is_function);
      }
    }
  }
  // 8 钩子存在。
  static const char* const kHooks[8] = {
      "opencuda_cublas_trsm_local_count",
      "opencuda_cublas_trsm_s_local_count",
      "opencuda_cublas_trsm_d_local_count",
      "opencuda_cublas_trsm_c_local_count",
      "opencuda_cublas_trsm_z_local_count",
      "opencuda_cublas_trsm_reject_count",
      "opencuda_cublas_trsm_reject_summary",
      "opencuda_cublas_trsm_admit_reset_stats",
  };
  for (const char* hk : kHooks) {
    if (ProdSym(hk) == nullptr) {
      ++failures;
      std::fprintf(stderr, "    [hook] 缺 %s\n", hk);
    }
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 10：reset 全清零（仅需产物钩子）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsmFamily, ResetZeroesAllCounters) {
  TrsmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  // 制造一些计数（本地 + 拒绝各一）。
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  const int m = 4, n = 3, lda = 5, ldb = 5;
  TrsmRig rig;
  if (!rig.Setup(kST, 0, 0, m, n, lda, ldb, 880u, 881u)) { OffDestroy()(h); SKIP_TEST("setup"); return; }
  float af = 1.0f;
  const void* alpha = (const void*)&af;
  void* prod = ProdSym("cublasStrsm_v2");
  CallV2(kST, prod, h, 0, 0, 0, 0, m, n, alpha, DPc(rig.aBuf.ptr), lda, DPw(rig.bBuf.ptr), ldb);
  SyncDefault();
  CallV2(kST, prod, h, 7, 0, 0, 0, m, n, alpha, DPc(rig.aBuf.ptr), lda, DPw(rig.bBuf.ptr), ldb);
  SyncDefault();
  hooks.reset();
  const TrsmSnapshot snap = SnapshotHooks(hooks);
  int failures = 0;
  if (snap.local != 0 || snap.s != 0 || snap.d != 0 || snap.c != 0 || snap.z != 0) {
    ++failures;
    std::fprintf(stderr, "    [reset] local/s/d/c/z 未清零\n");
  }
  for (int i = 0; i < kTrsmReasonCount; ++i) {
    if (snap.reject[static_cast<size_t>(i)] != 0) {
      ++failures;
      std::fprintf(stderr, "    [reset] reject[%d] 未清零\n", i);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 11：枚举契约（15 条名字 + 顺序钉死 + 越界防御）—— 仅需产物钩子
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrsmFamily, ReasonEnumLayoutIsStable) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  CountFn reject = (CountFn)ProdSym("opencuda_cublas_trsm_reject_count");
  ASSERT_TRUE(reject != nullptr);
  static const char* const kNames[kTrsmReasonCount] = {
      "null_handle",      "null_pointer",     "side_invalid",     "uplo_invalid",
      "trans_invalid",    "diag_invalid",     "shape_nonpositive", "leading_dim",
      "dim_too_large",    "pointer_mode",     "batch_nonpositive", "stream",
      "device_array",     "aliasing",         "driver_launch"};
  // 名字直接核 stats 头（测试二进制与产物链接同一头 —— SA-0125 同款）。
  for (int i = 0; i < kTrsmReasonCount; ++i) {
    EXPECT_STR_EQ(opencuda::cublas::TrsmRejectReasonName(i), kNames[i]);
  }
  if (kTrsmReasonCount != 15) {
    EXPECT_EQ(kTrsmReasonCount, 15);
  }
  // 越界防御：reject_count(-1) / reject_count(kCount) 返回 0（不崩）。
  EXPECT_EQ(reject(-1), 0ull);
  EXPECT_EQ(reject(kTrsmReasonCount), 0ull);
  // summary 形态：reset 后触发一次记录 → 重建含全部名字 + local=。
  // （⚠ reset 只 clear 不重建 —— summary 在下一次 Note* 时重建；这里直接核
  //   summary 非空形态需先有记录。沿 SA-0125：名字契约由 ReasonName 直接承担，
  //   summary 仅核「含 local=」形态 —— 制造一次拒绝后查。）
  ResetFn reset = (ResetFn)ProdSym("opencuda_cublas_trsm_admit_reset_stats");
  ASSERT_TRUE(reset != nullptr);
  reset();
  // 制造一次 side_invalid 拒绝（side=7 非法 → 转发 + 计数 + summary 重建）。
  // 无需 GPU：拒绝路径在准入层（不启动内核）。用 NULL handle 更简单（rc=1 转发）。
  // —— 但 handle 需要官方 create；此处只做纯钩子形态核查（不触官方）：
  //    summary 在 reset 后为空（clear）—— 这是契约（下次 Note* 重建）。
  const char* const summaryPtr =
      ((const char* (*)(void))ProdSym("opencuda_cublas_trsm_reject_summary"))();
  // reset 后 summary 为空串（契约：clear 不重建）—— 核非崩溃 + 空串。
  EXPECT_STR_EQ(summaryPtr, "");
}
