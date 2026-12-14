// OpenCuda · 单元测试 · symm/hemm 对称/Hermitian 矩阵乘族（SA-0128）
//
// 任务：T-cublas-v1-l3-symmhemm · SA-0128（阶段 3 批 4：(S|D|C|Z)symm{,_v2,_v2_64} 12 +
// (C|Z)hemm{,_v2,_v2_64} 6 = 18 符号 W→T）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   SA-0128 给 18 个 W 符号加强定义（本地 = 新内核 symmhemm_kernel.cu；一输出元素
//   一线程 grid-stride；固定序 → 跨运行逐位自洽）：
//   → 数值容差：symm（4 类型 × side×uplo 4 组合 × {v2, _v2_64 逐位} + side=R 前导维
//     恰界）+ hemm（C/Z × 同组合）：产物 vs CPU 高精度参考（容差）+ 产物 vs 官方
//     （容差）+ 跨运行逐位自洽 + 钩子 Δ。容差（探针实测裕量 ≥93×）：fp32 输出
//     （S/C）rtol=1e-5；fp64 输出（D/Z）rtol=1e-10。
//   → **三角读取判别（本族核心语义）**：A 另一三角 = 777 判别值（非对称输入）→
//     产物 vs 官方 vs CPU mirror 参考（symm）/ mirrorC+对角虚部忽略参考（hemm）
//     必须命中，zero/full/mirrorNoConj/diagImKeep 参考必须不命中（判别力断言 ——
//     把「读哪个三角/共轭与否/对角虚部」钉进共享套件；SA-0128 tri/sem 探针值级
//     钉死的套件内复核）。
//   → alpha/beta 状态机（ab 探针修正版钉死 —— ⚠ 初版探针按名字解析 α/β 有 bug，
//     「C 不写」结论被本用例证伪后修正）：α==0∧β==0 → **C := 0**（写零且不读 C，
//     值级 == 判定 ±0 相等）；β==0（α≠0）→ **不读 C**（C=NaN → 输出全有限 = α·sum，
//     产物 vs 官方容差）；α=NaN / β=NaN（非精确零对）→ 全 NaN（产物 + 官方）。
//   → **DEVICE 指针模式 → 转发（hybrid 正常面）**：pointer_mode 计数 +1 + local
//     不动 + rc 一致；恢复 HOST 后本地上 again。（ptrmode 探针官方 DEVICE 与 HOST
//     逐位一致 —— 转发语义安全。）
//   → 退化路由（探针实证官方健康 → 转发 + 计数 + rc 一致 + local 不动）：
//     side7/uplofull/uplo7/m0/n0/mneg/nneg/ldaLsmall/ldbSmall/ldcSmall/nullhandle/
//     nullalpha/nullbeta/nullC + 混叠 C==B / C==A（官方静默损坏 → 转发忠实，产物
//     输出 == 官方输出逐位〔都是官方算的〕）。hemm 抽查（C side7/uplofull）证
//     hemm 共用同一准入链。
//     **排除**：nullA/nullB（官方 rc=0 + 异步 fault 700 污染上下文 —— §9.2.1#3 +
//     LU/QR 坑#4；隔离探针 deg_* 覆盖）。
//   → v1 legacy：char 语义 vs CPU 参考（**值不调官方 v1** —— 沿 SA-0120 纪律；
//     探针实证 v1 不毒化 poison_clean=1 ×6）；非法 char → 转发官方 XERBLA no-op
//     （探针实证健康 C 不变）→ 断言 C 不变 + 计数。
//   → binding：18 符号在产物 .dynsym 全部 STB_GLOBAL + defined（W→T 证明）+ 8 钩子。
//   → 计数行为：reset 全清零；11 条枚举名字 + 顺序钉死（含越界防御）。
//
// ── 排除出共享套件的路径（§9.2.1#3 + 红线 D；探针证据在 ~/sa0128/out/）────────
//   * NULL A/B：官方 rc=0 + **异步 fault(700)**（deg_S_nullA/nullB sync=700）——
//     污染上下文 → 后续测试假败。隔离探针覆盖 + 代码评审（null_pointer 准入路径）。
//   * α/β 特殊值的 **inf/nan 组成断言**（只断言 NaN-ness + rc，不比 payload 字节 ——
//     trsm alphaspec 先例；本批 ab 探针另证 NaN payload 字节可不同）。
//   * 混叠的 **值断言**（官方静默损坏 relerr 0.12~0.55 —— 转发后产物 == 官方，
//     只断言 rc + 计数 + 逐位一致〔都是官方算的〕）。
//
// ── 硬规矩对照（§9.2.1 + SA-0118~0127 坑）──────────────────────────────────────
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁；
//   * BLAS 向量永远设备缓冲（坑#9/SA-0117 坑#4）；alpha/beta HOST 模式 → host 标量
//     （传值语义）；DEVICE 用例 alpha/beta 设备缓冲（禁 host-stack 标量 —— 任务书红线）；
//   * 读回缓冲 ≤ 分配宽度（DevBuf::Get 拒绝超量 —— 坑#3）；
//   * **测试用本批符号**（坑#4：trsm/gemm 是别人家的 T）；
//   * 参考缓冲拷贝在 Gen 之后（坑#8）；dlsym name = 真符号名（坑#9）；
//   * 函数指针 typedef 宏 `(*)args` 不带外层括号（SA-0119 坑#5）；
//   * **良态对称/Hermitian 阵**（对角占优：对角 ~U(k+1,k+2)，非对角 ~U(-0.25,0.25)）
//     —— 病态阵 κ·eps 放大会假红；
//   * **参照 C 按 n*ldc 分配**（前导维 ldc —— SA-0125 坑#3 同款）；
//   * **异步 API 测试模板：launch → sync → 读回/析构**（LU/QR 坑#5）；
//   * **枚举直传不钳制**（SA-0126 坑#2：SideOf/UploOf 直接 cast —— 钳制会让非法值
//     变合法 → 路由断言假败）；
//   * **NaN 比较用字节**（本批自踩：浮点 ==/!= 对 NaN 恒假/真 → padding/哨兵判定
//     必须字节级 —— probe pad 假报实证）。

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
#include "libcudart/cublas/cublas_symmhemm_stats.h"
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

constexpr int kShmReasonCount = opencuda::cublas::kShmRejectReasonCount;
using opencuda::cublas::kShmRejectNullHandle;
using opencuda::cublas::kShmRejectNullPointer;
using opencuda::cublas::kShmRejectSideInvalid;
using opencuda::cublas::kShmRejectUploInvalid;
using opencuda::cublas::kShmRejectShapeNonPositive;
using opencuda::cublas::kShmRejectLeadingDim;
using opencuda::cublas::kShmRejectDimTooLarge;
using opencuda::cublas::kShmRejectPointerMode;
using opencuda::cublas::kShmRejectStream;
using opencuda::cublas::kShmRejectAliasing;
using opencuda::cublas::kShmRejectDriverLaunch;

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

struct ShmHooks {
  CountFn reject = nullptr;
  TotalFn local = nullptr;
  TotalFn s = nullptr, d = nullptr, c = nullptr, z = nullptr;
  ResetFn reset = nullptr;
};
struct ShmSnapshot {
  unsigned long long local = 0;
  unsigned long long s = 0, d = 0, c = 0, z = 0;
  std::vector<unsigned long long> reject;
};

bool ResolveShmHooks(ShmHooks* h, std::string* err) {
  h->reject = (CountFn)ProdSym("opencuda_cublas_symmhemm_reject_count");
  h->local = (TotalFn)ProdSym("opencuda_cublas_symmhemm_local_count");
  h->s = (TotalFn)ProdSym("opencuda_cublas_symmhemm_s_local_count");
  h->d = (TotalFn)ProdSym("opencuda_cublas_symmhemm_d_local_count");
  h->c = (TotalFn)ProdSym("opencuda_cublas_symmhemm_c_local_count");
  h->z = (TotalFn)ProdSym("opencuda_cublas_symmhemm_z_local_count");
  h->reset = (ResetFn)ProdSym("opencuda_cublas_symmhemm_admit_reset_stats");
  if (!h->reject || !h->local || !h->s || !h->d || !h->c || !h->z || !h->reset) {
    *err = "产物里缺少 symm/hemm 族强定义或钩子";
    return false;
  }
  return true;
}

ShmSnapshot SnapshotHooks(const ShmHooks& h) {
  ShmSnapshot snap;
  snap.local = h.local();
  snap.s = h.s();
  snap.d = h.d();
  snap.c = h.c();
  snap.z = h.z();
  snap.reject.resize(static_cast<size_t>(kShmReasonCount), 0);
  for (int i = 0; i < kShmReasonCount; ++i) {
    snap.reject[static_cast<size_t>(i)] = h.reject(i);
  }
  return snap;
}

// 场景 A/B 双验的 guard：产物 / 改名副本 / 上下文 / 钩子任一缺失 → SKIP（不 FAIL）。
bool GpuPrerequisites(ShmHooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveShmHooks(h, err);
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
enum ShmTestType { kST = 0, kDT = 1, kCT = 2, kZT = 3 };
inline int TypeElemSize(ShmTestType t) {
  return (t == kST) ? 4 : (t == kDT) ? 8 : (t == kCT) ? 8 : 16;
}
inline bool TypeIsCplx(ShmTestType t) { return t == kCT || t == kZT; }
// 容差（探针实测裕量：tol_* S ≤6.9e-8 / C ≤1.07e-7 / D ≤1.1e-16 / Z ≤2.9e-16 →
// fp32 族 1e-5 ≥93×；fp64 族 1e-10 »1e5×）。
inline double TypeRtol(ShmTestType t) { return (t == kDT || t == kZT) ? 1e-10 : 1e-5; }
inline const char* TypeName(ShmTestType t) {
  return (t == kST) ? "S" : (t == kDT) ? "D" : (t == kCT) ? "C" : "Z";
}
inline int TypeFam(ShmTestType t) {
  return t == kST ? opencuda::cublas::kShmTS
       : t == kDT ? opencuda::cublas::kShmTD
       : t == kCT ? opencuda::cublas::kShmTC
                  : opencuda::cublas::kShmTZ;
}

// ── 良态对称/Hermitian 阵生成（对角占优；只填 uplo 三角；固定种子）─────────────────
// otherFill：另一三角填何值（0 = 零；非 0 = 判别值 —— 钉「另一三角被读与否」）。
inline void GenSymReal(int k, int lda, int uplo, uint64_t seed, double otherFill,
                       std::vector<double>* A) {
  A->assign((size_t)lda * k, 0.0);
  Rng rng(seed);
  for (int j = 0; j < k; ++j)
    for (int i = 0; i < k; ++i) {
      const bool inTri = (uplo == 0) ? (i >= j) : (i <= j);
      if (inTri) {
        (*A)[(size_t)i + (size_t)j * lda] =
            (i == j) ? rng.Uniform(k + 1.0, k + 2.0) : rng.Uniform(-0.25, 0.25);
      } else if (otherFill != 0.0) {
        (*A)[(size_t)i + (size_t)j * lda] = otherFill;
      }
    }
}
inline void GenHermCplx(int k, int lda, int uplo, uint64_t seed,
                        std::complex<double> otherFill,
                        std::vector<std::complex<double>>* A) {
  A->assign((size_t)lda * k, std::complex<double>(0.0, 0.0));
  Rng rng(seed);
  for (int j = 0; j < k; ++j)
    for (int i = 0; i < k; ++i) {
      const bool inTri = (uplo == 0) ? (i >= j) : (i <= j);
      if (inTri) {
        (*A)[(size_t)i + (size_t)j * lda] =
            (i == j) ? std::complex<double>(rng.Uniform(k + 1.0, k + 2.0), 0.0)
                     : std::complex<double>(rng.Uniform(-0.25, 0.25), rng.Uniform(-0.25, 0.25));
      } else if (otherFill != std::complex<double>(0.0, 0.0)) {
        (*A)[(size_t)i + (size_t)j * lda] = otherFill;
      }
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
inline std::vector<char> PackReal(ShmTestType t, const std::vector<double>& v) {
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
inline std::vector<double> DecodeReal(ShmTestType t, const std::vector<char>& b, size_t count) {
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
inline std::vector<char> PackCplx(ShmTestType t, const std::vector<std::complex<double>>& v) {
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
inline std::vector<std::complex<double>> DecodeCplx(ShmTestType t, const std::vector<char>& b,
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

// ── CPU 参考（fp64 累加；symm/hemm 全语义；SA-0128 探针钉死规则）──────────────────
//   side=L：C = α·A·B + βC（k=m）；side=R：C = α·B·A + βC（k=n）。
//   Aeff（列主序 stored(r,c) = A[r + c*lda]；uplo 三角内：L i≥j / U i≤j）：
//     symm：内 → stored(i,j)；外 → stored(j,i)（镜像，无共轭）。
//     hemm：内 → i==j ? re(stored(i,i)) : stored(i,j)；外 → conj(stored(j,i))
//       （共轭镜像 + 对角虚部忽略 —— diagImZero 开关：0 = 保留虚部〔判别用〕）。
//   ⚠ C_out 按「m×n 列主序、前导维 ldc」分配（n*ldc）—— SA-0125 坑#3 同款。
inline std::vector<double> ShmRefReal(int side, int uplo, int m, int n, int lda, int ldb, int ldc,
                                      double alpha, double beta, const std::vector<double>& A,
                                      const std::vector<double>& B, const std::vector<double>& C) {
  const int k = (side == 0) ? m : n;
  std::vector<double> out((size_t)n * ldc, 0.0);
  auto aeff = [&](int i, int j) -> double {
    const bool inTri = (uplo == 0) ? (i >= j) : (i <= j);
    return inTri ? A[(size_t)i + (size_t)j * lda] : A[(size_t)j + (size_t)i * lda];
  };
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      double sum = 0.0;
      if (side == 0) {
        for (int l = 0; l < k; ++l) sum += aeff(i, l) * B[(size_t)l + (size_t)j * ldb];
      } else {
        for (int l = 0; l < k; ++l) sum += B[(size_t)i + (size_t)l * ldb] * aeff(l, j);
      }
      out[(size_t)i + (size_t)j * ldc] =
          alpha * sum + beta * C[(size_t)i + (size_t)j * ldc];
    }
  return out;
}
inline std::vector<std::complex<double>> ShmRefCplx(
    int side, int uplo, int m, int n, int lda, int ldb, int ldc,
    const std::complex<double>& alpha, const std::complex<double>& beta,
    const std::vector<std::complex<double>>& A, const std::vector<std::complex<double>>& B,
    const std::vector<std::complex<double>>& C, int diagImZero) {
  const int k = (side == 0) ? m : n;
  std::vector<std::complex<double>> out((size_t)n * ldc);
  auto aeff = [&](int i, int j) -> std::complex<double> {
    const bool inTri = (uplo == 0) ? (i >= j) : (i <= j);
    if (inTri) {
      std::complex<double> v = A[(size_t)i + (size_t)j * lda];
      if (i == j && diagImZero) v = std::complex<double>(v.real(), 0.0);
      return v;
    }
    return std::conj(A[(size_t)j + (size_t)i * lda]);  // 共轭镜像
  };
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      std::complex<double> sum(0.0, 0.0);
      if (side == 0) {
        for (int l = 0; l < k; ++l) sum += aeff(i, l) * B[(size_t)l + (size_t)j * ldb];
      } else {
        for (int l = 0; l < k; ++l) sum += B[(size_t)i + (size_t)l * ldb] * aeff(l, j);
      }
      out[(size_t)i + (size_t)j * ldc] =
          alpha * sum + beta * C[(size_t)i + (size_t)j * ldc];
    }
  return out;
}
// symm 复数参考（无共轭镜像 —— 与 hemm 的区别仅在此；TriangleRead 判别用）。
inline std::vector<std::complex<double>> ShmRefCplxSymm(
    int side, int uplo, int m, int n, int lda, int ldb, int ldc,
    const std::complex<double>& alpha, const std::complex<double>& beta,
    const std::vector<std::complex<double>>& A, const std::vector<std::complex<double>>& B,
    const std::vector<std::complex<double>>& C) {
  const int k = (side == 0) ? m : n;
  std::vector<std::complex<double>> out((size_t)n * ldc);
  auto aeff = [&](int i, int j) -> std::complex<double> {
    const bool inTri = (uplo == 0) ? (i >= j) : (i <= j);
    return inTri ? A[(size_t)i + (size_t)j * lda] : A[(size_t)j + (size_t)i * lda];
  };
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      std::complex<double> sum(0.0, 0.0);
      if (side == 0) {
        for (int l = 0; l < k; ++l) sum += aeff(i, l) * B[(size_t)l + (size_t)j * ldb];
      } else {
        for (int l = 0; l < k; ++l) sum += B[(size_t)i + (size_t)l * ldb] * aeff(l, j);
      }
      out[(size_t)i + (size_t)j * ldc] =
          alpha * sum + beta * C[(size_t)i + (size_t)j * ldc];
    }
  return out;
}
// zero/full 参考（判别力断言用：另一种「读法」必须不命中）。
//   mode 0 = zero（三角外 → 0）；mode 2 = full（全读 stored）。
inline std::vector<double> ShmRefRealAlt(int side, int uplo, int m, int n, int lda, int ldb,
                                         int ldc, double alpha, double beta, int mode,
                                         const std::vector<double>& A,
                                         const std::vector<double>& B,
                                         const std::vector<double>& C) {
  const int k = (side == 0) ? m : n;
  std::vector<double> out((size_t)n * ldc, 0.0);
  auto aeff = [&](int i, int j) -> double {
    if (mode == 2) return A[(size_t)i + (size_t)j * lda];
    const bool inTri = (uplo == 0) ? (i >= j) : (i <= j);
    return inTri ? A[(size_t)i + (size_t)j * lda] : 0.0;
  };
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      double sum = 0.0;
      if (side == 0) {
        for (int l = 0; l < k; ++l) sum += aeff(i, l) * B[(size_t)l + (size_t)j * ldb];
      } else {
        for (int l = 0; l < k; ++l) sum += B[(size_t)i + (size_t)l * ldb] * aeff(l, j);
      }
      out[(size_t)i + (size_t)j * ldc] =
          alpha * sum + beta * C[(size_t)i + (size_t)j * ldc];
    }
  return out;
}
inline std::vector<std::complex<double>> ShmRefCplxAlt(
    int side, int uplo, int m, int n, int lda, int ldb, int ldc,
    const std::complex<double>& alpha, const std::complex<double>& beta, int mode,
    const std::vector<std::complex<double>>& A, const std::vector<std::complex<double>>& B,
    const std::vector<std::complex<double>>& C) {
  const int k = (side == 0) ? m : n;
  std::vector<std::complex<double>> out((size_t)n * ldc);
  auto aeff = [&](int i, int j) -> std::complex<double> {
    if (mode == 2) return A[(size_t)i + (size_t)j * lda];  // full
    const bool inTri = (uplo == 0) ? (i >= j) : (i <= j);
    if (inTri) return A[(size_t)i + (size_t)j * lda];
    return mode == 1 ? std::complex<double>(0.0, 0.0)       // zero
                     : std::conj(A[(size_t)j + (size_t)i * lda]);  // mirrorC（默认）
  };
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      std::complex<double> sum(0.0, 0.0);
      if (side == 0) {
        for (int l = 0; l < k; ++l) sum += aeff(i, l) * B[(size_t)l + (size_t)j * ldb];
      } else {
        for (int l = 0; l < k; ++l) sum += B[(size_t)i + (size_t)l * ldb] * aeff(l, j);
      }
      out[(size_t)i + (size_t)j * ldc] =
          alpha * sum + beta * C[(size_t)i + (size_t)j * ldc];
    }
  return out;
}
// mirrorNoConj 参考（hemm 判别：共轭与否必须可分）。
inline std::vector<std::complex<double>> ShmRefCplxNoConj(
    int side, int uplo, int m, int n, int lda, int ldb, int ldc,
    const std::complex<double>& alpha, const std::complex<double>& beta,
    const std::vector<std::complex<double>>& A, const std::vector<std::complex<double>>& B,
    const std::vector<std::complex<double>>& C) {
  const int k = (side == 0) ? m : n;
  std::vector<std::complex<double>> out((size_t)n * ldc);
  auto aeff = [&](int i, int j) -> std::complex<double> {
    const bool inTri = (uplo == 0) ? (i >= j) : (i <= j);
    if (inTri) {
      std::complex<double> v = A[(size_t)i + (size_t)j * lda];
      if (i == j) v = std::complex<double>(v.real(), 0.0);
      return v;
    }
    return A[(size_t)j + (size_t)i * lda];  // 镜像但**不共轭**
  };
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      std::complex<double> sum(0.0, 0.0);
      if (side == 0) {
        for (int l = 0; l < k; ++l) sum += aeff(i, l) * B[(size_t)l + (size_t)j * ldb];
      } else {
        for (int l = 0; l < k; ++l) sum += B[(size_t)i + (size_t)l * ldb] * aeff(l, j);
      }
      out[(size_t)i + (size_t)j * ldc] =
          alpha * sum + beta * C[(size_t)i + (size_t)j * ldc];
    }
  return out;
}

// ── 误差度量 + 有效块提取 ───────────────────────────────────────────────────────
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
inline std::vector<double> ValidReal(const std::vector<double>& full, int m, int n, int ldc) {
  std::vector<double> o;
  o.reserve((size_t)m * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) o.push_back(full[(size_t)i + (size_t)j * ldc]);
  return o;
}
inline std::vector<std::complex<double>> ValidCplx(
    const std::vector<std::complex<double>>& full, int m, int n, int ldc) {
  std::vector<std::complex<double>> o;
  o.reserve((size_t)m * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) o.push_back(full[(size_t)i + (size_t)j * ldc]);
  return o;
}
// 全 NaN 判定（复数：re 或 im NaN 即 NaN）。
inline bool AllNaNReal(const std::vector<double>& v) {
  for (double x : v)
    if (!std::isnan(x)) return false;
  return !v.empty();
}
inline bool AllNaNcplx(const std::vector<std::complex<double>>& v) {
  for (const auto& x : v)
    if (!std::isnan(x.real()) && !std::isnan(x.imag())) return false;
  return !v.empty();
}

// ── 被测符号函数指针 typedef（⚠ `(*)args` 不带外层括号 —— SA-0119 坑#5）──────────
#define SHM_V2(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, int, int, const T*, const T*, int, const T*, int, const T*, T*, int);
SHM_V2(SsymmV2, float)
SHM_V2(DsymmV2, double)
SHM_V2(CsymmV2, cuComplex)
SHM_V2(ZsymmV2, cuDoubleComplex)
SHM_V2(ChemmV2, cuComplex)
SHM_V2(ZhemmV2, cuDoubleComplex)
#undef SHM_V2
#define SHM_64(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, int64_t, int64_t, const T*, const T*, int64_t, const T*, int64_t, const T*, T*, int64_t);
SHM_64(Ssymm64, float)
SHM_64(Dsymm64, double)
SHM_64(Csymm64, cuComplex)
SHM_64(Zsymm64, cuDoubleComplex)
SHM_64(Chemm64, cuComplex)
SHM_64(Zhemm64, cuDoubleComplex)
#undef SHM_64
// v1（cublas.h：char side/uplo、无 handle、alpha/beta 传值、void 返回）。
using SsymmV1Fn = void (*)(char, char, int, int, float, const float*, int, const float*, int, float, float*, int);
using DsymmV1Fn = void (*)(char, char, int, int, double, const double*, int, const double*, int, double, double*, int);
using CsymmV1Fn = void (*)(char, char, int, int, cuComplex, const cuComplex*, int, const cuComplex*, int, cuComplex, cuComplex*, int);
using ZsymmV1Fn = void (*)(char, char, int, int, cuDoubleComplex, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex, cuDoubleComplex*, int);
using ChemmV1Fn = void (*)(char, char, int, int, cuComplex, const cuComplex*, int, const cuComplex*, int, cuComplex, cuComplex*, int);
using ZhemmV1Fn = void (*)(char, char, int, int, cuDoubleComplex, const cuDoubleComplex*, int, const cuDoubleComplex*, int, cuDoubleComplex, cuDoubleComplex*, int);

// ⚠ 枚举直传（不钳制）—— 退化路由用例要传非法值（7/2…）探官方/准入行为；
//   钳制会把非法值变成合法值 → 产品正确本地 → 路由断言假败（SA-0126 坑#2）。
inline cublasSideMode_t SideOf(int s) { return static_cast<cublasSideMode_t>(s); }
inline cublasFillMode_t UploOf(int u) { return static_cast<cublasFillMode_t>(u); }

// ── 调用分派（fn = ProdSym/OffSym 的 void*；按类型 cast；形参顺序逐字对齐
//    cublas_api.h / cublas.h。symm 与 hemm 同 dtype 签名逐字相同 → 一个 typedef
//    两用；fam 只影响符号名与参考规则。）──────────────────────────────────────────
inline cublasStatus_t CallV2(ShmTestType t, void* fn, cublasHandle_t h, int side, int uplo, int m,
                             int n, const void* alpha, const void* A, int lda, const void* B,
                             int ldb, const void* beta, void* C, int ldc) {
  switch (t) {
    case kST: return ((SsymmV2Fn)fn)(h, SideOf(side), UploOf(uplo), m, n, (const float*)alpha, (const float*)A, lda, (const float*)B, ldb, (const float*)beta, (float*)C, ldc);
    case kDT: return ((DsymmV2Fn)fn)(h, SideOf(side), UploOf(uplo), m, n, (const double*)alpha, (const double*)A, lda, (const double*)B, ldb, (const double*)beta, (double*)C, ldc);
    case kCT: return ((CsymmV2Fn)fn)(h, SideOf(side), UploOf(uplo), m, n, (const cuComplex*)alpha, (const cuComplex*)A, lda, (const cuComplex*)B, ldb, (const cuComplex*)beta, (cuComplex*)C, ldc);
    default:  return ((ZsymmV2Fn)fn)(h, SideOf(side), UploOf(uplo), m, n, (const cuDoubleComplex*)alpha, (const cuDoubleComplex*)A, lda, (const cuDoubleComplex*)B, ldb, (const cuDoubleComplex*)beta, (cuDoubleComplex*)C, ldc);
  }
}
inline cublasStatus_t CallV64(ShmTestType t, void* fn, cublasHandle_t h, int side, int uplo,
                              int64_t m, int64_t n, const void* alpha, const void* A, int64_t lda,
                              const void* B, int64_t ldb, const void* beta, void* C, int64_t ldc) {
  switch (t) {
    case kST: return ((Ssymm64Fn)fn)(h, SideOf(side), UploOf(uplo), m, n, (const float*)alpha, (const float*)A, lda, (const float*)B, ldb, (const float*)beta, (float*)C, ldc);
    case kDT: return ((Dsymm64Fn)fn)(h, SideOf(side), UploOf(uplo), m, n, (const double*)alpha, (const double*)A, lda, (const double*)B, ldb, (const double*)beta, (double*)C, ldc);
    case kCT: return ((Csymm64Fn)fn)(h, SideOf(side), UploOf(uplo), m, n, (const cuComplex*)alpha, (const cuComplex*)A, lda, (const cuComplex*)B, ldb, (const cuComplex*)beta, (cuComplex*)C, ldc);
    default:  return ((Zsymm64Fn)fn)(h, SideOf(side), UploOf(uplo), m, n, (const cuDoubleComplex*)alpha, (const cuDoubleComplex*)A, lda, (const cuDoubleComplex*)B, ldb, (const cuDoubleComplex*)beta, (cuDoubleComplex*)C, ldc);
  }
}
inline void CallV1(ShmTestType t, void* fn, char side, char uplo, int m, int n, const void* alpha,
                   const void* A, int lda, const void* B, int ldb, const void* beta, void* C,
                   int ldc) {
  switch (t) {
    case kST: ((SsymmV1Fn)fn)(side, uplo, m, n, *(const float*)alpha, (const float*)A, lda, (const float*)B, ldb, *(const float*)beta, (float*)C, ldc); break;
    case kDT: ((DsymmV1Fn)fn)(side, uplo, m, n, *(const double*)alpha, (const double*)A, lda, (const double*)B, ldb, *(const double*)beta, (double*)C, ldc); break;
    case kCT: ((CsymmV1Fn)fn)(side, uplo, m, n, *(const cuComplex*)alpha, (const cuComplex*)A, lda, (const cuComplex*)B, ldb, *(const cuComplex*)beta, (cuComplex*)C, ldc); break;
    default:  ((ZsymmV1Fn)fn)(side, uplo, m, n, *(const cuDoubleComplex*)alpha, (const cuDoubleComplex*)A, lda, (const cuDoubleComplex*)B, ldb, *(const cuDoubleComplex*)beta, (cuDoubleComplex*)C, ldc); break;
  }
}

std::string SymName(ShmTestType t, const char* fam, const char* suffix) {
  return std::string("cublas") + TypeName(t) + fam + suffix;
}

// ── 装置：A/B/C 打包上传 + 读回（分配宽度 = 读回宽度，坑#3）───────────────────────
struct ShmRig {
  int m = 0, n = 0, k = 0, lda = 0, ldb = 0, ldc = 0;
  int a_elems = 0, b_elems = 0, c_elems = 0;
  DevBuf aBuf, bBuf, cBuf;
  std::vector<char> aSrc, bSrc, cSrc;

  // hemm=false → GenSym/GenMat（symm）；hemm=true → GenHermCplx（仅复数类型可用）。
  // otherFill：A 另一三角判别值（0 = 零）。
  bool Setup(ShmTestType t, bool hemm, int side, int uplo, int m_, int n_, int lda_, int ldb_,
             int ldc_, uint64_t seedA, uint64_t seedB, uint64_t seedC, double otherFillReal,
             std::complex<double> otherFillCplx) {
    m = m_; n = n_; k = (side == 0) ? m_ : n_; lda = lda_; ldb = ldb_; ldc = ldc_;
    a_elems = k * lda;
    b_elems = n * ldb;
    c_elems = n * ldc;
    if (TypeIsCplx(t)) {
      std::vector<std::complex<double>> Ac, Bc, Cc;
      GenHermCplx(k, lda, uplo, seedA, otherFillCplx, &Ac);
      GenMatCplx(m, n, ldb, seedB, &Bc);
      GenMatCplx(m, n, ldc, seedC, &Cc);
      aSrc = PackCplx(t, Ac);
      bSrc = PackCplx(t, Bc);
      cSrc = PackCplx(t, Cc);
    } else {
      std::vector<double> Ad, Bd, Cd;
      GenSymReal(k, lda, uplo, seedA, otherFillReal, &Ad);
      GenMatReal(m, n, ldb, seedB, &Bd);
      GenMatReal(m, n, ldc, seedC, &Cd);
      aSrc = PackReal(t, Ad);
      bSrc = PackReal(t, Bd);
      cSrc = PackReal(t, Cd);
    }
    (void)hemm;  // symm 复数与 hemm 复数的 A 生成相同（只填 uplo 三角）—— 差异在参考规则
    return aBuf.Put(aSrc.data(), aSrc.size()) && bBuf.Put(bSrc.data(), bSrc.size()) &&
           cBuf.Put(cSrc.data(), cSrc.size());
  }
  void ResetC() { cBuf.Put(cSrc.data(), cSrc.size()); }
  std::vector<double> ReadCReal(ShmTestType t) const {
    std::vector<char> raw((size_t)c_elems * TypeElemSize(t), 0);
    cBuf.Get(raw.data(), raw.size());
    return DecodeReal(t, raw, c_elems);
  }
  std::vector<std::complex<double>> ReadCCplx(ShmTestType t) const {
    std::vector<char> raw((size_t)c_elems * TypeElemSize(t), 0);
    cBuf.Get(raw.data(), raw.size());
    return DecodeCplx(t, raw, c_elems);
  }
};

// ── 退化路由小工具：产物/官方同输入 → rc 一致 + 指定原因计数 +1 + local 不动 ────
void RunRoute(const ShmHooks& hooks, const char* name, int reason,
              const std::function<cublasStatus_t()>& prod_call,
              const std::function<cublasStatus_t()>& off_call, int* failures) {
  const ShmSnapshot before = SnapshotHooks(hooks);
  const cublasStatus_t rc_p = prod_call();
  const cublasStatus_t rc_o = off_call();
  const ShmSnapshot after = SnapshotHooks(hooks);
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

// ════════════════════════════════════════════════════════════════════════════════
// 标量装置（alpha/beta host 标量；按类型）
// ════════════════════════════════════════════════════════════════════════════════
struct ScalarVal {
  float f = 0;
  double d = 0;
  cuComplex c = CF(0, 0);
  cuDoubleComplex z = CZ(0, 0);
  void Set(ShmTestType t, double re, double im) {
    (void)t;
    f = (float)re;
    d = re;
    c = CF((float)re, (float)im);
    z = CZ(re, im);
  }
  const void* Ptr(ShmTestType t) const {
    return (t == kST) ? (const void*)&f : (t == kDT) ? (const void*)&d
         : (t == kCT) ? (const void*)&c : (const void*)&z;
  }
};

// C 源像覆写（哨兵/NaN 毒化用；⚠ NaN 判定必须字节级或 isnan —— 浮点 ==/!= 对 NaN
// 恒假/真，本批 probe 自踩实证）。
void OverwriteC(ShmTestType t, ShmRig* rig, double fillRe, double fillIm, bool nanPoison) {
  if (TypeIsCplx(t)) {
    std::vector<std::complex<double>> C((size_t)rig->ldc * rig->n);
    for (size_t i = 0; i < C.size(); ++i)
      C[i] = nanPoison ? std::complex<double>(NanD(), 0.0)
                       : std::complex<double>(fillRe, fillIm);
    rig->cSrc = PackCplx(t, C);
  } else {
    std::vector<double> C((size_t)rig->ldc * rig->n, nanPoison ? NanD() : fillRe);
    rig->cSrc = PackReal(t, C);
  }
  rig->cBuf.Put(rig->cSrc.data(), rig->cSrc.size());
}

// ════════════════════════════════════════════════════════════════════════════════
// 用例 1：symm v2/_v2_64 容差（4 类型 × side×uplo 4 组合 + side=R 前导维恰界；
//         产物 vs CPU 参照 + vs 官方 + 跨运行逐位自洽 + 钩子 Δ）
// ════════════════════════════════════════════════════════════════════════════════
TEST(CublasSymmHemmFamily, V2Tolerance) {
  ShmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  // side×uplo 全 4 组合（m=4≠n=3 形状判别）。
  const int combos[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
  const int m = 4, n = 3;
  for (int t = 0; t < 4; ++t) {
    const ShmTestType tt = static_cast<ShmTestType>(t);
    for (int ci = 0; ci < 4; ++ci) {
      const int side = combos[ci][0], uplo = combos[ci][1];
      const int k = (side == 0) ? m : n;
      const int lda = k + 1, ldb = m + 1, ldc = m + 1;
      ShmRig rig;
      if (!rig.Setup(tt, false, side, uplo, m, n, lda, ldb, ldc,
                     100u + (uint64_t)t * 40u + (uint64_t)ci * 2u,
                     900u + (uint64_t)t * 40u + (uint64_t)ci * 2u,
                     1100u + (uint64_t)t * 40u + (uint64_t)ci * 2u, 0.0,
                     std::complex<double>(0.0, 0.0))) {
        ++failures;
        continue;
      }
      ScalarVal al, be;
      al.Set(tt, 2.0, -0.5);
      be.Set(tt, 0.5, -0.25);
      const std::string sname = SymName(tt, "symm", "_v2");
      void* prod = ProdSym(sname.c_str());
      void* off = OffSym(sname.c_str());
      if (!prod || !off) { ++failures; continue; }

      // 产物 v2。
      const cublasStatus_t rc_p =
          CallV2(tt, prod, h, side, uplo, m, n, al.Ptr(tt), DPc(rig.aBuf.ptr), lda,
                 DPc(rig.bBuf.ptr), ldb, be.Ptr(tt), DPw(rig.cBuf.ptr), ldc);
      SyncDefault();  // launch → sync → 读回（LU/QR 坑#5 模板）
      std::vector<char> rawP((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(rawP.data(), rawP.size());
      ++prod_calls;
      // 官方 v2（独立缓冲：重传 C）。
      rig.ResetC();
      const cublasStatus_t rc_o =
          CallV2(tt, off, h, side, uplo, m, n, al.Ptr(tt), DPc(rig.aBuf.ptr), lda,
                 DPc(rig.bBuf.ptr), ldb, be.Ptr(tt), DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> rawO((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(rawO.data(), rawO.size());

      if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
        ++failures;
        std::fprintf(stderr, "    [v2 %s side%d uplo%d] rc 产物=%d 官方=%d\n", TypeName(tt), side,
                     uplo, (int)rc_p, (int)rc_o);
        continue;
      }
      // A/B 只读（产物调用后不变）。
      {
        std::vector<char> aAfter((size_t)rig.a_elems * TypeElemSize(tt), 0);
        std::vector<char> bAfter((size_t)rig.b_elems * TypeElemSize(tt), 0);
        rig.aBuf.Get(aAfter.data(), aAfter.size());
        rig.bBuf.Get(bAfter.data(), bAfter.size());
        if (aAfter != rig.aSrc || bAfter != rig.bSrc) {
          ++failures;
          std::fprintf(stderr, "    [v2 %s] A/B 被写（应只读）\n", TypeName(tt));
        }
      }

      // vs CPU 参照 + vs 官方（有效块；mirror 语义 —— tri/sem 探针钉死）。
      const double rtol = TypeRtol(tt);
      if (TypeIsCplx(tt)) {
        const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
        const std::vector<std::complex<double>> srcB = DecodeCplx(tt, rig.bSrc, rig.b_elems);
        const std::vector<std::complex<double>> srcC = DecodeCplx(tt, rig.cSrc, rig.c_elems);
        const std::complex<double> alg(2.0, -0.5), bel(0.5, -0.25);
        const std::vector<std::complex<double>> ref = ShmRefCplxSymm(
            side, uplo, m, n, lda, ldb, ldc, alg, bel, srcA, srcB, srcC);
        const std::vector<std::complex<double>> gotP =
            ValidCplx(DecodeCplx(tt, rawP, rig.c_elems), m, n, ldc);
        const std::vector<std::complex<double>> gotO =
            ValidCplx(DecodeCplx(tt, rawO, rig.c_elems), m, n, ldc);
        const std::vector<std::complex<double>> refV = ValidCplx(ref, m, n, ldc);
        const double eRef = RelErrCplx(gotP, refV);
        const double eOff = RelErrCplx(gotP, gotO);
        if (!(eRef <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [v2 %s side%d uplo%d vs ref] e=%.3e\n", TypeName(tt), side,
                       uplo, eRef);
        }
        if (!(eOff <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [v2 %s side%d uplo%d vs off] e=%.3e\n", TypeName(tt), side,
                       uplo, eOff);
        }
      } else {
        const std::vector<double> srcA = DecodeReal(tt, rig.aSrc, rig.a_elems);
        const std::vector<double> srcB = DecodeReal(tt, rig.bSrc, rig.b_elems);
        const std::vector<double> srcC = DecodeReal(tt, rig.cSrc, rig.c_elems);
        const std::vector<double> ref =
            ShmRefReal(side, uplo, m, n, lda, ldb, ldc, 2.0, 0.5, srcA, srcB, srcC);
        const std::vector<double> gotP = ValidReal(DecodeReal(tt, rawP, rig.c_elems), m, n, ldc);
        const std::vector<double> gotO = ValidReal(DecodeReal(tt, rawO, rig.c_elems), m, n, ldc);
        const std::vector<double> refV = ValidReal(ref, m, n, ldc);
        const double eRef = RelErrReal(gotP, refV);
        const double eOff = RelErrReal(gotP, gotO);
        if (!(eRef <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [v2 %s side%d uplo%d vs ref] e=%.3e\n", TypeName(tt), side,
                       uplo, eRef);
        }
        if (!(eOff <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [v2 %s side%d uplo%d vs off] e=%.3e\n", TypeName(tt), side,
                       uplo, eOff);
        }
      }

      // _v2_64 与 v2 逐位一致（同输入 → 同输出）。
      rig.ResetC();
      const cublasStatus_t rc_64 =
          CallV64(tt, ProdSym(SymName(tt, "symm", "_v2_64").c_str()), h, side, uplo, m, n,
                  al.Ptr(tt), DPc(rig.aBuf.ptr), lda, DPc(rig.bBuf.ptr), ldb, be.Ptr(tt),
                  DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> raw64((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(raw64.data(), raw64.size());
      ++prod_calls;
      if (rc_64 != CUBLAS_STATUS_SUCCESS || raw64 != rawP) {
        ++failures;
        std::fprintf(stderr, "    [v2_64 %s side%d uplo%d] 与 v2 不逐位一致\n", TypeName(tt), side,
                     uplo);
      }

      // 跨运行逐位自洽（重传 C → 再调产物 → 逐位一致）。
      rig.ResetC();
      CallV2(tt, prod, h, side, uplo, m, n, al.Ptr(tt), DPc(rig.aBuf.ptr), lda,
             DPc(rig.bBuf.ptr), ldb, be.Ptr(tt), DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> rawP2((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(rawP2.data(), rawP2.size());
      ++prod_calls;
      if (rawP != rawP2) {
        ++failures;
        std::fprintf(stderr, "    [v2 %s side%d uplo%d] 跨运行自洽失败\n", TypeName(tt), side,
                     uplo);
      }
    }
    // 前导维恰界：side=R lda=n / ldb=m / ldc=m（合法无 padding —— deg ldaRok 探针）。
    {
      const int side = 1, uplo = 0;
      const int k = n;  // = 3
      const int lda = k, ldb = m, ldc = m;
      ShmRig rig;
      if (!rig.Setup(tt, false, side, uplo, m, n, lda, ldb, ldc,
                     1500u + (uint64_t)t, 1600u + (uint64_t)t, 1700u + (uint64_t)t, 0.0,
                     std::complex<double>(0.0, 0.0))) {
        ++failures;
        continue;
      }
      ScalarVal al, be;
      al.Set(tt, 2.0, -0.5);
      be.Set(tt, 0.5, -0.25);
      const cublasStatus_t rc_p =
          CallV2(tt, ProdSym(SymName(tt, "symm", "_v2").c_str()), h, side, uplo, m, n,
                 al.Ptr(tt), DPc(rig.aBuf.ptr), lda, DPc(rig.bBuf.ptr), ldb, be.Ptr(tt),
                 DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      ++prod_calls;
      rig.ResetC();
      const cublasStatus_t rc_o =
          CallV2(tt, OffSym(SymName(tt, "symm", "_v2").c_str()), h, side, uplo, m, n,
                 al.Ptr(tt), DPc(rig.aBuf.ptr), lda, DPc(rig.bBuf.ptr), ldb, be.Ptr(tt),
                 DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> rawP((size_t)rig.c_elems * TypeElemSize(tt), 0);
      std::vector<char> rawO((size_t)rig.c_elems * TypeElemSize(tt), 0);
      // 产物结果在 ResetC 前已被官方调用覆盖 —— 重调产物读回（逐位自洽已证确定性）。
      rig.ResetC();
      CallV2(tt, ProdSym(SymName(tt, "symm", "_v2").c_str()), h, side, uplo, m, n, al.Ptr(tt),
             DPc(rig.aBuf.ptr), lda, DPc(rig.bBuf.ptr), ldb, be.Ptr(tt), DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      rig.cBuf.Get(rawP.data(), rawP.size());
      // 官方读回：重调官方。
      rig.ResetC();
      CallV2(tt, OffSym(SymName(tt, "symm", "_v2").c_str()), h, side, uplo, m, n, al.Ptr(tt),
             DPc(rig.aBuf.ptr), lda, DPc(rig.bBuf.ptr), ldb, be.Ptr(tt), DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      rig.cBuf.Get(rawO.data(), rawO.size());
      if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
        ++failures;
        std::fprintf(stderr, "    [ldaRok %s] rc 产物=%d 官方=%d\n", TypeName(tt), (int)rc_p,
                     (int)rc_o);
        continue;
      }
      // vs 官方容差（恰界合法 → 产物本地 == 官方容差内）。
      const double rtol = TypeRtol(tt);
      const std::vector<double> gotP = ValidReal(DecodeReal(tt, rawP, rig.c_elems), m, n, ldc);
      const std::vector<double> gotO = ValidReal(DecodeReal(tt, rawO, rig.c_elems), m, n, ldc);
      // 复数类型走复数解码。
      double eOff = 0;
      if (TypeIsCplx(tt)) {
        const std::vector<std::complex<double>> gp =
            ValidCplx(DecodeCplx(tt, rawP, rig.c_elems), m, n, ldc);
        const std::vector<std::complex<double>> go =
            ValidCplx(DecodeCplx(tt, rawO, rig.c_elems), m, n, ldc);
        eOff = RelErrCplx(gp, go);
      } else {
        eOff = RelErrReal(gotP, gotO);
      }
      if (!(eOff <= rtol)) {
        ++failures;
        std::fprintf(stderr, "    [ldaRok %s] vs off e=%.3e\n", TypeName(tt), eOff);
      }
    }
  }
  // 钩子 Δ：4 类型 × (4 组合 × 3 产物调用 + 1 恰界 × 3〔prod+off+重调 prod〕… 官方调用
  // 不计 local) —— 每类型产物调用 = 4×3 + 恰界 3 = 15？⚠ 恰界块产物调用 2 次（首调 +
  // 重调读回）→ 每类型 = 12 + 2 = 14；4 类型 = 56；分类型各 14。
  const ShmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 56 || snap.s != 14 || snap.d != 14 || snap.c != 14 || snap.z != 14) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 56/14/14/14/14）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  (void)prod_calls;
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════════
// 用例 2：hemm v2/_v2_64 容差（C/Z × side×uplo 4 组合；Hermitian A；共轭镜像 +
//         对角虚部忽略参考；其余同用例 1）
// ════════════════════════════════════════════════════════════════════════════════
TEST(CublasSymmHemmFamily, HemmTolerance) {
  ShmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int combos[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
  const int m = 4, n = 3;
  for (int t = 2; t < 4; ++t) {  // C/Z（hemm 无实数型）
    const ShmTestType tt = static_cast<ShmTestType>(t);
    for (int ci = 0; ci < 4; ++ci) {
      const int side = combos[ci][0], uplo = combos[ci][1];
      const int k = (side == 0) ? m : n;
      const int lda = k + 1, ldb = m + 1, ldc = m + 1;
      ShmRig rig;
      if (!rig.Setup(tt, true, side, uplo, m, n, lda, ldb, ldc,
                     2000u + (uint64_t)t * 40u + (uint64_t)ci * 2u,
                     2100u + (uint64_t)t * 40u + (uint64_t)ci * 2u,
                     2200u + (uint64_t)t * 40u + (uint64_t)ci * 2u, 0.0,
                     std::complex<double>(0.0, 0.0))) {
        ++failures;
        continue;
      }
      ScalarVal al, be;
      al.Set(tt, 2.0, -0.5);
      be.Set(tt, 0.5, -0.25);
      const std::string sname = SymName(tt, "hemm", "_v2");
      void* prod = ProdSym(sname.c_str());
      void* off = OffSym(sname.c_str());
      if (!prod || !off) { ++failures; continue; }

      const cublasStatus_t rc_p =
          CallV2(tt, prod, h, side, uplo, m, n, al.Ptr(tt), DPc(rig.aBuf.ptr), lda,
                 DPc(rig.bBuf.ptr), ldb, be.Ptr(tt), DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> rawP((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(rawP.data(), rawP.size());
      rig.ResetC();
      const cublasStatus_t rc_o =
          CallV2(tt, off, h, side, uplo, m, n, al.Ptr(tt), DPc(rig.aBuf.ptr), lda,
                 DPc(rig.bBuf.ptr), ldb, be.Ptr(tt), DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> rawO((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(rawO.data(), rawO.size());
      if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
        ++failures;
        std::fprintf(stderr, "    [hemm %s side%d uplo%d] rc 产物=%d 官方=%d\n", TypeName(tt),
                     side, uplo, (int)rc_p, (int)rc_o);
        continue;
      }
      // vs CPU 参照（共轭镜像 + 对角虚部忽略）+ vs 官方。
      const double rtol = TypeRtol(tt);
      const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
      const std::vector<std::complex<double>> srcB = DecodeCplx(tt, rig.bSrc, rig.b_elems);
      const std::vector<std::complex<double>> srcC = DecodeCplx(tt, rig.cSrc, rig.c_elems);
      const std::complex<double> alg(2.0, -0.5), bel(0.5, -0.25);
      const std::vector<std::complex<double>> ref =
          ShmRefCplx(side, uplo, m, n, lda, ldb, ldc, alg, bel, srcA, srcB, srcC, 1);
      const std::vector<std::complex<double>> gotP =
          ValidCplx(DecodeCplx(tt, rawP, rig.c_elems), m, n, ldc);
      const std::vector<std::complex<double>> gotO =
          ValidCplx(DecodeCplx(tt, rawO, rig.c_elems), m, n, ldc);
      const std::vector<std::complex<double>> refV = ValidCplx(ref, m, n, ldc);
      const double eRef = RelErrCplx(gotP, refV);
      const double eOff = RelErrCplx(gotP, gotO);
      if (!(eRef <= rtol)) {
        ++failures;
        std::fprintf(stderr, "    [hemm %s side%d uplo%d vs ref] e=%.3e\n", TypeName(tt), side,
                     uplo, eRef);
      }
      if (!(eOff <= rtol)) {
        ++failures;
        std::fprintf(stderr, "    [hemm %s side%d uplo%d vs off] e=%.3e\n", TypeName(tt), side,
                     uplo, eOff);
      }
      // _v2_64 逐位 + 跨运行自洽。
      rig.ResetC();
      const cublasStatus_t rc_64 =
          CallV64(tt, ProdSym(SymName(tt, "hemm", "_v2_64").c_str()), h, side, uplo, m, n,
                  al.Ptr(tt), DPc(rig.aBuf.ptr), lda, DPc(rig.bBuf.ptr), ldb, be.Ptr(tt),
                  DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> raw64((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(raw64.data(), raw64.size());
      if (rc_64 != CUBLAS_STATUS_SUCCESS || raw64 != rawP) {
        ++failures;
        std::fprintf(stderr, "    [hemm _64 %s side%d uplo%d] 与 v2 不逐位一致\n", TypeName(tt),
                     side, uplo);
      }
      rig.ResetC();
      CallV2(tt, prod, h, side, uplo, m, n, al.Ptr(tt), DPc(rig.aBuf.ptr), lda,
             DPc(rig.bBuf.ptr), ldb, be.Ptr(tt), DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> rawP2((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(rawP2.data(), rawP2.size());
      if (rawP != rawP2) {
        ++failures;
        std::fprintf(stderr, "    [hemm %s side%d uplo%d] 跨运行自洽失败\n", TypeName(tt), side,
                     uplo);
      }
    }
  }
  // 钩子 Δ：2 类型 × 4 组合 × 3 产物调用 = 24 local；c=12, z=12（s/d=0 —— hemm 无实数）。
  const ShmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 24 || snap.c != 12 || snap.z != 12 || snap.s != 0 || snap.d != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 24/0/0/12/12）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════════
// 用例 3：三角读取判别（本族核心语义 —— A 另一三角 = 777 判别值 + hemm 对角虚部
//         非零；正确参考必须命中，竞争参考必须不命中〔判别力断言〕）
// ════════════════════════════════════════════════════════════════════════════════
TEST(CublasSymmHemmFamily, TriangleReadSemantics) {
  ShmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  // 代表组合：side=L uplo=L + side=R uplo=U（判别性两面）。
  const int combos[2][2] = {{0, 0}, {1, 1}};
  const int m = 4, n = 3;
  // 4 代表：symm S（fp32 实）/ symm D（fp64 实）/ hemm C（fp32 复）/ hemm Z（fp64 复）。
  const ShmTestType types[4] = {kST, kDT, kCT, kZT};
  const bool hemms[4] = {false, false, true, true};
  for (int ti = 0; ti < 4; ++ti) {
    const ShmTestType tt = types[ti];
    const bool hemm = hemms[ti];
    for (int ci = 0; ci < 2; ++ci) {
      const int side = combos[ci][0], uplo = combos[ci][1];
      const int k = (side == 0) ? m : n;
      const int lda = k + 1, ldb = m + 1, ldc = m + 1;
      ShmRig rig;
      // ⚠ 手工构像（自定义 A）—— 维度字段必须显式设置（未走 Setup → 默认 0 →
      //   c_elems=0 读回全坏，本批自踩）。
      rig.m = m;
      rig.n = n;
      rig.k = k;
      rig.lda = lda;
      rig.ldb = ldb;
      rig.ldc = ldc;
      rig.a_elems = k * lda;
      rig.b_elems = n * ldb;
      rig.c_elems = n * ldc;
      // 自定义 A：只填 uplo 三角；diag = (5+i)+(3+i)i〔hemm 虚部判别〕；
      // 三角内非对角 = distinct 小值；另一三角 = (777,-777) 判别值。
      if (TypeIsCplx(tt)) {
        std::vector<std::complex<double>> A((size_t)lda * k);
        for (int j = 0; j < k; ++j)
          for (int i = 0; i < k; ++i) {
            const bool inTri = (uplo == 0) ? (i >= j) : (i <= j);
            std::complex<double> v;
            if (i == j) {
              v = std::complex<double>(5.0 + i, 3.0 + i);  // 虚部非零
            } else if (inTri) {
              v = std::complex<double>(0.5 + 0.25 * (i + j), 0.125 * (i - j));
            } else {
              v = std::complex<double>(777.0, -777.0);  // 判别值
            }
            A[(size_t)i + (size_t)j * lda] = v;
          }
        rig.aSrc = PackCplx(tt, A);
        std::vector<std::complex<double>> B, C;
        GenMatCplx(m, n, ldb, 3000u + (uint64_t)ti * 10u + (uint64_t)ci, &B);
        GenMatCplx(m, n, ldc, 3100u + (uint64_t)ti * 10u + (uint64_t)ci, &C);
        rig.bSrc = PackCplx(tt, B);
        rig.cSrc = PackCplx(tt, C);
      } else {
        std::vector<double> A((size_t)lda * k, 0.0);
        for (int j = 0; j < k; ++j)
          for (int i = 0; i < k; ++i) {
            const bool inTri = (uplo == 0) ? (i >= j) : (i <= j);
            if (i == j) {
              A[(size_t)i + (size_t)j * lda] = 5.0 + i;
            } else if (inTri) {
              A[(size_t)i + (size_t)j * lda] = 0.5 + 0.25 * (i + j);
            } else {
              A[(size_t)i + (size_t)j * lda] = 777.0;  // 判别值
            }
          }
        rig.aSrc = PackReal(tt, A);
        std::vector<double> B, C;
        GenMatReal(m, n, ldb, 3000u + (uint64_t)ti * 10u + (uint64_t)ci, &B);
        GenMatReal(m, n, ldc, 3100u + (uint64_t)ti * 10u + (uint64_t)ci, &C);
        rig.bSrc = PackReal(tt, B);
        rig.cSrc = PackReal(tt, C);
      }
      rig.aBuf.Put(rig.aSrc.data(), rig.aSrc.size());
      rig.bBuf.Put(rig.bSrc.data(), rig.bSrc.size());
      rig.cBuf.Put(rig.cSrc.data(), rig.cSrc.size());

      ScalarVal al, be;
      al.Set(tt, 1.0, 0.0);
      be.Set(tt, 0.5, 0.0);
      const std::string fam = hemm ? "hemm" : "symm";
      void* prod = ProdSym(SymName(tt, fam.c_str(), "_v2").c_str());
      void* off = OffSym(SymName(tt, fam.c_str(), "_v2").c_str());
      if (!prod || !off) { ++failures; continue; }
      const cublasStatus_t rc_p =
          CallV2(tt, prod, h, side, uplo, m, n, al.Ptr(tt), DPc(rig.aBuf.ptr), lda,
                 DPc(rig.bBuf.ptr), ldb, be.Ptr(tt), DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> rawP((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(rawP.data(), rawP.size());
      rig.ResetC();
      const cublasStatus_t rc_o =
          CallV2(tt, off, h, side, uplo, m, n, al.Ptr(tt), DPc(rig.aBuf.ptr), lda,
                 DPc(rig.bBuf.ptr), ldb, be.Ptr(tt), DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> rawO((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(rawO.data(), rawO.size());
      if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
        ++failures;
        std::fprintf(stderr, "    [tri %s side%d uplo%d] rc 产物=%d 官方=%d\n", TypeName(tt),
                     side, uplo, (int)rc_p, (int)rc_o);
        continue;
      }

      const double rtol = TypeRtol(tt);
      if (TypeIsCplx(tt)) {
        const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
        const std::vector<std::complex<double>> srcB = DecodeCplx(tt, rig.bSrc, rig.b_elems);
        const std::vector<std::complex<double>> srcC = DecodeCplx(tt, rig.cSrc, rig.c_elems);
        const std::complex<double> alg(1.0, 0.0), bel(0.5, 0.0);
        const std::vector<std::complex<double>> gotP =
            ValidCplx(DecodeCplx(tt, rawP, rig.c_elems), m, n, ldc);
        if (!hemm) {
          // symm 复数：mirrorNoConj 必须命中；mirrorC（共轭）必须不命中。
          const std::vector<std::complex<double>> refMirror = ShmRefCplxSymm(
              side, uplo, m, n, lda, ldb, ldc, alg, bel, srcA, srcB, srcC);
          const std::vector<std::complex<double>> refConj =
              ShmRefCplx(side, uplo, m, n, lda, ldb, ldc, alg, bel, srcA, srcB, srcC, 1);
          const double eM = RelErrCplx(gotP, ValidCplx(refMirror, m, n, ldc));
          const double eC = RelErrCplx(gotP, ValidCplx(refConj, m, n, ldc));
          if (!(eM <= rtol)) { ++failures; std::fprintf(stderr, "    [tri symmCplx %s] mirrorNoConj 未命中 e=%.3e\n", TypeName(tt), eM); }
          if (!(eC > rtol)) { ++failures; std::fprintf(stderr, "    [tri symmCplx %s] mirrorC 竟命中（判别力丢失）e=%.3e\n", TypeName(tt), eC); }
        } else {
          // hemm：mirrorC + diagImZero 必须命中；diagImKeep / mirrorNoConj / zero / full
          // 必须不命中。
          const std::vector<std::complex<double>> refOk =
              ShmRefCplx(side, uplo, m, n, lda, ldb, ldc, alg, bel, srcA, srcB, srcC, 1);
          const std::vector<std::complex<double>> refKeep =
              ShmRefCplx(side, uplo, m, n, lda, ldb, ldc, alg, bel, srcA, srcB, srcC, 0);
          const std::vector<std::complex<double>> refNoConj = ShmRefCplxNoConj(
              side, uplo, m, n, lda, ldb, ldc, alg, bel, srcA, srcB, srcC);
          const std::vector<std::complex<double>> refZero =
              ShmRefCplxAlt(side, uplo, m, n, lda, ldb, ldc, alg, bel, 1, srcA, srcB, srcC);
          const std::vector<std::complex<double>> refFull =
              ShmRefCplxAlt(side, uplo, m, n, lda, ldb, ldc, alg, bel, 2, srcA, srcB, srcC);
          const double eOk = RelErrCplx(gotP, ValidCplx(refOk, m, n, ldc));
          const double eKeep = RelErrCplx(gotP, ValidCplx(refKeep, m, n, ldc));
          const double eNoConj = RelErrCplx(gotP, ValidCplx(refNoConj, m, n, ldc));
          const double eZero = RelErrCplx(gotP, ValidCplx(refZero, m, n, ldc));
          const double eFull = RelErrCplx(gotP, ValidCplx(refFull, m, n, ldc));
          if (!(eOk <= rtol)) { ++failures; std::fprintf(stderr, "    [tri hemm %s side%d uplo%d] mirrorC+diagImZero 未命中 e=%.3e\n", TypeName(tt), side, uplo, eOk); }
          if (!(eKeep > rtol)) { ++failures; std::fprintf(stderr, "    [tri hemm %s] diagImKeep 竟命中（对角虚部判别力丢失）\n", TypeName(tt)); }
          if (!(eNoConj > rtol)) { ++failures; std::fprintf(stderr, "    [tri hemm %s] mirrorNoConj 竟命中（共轭判别力丢失）\n", TypeName(tt)); }
          if (!(eZero > rtol)) { ++failures; std::fprintf(stderr, "    [tri hemm %s] zero 竟命中\n", TypeName(tt)); }
          if (!(eFull > rtol)) { ++failures; std::fprintf(stderr, "    [tri hemm %s] full 竟命中\n", TypeName(tt)); }
        }
        // 产物 == 官方（逐位 —— 同一确定性内核语义下容差内；此处断言容差）。
        const std::vector<std::complex<double>> gotO =
            ValidCplx(DecodeCplx(tt, rawO, rig.c_elems), m, n, ldc);
        const double eOff = RelErrCplx(gotP, gotO);
        if (!(eOff <= rtol)) { ++failures; std::fprintf(stderr, "    [tri %s vs off] e=%.3e\n", TypeName(tt), eOff); }
      } else {
        const std::vector<double> srcA = DecodeReal(tt, rig.aSrc, rig.a_elems);
        const std::vector<double> srcB = DecodeReal(tt, rig.bSrc, rig.b_elems);
        const std::vector<double> srcC = DecodeReal(tt, rig.cSrc, rig.c_elems);
        const std::vector<double> gotP = ValidReal(DecodeReal(tt, rawP, rig.c_elems), m, n, ldc);
        // mirror 必须命中；zero / full 必须不命中。
        const std::vector<double> refMirror =
            ShmRefReal(side, uplo, m, n, lda, ldb, ldc, 1.0, 0.5, srcA, srcB, srcC);
        const std::vector<double> refZero =
            ShmRefRealAlt(side, uplo, m, n, lda, ldb, ldc, 1.0, 0.5, 1, srcA, srcB, srcC);
        const std::vector<double> refFull =
            ShmRefRealAlt(side, uplo, m, n, lda, ldb, ldc, 1.0, 0.5, 2, srcA, srcB, srcC);
        const double eM = RelErrReal(gotP, ValidReal(refMirror, m, n, ldc));
        const double eZ = RelErrReal(gotP, ValidReal(refZero, m, n, ldc));
        const double eF = RelErrReal(gotP, ValidReal(refFull, m, n, ldc));
        if (!(eM <= rtol)) { ++failures; std::fprintf(stderr, "    [tri %s side%d uplo%d] mirror 未命中 e=%.3e\n", TypeName(tt), side, uplo, eM); }
        if (!(eZ > rtol)) { ++failures; std::fprintf(stderr, "    [tri %s] zero 竟命中（判别力丢失）\n", TypeName(tt)); }
        if (!(eF > rtol)) { ++failures; std::fprintf(stderr, "    [tri %s] full 竟命中（判别力丢失）\n", TypeName(tt)); }
        const std::vector<double> gotO = ValidReal(DecodeReal(tt, rawO, rig.c_elems), m, n, ldc);
        const double eOff = RelErrReal(gotP, gotO);
        if (!(eOff <= rtol)) { ++failures; std::fprintf(stderr, "    [tri %s vs off] e=%.3e\n", TypeName(tt), eOff); }
      }
    }
  }
  // 钩子 Δ：4 代表 × 2 组合 × 1 产物调用 = 8 local；s=2, d=2, c=2, z=2。
  const ShmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 8 || snap.s != 2 || snap.d != 2 || snap.c != 2 || snap.z != 2) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 8/2/2/2/2）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════════
// 用例 4：alpha/beta 状态机（ab 探针钉死）：α==0∧β==0 → C 不写（哨兵字节级保留）；
//         β=0 + C=NaN → 全 NaN（C 被读）；α=NaN / β=NaN → 全 NaN
// ════════════════════════════════════════════════════════════════════════════════
TEST(CublasSymmHemmFamily, AlphaBetaSemantics) {
  ShmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int m = 3, n = 2, side = 0, uplo = 0;
  // 6 符号：symm S/D/C/Z + hemm C/Z。
  const ShmTestType types[6] = {kST, kDT, kCT, kZT, kCT, kZT};
  const bool hemms[6] = {false, false, false, false, true, true};
  for (int ti = 0; ti < 6; ++ti) {
    const ShmTestType tt = types[ti];
    const bool hemm = hemms[ti];
    const std::string fam = hemm ? "hemm" : "symm";
    void* prod = ProdSym(SymName(tt, fam.c_str(), "_v2").c_str());
    void* off = OffSym(SymName(tt, fam.c_str(), "_v2").c_str());
    if (!prod || !off) { ++failures; continue; }

    // (a) α=0∧β=0 → **C := 0**（写零且不读 C —— ab 探针修正版钉死：a0b0_csent C=7 →
    //     输出 0；a0b0_cnan C=NaN → 输出全零。⚠ 初版「C 不写」预期被本用例证伪）。
    //     值比较 ==（±0 相等 —— 官方写零的符号未钉死，值级判定）。
    {
      ShmRig rig;
      if (!rig.Setup(tt, hemm, side, uplo, m, n, m + 1, m + 1, m + 1,
                     3500u + (uint64_t)ti, 3600u + (uint64_t)ti, 3700u + (uint64_t)ti, 0.0,
                     std::complex<double>(0.0, 0.0))) { ++failures; continue; }
      OverwriteC(tt, &rig, 7.0, 0.0, false);
      ScalarVal al, be;
      al.Set(tt, 0.0, 0.0);
      be.Set(tt, 0.0, 0.0);
      const cublasStatus_t rc_p =
          CallV2(tt, prod, h, side, uplo, m, n, al.Ptr(tt), DPc(rig.aBuf.ptr), rig.lda,
                 DPc(rig.bBuf.ptr), rig.ldb, be.Ptr(tt), DPw(rig.cBuf.ptr), rig.ldc);
      SyncDefault();
      std::vector<char> cAfter((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(cAfter.data(), cAfter.size());
      // 官方（独立缓冲）。
      ShmRig rig2;
      if (!rig2.Setup(tt, hemm, side, uplo, m, n, m + 1, m + 1, m + 1,
                      3500u + (uint64_t)ti, 3600u + (uint64_t)ti, 3700u + (uint64_t)ti, 0.0,
                      std::complex<double>(0.0, 0.0))) { ++failures; continue; }
      OverwriteC(tt, &rig2, 7.0, 0.0, false);
      const cublasStatus_t rc_o =
          CallV2(tt, off, h, side, uplo, m, n, al.Ptr(tt), DPc(rig2.aBuf.ptr), rig2.lda,
                 DPc(rig2.bBuf.ptr), rig2.ldb, be.Ptr(tt), DPw(rig2.cBuf.ptr), rig2.ldc);
      SyncDefault();
      std::vector<char> cAfter2((size_t)rig2.c_elems * TypeElemSize(tt), 0);
      rig2.cBuf.Get(cAfter2.data(), cAfter2.size());
      if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
        ++failures;
        std::fprintf(stderr, "    [ab-zero %s] rc 产物=%d 官方=%d\n", TypeName(tt), (int)rc_p,
                     (int)rc_o);
        continue;
      }
      // 有效块全 0（值比较；±0 相等）。
      bool pZero = true, oZero = true;
      if (TypeIsCplx(tt)) {
        const std::vector<std::complex<double>> pv =
            ValidCplx(DecodeCplx(tt, cAfter, rig.c_elems), m, n, rig.ldc);
        const std::vector<std::complex<double>> ov =
            ValidCplx(DecodeCplx(tt, cAfter2, rig2.c_elems), m, n, rig2.ldc);
        for (const auto& v : pv)
          if (!(v.real() == 0.0 && v.imag() == 0.0)) pZero = false;
        for (const auto& v : ov)
          if (!(v.real() == 0.0 && v.imag() == 0.0)) oZero = false;
      } else {
        const std::vector<double> pv = ValidReal(DecodeReal(tt, cAfter, rig.c_elems), m, n, rig.ldc);
        const std::vector<double> ov =
            ValidReal(DecodeReal(tt, cAfter2, rig2.c_elems), m, n, rig2.ldc);
        for (double v : pv)
          if (!(v == 0.0)) pZero = false;
        for (double v : ov)
          if (!(v == 0.0)) oZero = false;
      }
      if (!pZero) {
        ++failures;
        std::fprintf(stderr, "    [ab-zero %s] 产物有效块非全 0（α=0∧β=0 应写 0）\n", TypeName(tt));
      }
      if (!oZero) {
        ++failures;
        std::fprintf(stderr, "    [ab-zero %s] 官方有效块非全 0（探针钉死应写 0）\n", TypeName(tt));
      }
    }
    // (b) β=0（α=1）+ C=NaN → **输出全有限 = α·sum**（β=0 不读 C —— a1b0_cnan 钉死；
    //     NaN 不传播）。产物 + 官方各自断言全有限 + 产物 vs 官方容差（同为 α·sum）。
    {
      ShmRig rig;
      if (!rig.Setup(tt, hemm, side, uplo, m, n, m + 1, m + 1, m + 1,
                     3510u + (uint64_t)ti, 3610u + (uint64_t)ti, 3710u + (uint64_t)ti, 0.0,
                      std::complex<double>(0.0, 0.0))) { ++failures; continue; }
      OverwriteC(tt, &rig, 0.0, 0.0, true);  // NaN 毒化
      ScalarVal al, be;
      al.Set(tt, 1.0, 0.0);
      be.Set(tt, 0.0, 0.0);
      const cublasStatus_t rc_p =
          CallV2(tt, prod, h, side, uplo, m, n, al.Ptr(tt), DPc(rig.aBuf.ptr), rig.lda,
                 DPc(rig.bBuf.ptr), rig.ldb, be.Ptr(tt), DPw(rig.cBuf.ptr), rig.ldc);
      SyncDefault();
      std::vector<char> cAfter((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(cAfter.data(), cAfter.size());
      ShmRig rig2;
      if (!rig2.Setup(tt, hemm, side, uplo, m, n, m + 1, m + 1, m + 1,
                      3510u + (uint64_t)ti, 3610u + (uint64_t)ti, 3710u + (uint64_t)ti, 0.0,
                      std::complex<double>(0.0, 0.0))) { ++failures; continue; }
      OverwriteC(tt, &rig2, 0.0, 0.0, true);
      const cublasStatus_t rc_o =
          CallV2(tt, off, h, side, uplo, m, n, al.Ptr(tt), DPc(rig2.aBuf.ptr), rig2.lda,
                 DPc(rig2.bBuf.ptr), rig2.ldb, be.Ptr(tt), DPw(rig2.cBuf.ptr), rig2.ldc);
      SyncDefault();
      std::vector<char> cAfter2((size_t)rig2.c_elems * TypeElemSize(tt), 0);
      rig2.cBuf.Get(cAfter2.data(), cAfter2.size());
      if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
        ++failures;
        std::fprintf(stderr, "    [ab-beta0-nan %s] rc 产物=%d 官方=%d\n", TypeName(tt), (int)rc_p,
                     (int)rc_o);
        continue;
      }
      // 全有限判定（NaN/inf 都不许 —— C 未被读）。
      bool pFinite = true, oFinite = true;
      double ePO = 0;
      if (TypeIsCplx(tt)) {
        const std::vector<std::complex<double>> pv =
            ValidCplx(DecodeCplx(tt, cAfter, rig.c_elems), m, n, rig.ldc);
        const std::vector<std::complex<double>> ov =
            ValidCplx(DecodeCplx(tt, cAfter2, rig2.c_elems), m, n, rig2.ldc);
        for (const auto& v : pv)
          if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) pFinite = false;
        for (const auto& v : ov)
          if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) oFinite = false;
        ePO = RelErrCplx(pv, ov);
      } else {
        const std::vector<double> pv =
            ValidReal(DecodeReal(tt, cAfter, rig.c_elems), m, n, rig.ldc);
        const std::vector<double> ov =
            ValidReal(DecodeReal(tt, cAfter2, rig2.c_elems), m, n, rig2.ldc);
        for (double v : pv)
          if (!std::isfinite(v)) pFinite = false;
        for (double v : ov)
          if (!std::isfinite(v)) oFinite = false;
        ePO = RelErrReal(pv, ov);
      }
      if (!pFinite) {
        ++failures;
        std::fprintf(stderr, "    [ab-beta0-nan %s] 产物有效块含非有限（β=0 不应读 C）\n",
                     TypeName(tt));
      }
      if (!oFinite) {
        ++failures;
        std::fprintf(stderr, "    [ab-beta0-nan %s] 官方有效块含非有限（探针钉死应有限）\n",
                     TypeName(tt));
      }
      if (!(ePO <= TypeRtol(tt))) {
        ++failures;
        std::fprintf(stderr, "    [ab-beta0-nan %s] 产物 vs 官方 e=%.3e（同为 α·sum 应容差内）\n",
                     TypeName(tt), ePO);
      }
    }
    // (c) α=NaN（β=0）→ 全 NaN（α 被读传播；C 读不读不可观测 —— α=NaN 主导）。
    {
      ShmRig rig;
      if (!rig.Setup(tt, hemm, side, uplo, m, n, m + 1, m + 1, m + 1,
                     3520u + (uint64_t)ti, 3620u + (uint64_t)ti, 3720u + (uint64_t)ti, 0.0,
                      std::complex<double>(0.0, 0.0))) { ++failures; continue; }
      OverwriteC(tt, &rig, 0.0, 0.0, false);
      ScalarVal al, be;
      al.Set(tt, std::nan(""), 0.0);
      be.Set(tt, 0.0, 0.0);
      const cublasStatus_t rc_p =
          CallV2(tt, prod, h, side, uplo, m, n, al.Ptr(tt), DPc(rig.aBuf.ptr), rig.lda,
                 DPc(rig.bBuf.ptr), rig.ldb, be.Ptr(tt), DPw(rig.cBuf.ptr), rig.ldc);
      SyncDefault();
      std::vector<char> cAfter((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(cAfter.data(), cAfter.size());
      ShmRig rig2;
      if (!rig2.Setup(tt, hemm, side, uplo, m, n, m + 1, m + 1, m + 1,
                      3520u + (uint64_t)ti, 3620u + (uint64_t)ti, 3720u + (uint64_t)ti, 0.0,
                      std::complex<double>(0.0, 0.0))) { ++failures; continue; }
      OverwriteC(tt, &rig2, 0.0, 0.0, false);
      const cublasStatus_t rc_o =
          CallV2(tt, off, h, side, uplo, m, n, al.Ptr(tt), DPc(rig2.aBuf.ptr), rig2.lda,
                 DPc(rig2.bBuf.ptr), rig2.ldb, be.Ptr(tt), DPw(rig2.cBuf.ptr), rig2.ldc);
      SyncDefault();
      std::vector<char> cAfter2((size_t)rig2.c_elems * TypeElemSize(tt), 0);
      rig2.cBuf.Get(cAfter2.data(), cAfter2.size());
      if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
        ++failures;
        continue;
      }
      bool pNan = true, oNan = true;
      if (TypeIsCplx(tt)) {
        pNan = AllNaNcplx(
            ValidCplx(DecodeCplx(tt, cAfter, rig.c_elems), m, n, rig.ldc));
        oNan = AllNaNcplx(
            ValidCplx(DecodeCplx(tt, cAfter2, rig2.c_elems), m, n, rig2.ldc));
      } else {
        pNan = AllNaNReal(ValidReal(DecodeReal(tt, cAfter, rig.c_elems), m, n, rig.ldc));
        oNan = AllNaNReal(ValidReal(DecodeReal(tt, cAfter2, rig2.c_elems), m, n, rig2.ldc));
      }
      if (!pNan) {
        ++failures;
        std::fprintf(stderr, "    [ab-alpha-nan %s] 产物有效块非全 NaN\n", TypeName(tt));
      }
      if (!oNan) {
        ++failures;
        std::fprintf(stderr, "    [ab-alpha-nan %s] 官方有效块非全 NaN\n", TypeName(tt));
      }
    }
    // (d) β=NaN（α=0）→ 全 NaN（β 非精确零 → 读 C → NaN·C 传播；α=0 不短路 ——
    //     短路仅 α=0∧β=0 精确零对）。
    {
      ShmRig rig;
      if (!rig.Setup(tt, hemm, side, uplo, m, n, m + 1, m + 1, m + 1,
                     3530u + (uint64_t)ti, 3630u + (uint64_t)ti, 3730u + (uint64_t)ti, 0.0,
                      std::complex<double>(0.0, 0.0))) { ++failures; continue; }
      OverwriteC(tt, &rig, 0.0, 0.0, false);
      ScalarVal al, be;
      al.Set(tt, 0.0, 0.0);
      be.Set(tt, std::nan(""), 0.0);
      const cublasStatus_t rc_p =
          CallV2(tt, prod, h, side, uplo, m, n, al.Ptr(tt), DPc(rig.aBuf.ptr), rig.lda,
                 DPc(rig.bBuf.ptr), rig.ldb, be.Ptr(tt), DPw(rig.cBuf.ptr), rig.ldc);
      SyncDefault();
      std::vector<char> cAfter((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(cAfter.data(), cAfter.size());
      ShmRig rig2;
      if (!rig2.Setup(tt, hemm, side, uplo, m, n, m + 1, m + 1, m + 1,
                      3530u + (uint64_t)ti, 3630u + (uint64_t)ti, 3730u + (uint64_t)ti, 0.0,
                      std::complex<double>(0.0, 0.0))) { ++failures; continue; }
      OverwriteC(tt, &rig2, 0.0, 0.0, false);
      const cublasStatus_t rc_o =
          CallV2(tt, off, h, side, uplo, m, n, al.Ptr(tt), DPc(rig2.aBuf.ptr), rig2.lda,
                 DPc(rig2.bBuf.ptr), rig2.ldb, be.Ptr(tt), DPw(rig2.cBuf.ptr), rig2.ldc);
      SyncDefault();
      std::vector<char> cAfter2((size_t)rig2.c_elems * TypeElemSize(tt), 0);
      rig2.cBuf.Get(cAfter2.data(), cAfter2.size());
      if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
        ++failures;
        continue;
      }
      bool pNan = true, oNan = true;
      if (TypeIsCplx(tt)) {
        pNan = AllNaNcplx(
            ValidCplx(DecodeCplx(tt, cAfter, rig.c_elems), m, n, rig.ldc));
        oNan = AllNaNcplx(
            ValidCplx(DecodeCplx(tt, cAfter2, rig2.c_elems), m, n, rig2.ldc));
      } else {
        pNan = AllNaNReal(ValidReal(DecodeReal(tt, cAfter, rig.c_elems), m, n, rig.ldc));
        oNan = AllNaNReal(ValidReal(DecodeReal(tt, cAfter2, rig2.c_elems), m, n, rig2.ldc));
      }
      if (!pNan) {
        ++failures;
        std::fprintf(stderr, "    [ab-beta-nan %s] 产物有效块非全 NaN\n", TypeName(tt));
      }
      if (!oNan) {
        ++failures;
        std::fprintf(stderr, "    [ab-beta-nan %s] 官方有效块非全 NaN\n", TypeName(tt));
      }
    }
  }
  // 钩子 Δ：6 符号 × 4 子案例 = 24 local（全本地 —— 零/NaN 都是合法输入）。
  const ShmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 24) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu（期望 24）\n", snap.local);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════════
// 用例 5：DEVICE 指针模式 → 转发（hybrid 正常面，非 EP）：pointer_mode 计数 +1 +
//         local 不动 + rc 一致；恢复 HOST 后本地上。⚠ alpha/beta 设备缓冲（禁
//         host-stack 标量 —— 任务书红线）
// ════════════════════════════════════════════════════════════════════════════════
TEST(CublasSymmHemmFamily, PointerModeDeviceForward) {
  ShmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int m = 4, n = 3, side = 0, uplo = 0;
  SetPointerModeFn setMode = OffSetPointerMode();
  if (!setMode) {
    OffDestroy()(h);
    SKIP_TEST("SetPointerMode 不可用");
    return;
  }
  const ShmTestType types[6] = {kST, kDT, kCT, kZT, kCT, kZT};
  const bool hemms[6] = {false, false, false, false, true, true};
  for (int ti = 0; ti < 6; ++ti) {
    const ShmTestType tt = types[ti];
    const bool hemm = hemms[ti];
    const std::string fam = hemm ? "hemm" : "symm";
    ShmRig rig;
    if (!rig.Setup(tt, hemm, side, uplo, m, n, m + 1, m + 1, m + 1,
                   3800u + (uint64_t)ti, 3900u + (uint64_t)ti, 4000u + (uint64_t)ti, 0.0,
                   std::complex<double>(0.0, 0.0))) { ++failures; continue; }
    // alpha/beta 设备缓冲（DEVICE 模式语义）。
    ScalarVal al, be;
    al.Set(tt, 2.0, -0.5);
    be.Set(tt, 0.5, -0.25);
    DevBuf alDev, beDev;
    if (!alDev.Put(al.Ptr(tt), (size_t)TypeElemSize(tt)) ||
        !beDev.Put(be.Ptr(tt), (size_t)TypeElemSize(tt))) { ++failures; continue; }
    void* prod = ProdSym(SymName(tt, fam.c_str(), "_v2").c_str());
    void* off = OffSym(SymName(tt, fam.c_str(), "_v2").c_str());
    if (!prod || !off) { ++failures; continue; }

    if (setMode(h, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    const ShmSnapshot before = SnapshotHooks(hooks);
    const cublasStatus_t rc_p =
        CallV2(tt, prod, h, side, uplo, m, n, DPc(alDev.ptr), DPc(rig.aBuf.ptr), rig.lda,
               DPc(rig.bBuf.ptr), rig.ldb, DPc(beDev.ptr), DPw(rig.cBuf.ptr), rig.ldc);
    SyncDefault();
    const cublasStatus_t rc_o =
        CallV2(tt, off, h, side, uplo, m, n, DPc(alDev.ptr), DPc(rig.aBuf.ptr), rig.lda,
               DPc(rig.bBuf.ptr), rig.ldb, DPc(beDev.ptr), DPw(rig.cBuf.ptr), rig.ldc);
    SyncDefault();
    const ShmSnapshot after = SnapshotHooks(hooks);
    if (rc_p != rc_o) {
      ++failures;
      std::fprintf(stderr, "    [ptrmode %s] rc 不一致：产物=%d 官方=%d\n", TypeName(tt), (int)rc_p,
                   (int)rc_o);
    }
    const unsigned long long dMode =
        after.reject[kShmRejectPointerMode] - before.reject[kShmRejectPointerMode];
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
    rig.ResetC();
    const ShmSnapshot before2 = SnapshotHooks(hooks);
    const cublasStatus_t rc_h =
        CallV2(tt, prod, h, side, uplo, m, n, al.Ptr(tt), DPc(rig.aBuf.ptr), rig.lda,
               DPc(rig.bBuf.ptr), rig.ldb, be.Ptr(tt), DPw(rig.cBuf.ptr), rig.ldc);
    SyncDefault();
    const ShmSnapshot after2 = SnapshotHooks(hooks);
    if (rc_h != CUBLAS_STATUS_SUCCESS || after2.local != before2.local + 1) {
      ++failures;
      std::fprintf(stderr, "    [ptrmode %s] 恢复 HOST 后未本地（rc=%d localΔ=%llu）\n",
                   TypeName(tt), (int)rc_h, after2.local - before2.local);
    }
  }
  // 钩子 Δ：6 local（s=1, d=1, c=2, z=2 —— hemm C/Z 各一）。
  const ShmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 6 || snap.s != 1 || snap.d != 1 || snap.c != 2 || snap.z != 2) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 6/1/1/2/2）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════════
// 用例 6：退化路由（官方健康路径 → 转发 + 计数 + rc 一致 + local 不动）+ 混叠
//   ⚠ 排除 nullA/nullB（官方 rc=0 + 异步 fault 700 污染上下文 —— 隔离探针 deg_*
//     覆盖；§9.2.1#3 + LU/QR 坑#4）。hemm 抽查（C side7/uplofull）证共用准入链。
// ════════════════════════════════════════════════════════════════════════════════
TEST(CublasSymmHemmFamily, ForwardDegenerateRouting) {
  ShmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const ShmTestType tt = kST;  // 代表类型（S；rc 行为 dtype 无关 —— deg_Z/hC 抽查探针）
  const int m = 4, n = 3;
  const int k = m, lda0 = k + 1, ldb0 = m + 1, ldc0 = m + 1;
  void* prod = ProdSym(SymName(tt, "symm", "_v2").c_str());
  void* off = OffSym(SymName(tt, "symm", "_v2").c_str());
  if (!prod || !off) { EXPECT_EQ(1, 0); OffDestroy()(h); return; }

  ShmRig rig;
  if (!rig.Setup(tt, false, 0, 0, m, n, lda0, ldb0, ldc0, 4500u, 4600u, 4700u, 0.0,
                 std::complex<double>(0.0, 0.0))) { EXPECT_EQ(1, 0); OffDestroy()(h); return; }
  ScalarVal al, be;
  al.Set(tt, 1.0, 0.0);
  be.Set(tt, 0.5, 0.0);
  const void* A = DPc(rig.aBuf.ptr);
  const void* B = DPc(rig.bBuf.ptr);
  void* C = DPw(rig.cBuf.ptr);

  auto route = [&](const char* name, int reason, int side, int uplo, int mm, int nn, int lda,
                   int ldb, int ldc, const void* aa, const void* bb, void* cc, const void* aal,
                   const void* bel, cublasHandle_t hh) {
    RunRoute(hooks, name, reason,
             [&]() { return CallV2(tt, prod, hh, side, uplo, mm, nn, aal, aa, lda, bb, ldb, bel, cc, ldc); },
             [&]() { return CallV2(tt, off, hh, side, uplo, mm, nn, aal, aa, lda, bb, ldb, bel, cc, ldc); },
             &failures);
    SyncDefault();  // 每 case 后 sync（防异步残留 —— 坑#4 纪律）
  };

  route("side7", kShmRejectSideInvalid, 7, 0, m, n, lda0, ldb0, ldc0, A, B, C, al.Ptr(tt),
        be.Ptr(tt), h);
  route("uplofull", kShmRejectUploInvalid, 0, 2, m, n, lda0, ldb0, ldc0, A, B, C, al.Ptr(tt),
        be.Ptr(tt), h);
  route("uplo7", kShmRejectUploInvalid, 0, 7, m, n, lda0, ldb0, ldc0, A, B, C, al.Ptr(tt),
        be.Ptr(tt), h);
  route("m0", kShmRejectShapeNonPositive, 0, 0, 0, n, lda0, ldb0, ldc0, A, B, C, al.Ptr(tt),
        be.Ptr(tt), h);
  route("n0", kShmRejectShapeNonPositive, 0, 0, m, 0, lda0, ldb0, ldc0, A, B, C, al.Ptr(tt),
        be.Ptr(tt), h);
  route("mneg", kShmRejectShapeNonPositive, 0, 0, -1, n, lda0, ldb0, ldc0, A, B, C, al.Ptr(tt),
        be.Ptr(tt), h);
  route("nneg", kShmRejectShapeNonPositive, 0, 0, m, -1, lda0, ldb0, ldc0, A, B, C, al.Ptr(tt),
        be.Ptr(tt), h);
  route("lda_small", kShmRejectLeadingDim, 0, 0, m, n, k - 1, ldb0, ldc0, A, B, C, al.Ptr(tt),
        be.Ptr(tt), h);
  route("ldb_small", kShmRejectLeadingDim, 0, 0, m, n, lda0, m - 1, ldc0, A, B, C, al.Ptr(tt),
        be.Ptr(tt), h);
  route("ldc_small", kShmRejectLeadingDim, 0, 0, m, n, lda0, ldb0, m - 1, A, B, C, al.Ptr(tt),
        be.Ptr(tt), h);
  route("nullhandle", kShmRejectNullHandle, 0, 0, m, n, lda0, ldb0, ldc0, A, B, C, al.Ptr(tt),
        be.Ptr(tt), nullptr);
  route("nullalpha", kShmRejectNullPointer, 0, 0, m, n, lda0, ldb0, ldc0, A, B, C, nullptr,
        be.Ptr(tt), h);
  route("nullbeta", kShmRejectNullPointer, 0, 0, m, n, lda0, ldb0, ldc0, A, B, C, al.Ptr(tt),
        nullptr, h);
  route("nullC", kShmRejectNullPointer, 0, 0, m, n, lda0, ldb0, ldc0, A, B, nullptr, al.Ptr(tt),
        be.Ptr(tt), h);

  // hemm 抽查（C）：side7 / uplofull —— 证 hemm 共用同一准入链与计数器。
  // ⚠ 直接 RunRoute（route lambda 捕获 tt=kST 不适用 hemm 符号）。
  {
    void* hprod = ProdSym(SymName(kCT, "hemm", "_v2").c_str());
    void* hoff = OffSym(SymName(kCT, "hemm", "_v2").c_str());
    if (hprod && hoff) {
      ShmRig rigC;
      if (rigC.Setup(kCT, true, 0, 0, m, n, lda0, ldb0, ldc0, 4510u, 4610u, 4710u, 0.0,
                     std::complex<double>(0.0, 0.0))) {
        ScalarVal alc, bec;
        alc.Set(kCT, 1.0, 0.0);
        bec.Set(kCT, 0.5, 0.0);
        const void* hA = DPc(rigC.aBuf.ptr);
        const void* hB = DPc(rigC.bBuf.ptr);
        void* hC = DPw(rigC.cBuf.ptr);
        RunRoute(hooks, "hemm_side7", kShmRejectSideInvalid,
                 [&]() { return CallV2(kCT, hprod, h, 7, 0, m, n, alc.Ptr(kCT), hA, lda0, hB, ldb0, bec.Ptr(kCT), hC, ldc0); },
                 [&]() { return CallV2(kCT, hoff, h, 7, 0, m, n, alc.Ptr(kCT), hA, lda0, hB, ldb0, bec.Ptr(kCT), hC, ldc0); },
                 &failures);
        SyncDefault();
        RunRoute(hooks, "hemm_uplofull", kShmRejectUploInvalid,
                 [&]() { return CallV2(kCT, hprod, h, 0, 2, m, n, alc.Ptr(kCT), hA, lda0, hB, ldb0, bec.Ptr(kCT), hC, ldc0); },
                 [&]() { return CallV2(kCT, hoff, h, 0, 2, m, n, alc.Ptr(kCT), hA, lda0, hB, ldb0, bec.Ptr(kCT), hC, ldc0); },
                 &failures);
        SyncDefault();
      }
    }
  }

  // 混叠 C==B / C==A（官方静默损坏 → 转发忠实；产物/官方各自独立缓冲 —— 共用会让
  // 第一次调用的损坏输出成为第二次输入 → 假不等；trsm alias 先例）。
  auto aliasRoute = [&](const char* name, bool cIsB) {
    DevBuf aP, bP, aO, bO;
    if (!aP.Put(rig.aSrc.data(), rig.aSrc.size()) ||
        !bP.Put(rig.bSrc.data(), rig.bSrc.size()) ||
        !aO.Put(rig.aSrc.data(), rig.aSrc.size()) ||
        !bO.Put(rig.bSrc.data(), rig.bSrc.size())) { ++failures; return; }
    // C 指针 = B（cIsB）或 A（!cIsB）缓冲。
    void* cP = cIsB ? DPw(bP.ptr) : DPw(aP.ptr);
    void* cO = cIsB ? DPw(bO.ptr) : DPw(aO.ptr);
    const ShmSnapshot before = SnapshotHooks(hooks);
    const cublasStatus_t rc_p =
        CallV2(tt, prod, h, 0, 0, m, n, al.Ptr(tt), DPc(aP.ptr), lda0, DPc(bP.ptr), ldb0,
               be.Ptr(tt), cP, ldc0);
    SyncDefault();
    const cublasStatus_t rc_o =
        CallV2(tt, off, h, 0, 0, m, n, al.Ptr(tt), DPc(aO.ptr), lda0, DPc(bO.ptr), ldb0,
               be.Ptr(tt), cO, ldc0);
    SyncDefault();
    const ShmSnapshot after = SnapshotHooks(hooks);
    if (rc_p != rc_o) {
      ++failures;
      std::fprintf(stderr, "    [alias %s] rc 不一致：产物=%d 官方=%d\n", name, (int)rc_p, (int)rc_o);
    }
    const unsigned long long dAlias =
        after.reject[kShmRejectAliasing] - before.reject[kShmRejectAliasing];
    if (dAlias != 1) {
      ++failures;
      std::fprintf(stderr, "    [alias %s] aliasing 计数 Δ=%llu（期望 1）\n", name, dAlias);
    }
    if (after.local != before.local) {
      ++failures;
      std::fprintf(stderr, "    [alias %s] local 动了（应转发）\n", name);
    }
    // 输出逐位一致（都是官方算的 —— 转发忠实）。读回混叠缓冲（A 或 B）。
    DevBuf& outBuf = cIsB ? bP : aP;
    DevBuf& outBufO = cIsB ? bO : aO;
    const size_t outBytes = cIsB ? (size_t)rig.b_elems * TypeElemSize(tt)
                                 : (size_t)rig.a_elems * TypeElemSize(tt);
    std::vector<char> outP(outBytes, 0), outO(outBytes, 0);
    outBuf.Get(outP.data(), outP.size());
    outBufO.Get(outO.data(), outO.size());
    if (outP != outO) {
      ++failures;
      std::fprintf(stderr, "    [alias %s] 产物输出 != 官方输出（转发应逐位一致）\n", name);
    }
  };
  aliasRoute("cb", true);
  aliasRoute("ca", false);

  // 计数向量精确匹配（11 维 —— 除上述 case 外全 0）。
  const ShmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu（期望 0 —— 全转发）\n", snap.local);
  }
  const unsigned long long expectReject[11] = {
      /*null_handle*/ 1, /*null_pointer*/ 3, /*side_invalid*/ 2, /*uplo_invalid*/ 3,
      /*shape_nonpositive*/ 4, /*leading_dim*/ 3, /*dim_too_large*/ 0, /*pointer_mode*/ 0,
      /*stream*/ 0, /*aliasing*/ 2, /*driver_launch*/ 0};
  for (int i = 0; i < 11; ++i) {
    if (snap.reject[static_cast<size_t>(i)] != expectReject[i]) {
      ++failures;
      std::fprintf(stderr, "    [hooks] reject[%d]=%llu（期望 %llu）\n", i,
                   snap.reject[static_cast<size_t>(i)], expectReject[i]);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════════
// 用例 7：v1 legacy（char 语义 vs CPU 参考 —— 值不调官方 v1〔SA-0120 纪律〕；
//         非法 char → 转发官方 XERBLA no-op〔探针实证健康 C 不变〕→ C 不变 + 计数）
// ════════════════════════════════════════════════════════════════════════════════
TEST(CublasSymmHemmFamily, V1LegacySemantics) {
  ShmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int m = 4, n = 3;
  // 6 符号：symm S/D/C/Z + hemm C/Z；2 个 char 变体：('l','l') L/L + ('r','u') R/U。
  const ShmTestType types[6] = {kST, kDT, kCT, kZT, kCT, kZT};
  const bool hemms[6] = {false, false, false, false, true, true};
  const char variants[2][2] = {{'l', 'l'}, {'r', 'u'}};
  for (int ti = 0; ti < 6; ++ti) {
    const ShmTestType tt = types[ti];
    const bool hemm = hemms[ti];
    const std::string fam = hemm ? "hemm" : "symm";
    void* prod = ProdSym(SymName(tt, fam.c_str(), "").c_str());
    if (!prod) { ++failures; continue; }
    for (int vi = 0; vi < 2; ++vi) {
      const int side = (variants[vi][0] == 'r' || variants[vi][0] == 'R') ? 1 : 0;
      const int uplo = (variants[vi][1] == 'u' || variants[vi][1] == 'U') ? 1 : 0;
      const int k = (side == 0) ? m : n;
      const int lda = k + 1, ldb = m + 1, ldc = m + 1;
      ShmRig rig;
      if (!rig.Setup(tt, hemm, side, uplo, m, n, lda, ldb, ldc,
                     5000u + (uint64_t)ti * 20u + (uint64_t)vi,
                     5100u + (uint64_t)ti * 20u + (uint64_t)vi,
                     5200u + (uint64_t)ti * 20u + (uint64_t)vi, 0.0,
                     std::complex<double>(0.0, 0.0))) { ++failures; continue; }
      ScalarVal al, be;
      al.Set(tt, 2.0, -0.5);
      be.Set(tt, 0.5, -0.25);
      CallV1(tt, prod, variants[vi][0], variants[vi][1], m, n, al.Ptr(tt), DPc(rig.aBuf.ptr),
             lda, DPc(rig.bBuf.ptr), ldb, be.Ptr(tt), DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      // vs CPU 参考（mirror / mirrorC+diagImZero —— 探针钉死规则）。
      const double rtol = TypeRtol(tt);
      if (TypeIsCplx(tt)) {
        const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
        const std::vector<std::complex<double>> srcB = DecodeCplx(tt, rig.bSrc, rig.b_elems);
        const std::vector<std::complex<double>> srcC = DecodeCplx(tt, rig.cSrc, rig.c_elems);
        const std::complex<double> alg(2.0, -0.5), bel(0.5, -0.25);
        const std::vector<std::complex<double>> ref = hemm
            ? ShmRefCplx(side, uplo, m, n, lda, ldb, ldc, alg, bel, srcA, srcB, srcC, 1)
            : ShmRefCplxSymm(side, uplo, m, n, lda, ldb, ldc, alg, bel, srcA, srcB, srcC);
        const std::vector<std::complex<double>> got =
            ValidCplx(rig.ReadCCplx(tt), m, n, ldc);
        const double e = RelErrCplx(got, ValidCplx(ref, m, n, ldc));
        if (!(e <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [v1 %s %c%c vs ref] e=%.3e\n", TypeName(tt), variants[vi][0],
                       variants[vi][1], e);
        }
      } else {
        const std::vector<double> srcA = DecodeReal(tt, rig.aSrc, rig.a_elems);
        const std::vector<double> srcB = DecodeReal(tt, rig.bSrc, rig.b_elems);
        const std::vector<double> srcC = DecodeReal(tt, rig.cSrc, rig.c_elems);
        const std::vector<double> ref =
            ShmRefReal(side, uplo, m, n, lda, ldb, ldc, 2.0, 0.5, srcA, srcB, srcC);
        const std::vector<double> got = ValidReal(rig.ReadCReal(tt), m, n, ldc);
        const double e = RelErrReal(got, ValidReal(ref, m, n, ldc));
        if (!(e <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [v1 %s %c%c vs ref] e=%.3e\n", TypeName(tt), variants[vi][0],
                       variants[vi][1], e);
        }
      }
    }
    // 非法 char：('x','l') → side_invalid；('l','x') → uplo_invalid。C 不变 + 计数。
    for (int di = 0; di < 2; ++di) {
      const char cs = (di == 0) ? 'x' : 'l';
      const char cu = (di == 0) ? 'l' : 'x';
      const int reason = (di == 0) ? kShmRejectSideInvalid : kShmRejectUploInvalid;
      ShmRig rig;
      if (!rig.Setup(tt, hemm, 0, 0, m, n, m + 1, m + 1, m + 1,
                     5300u + (uint64_t)ti, 5400u + (uint64_t)ti, 5500u + (uint64_t)ti, 0.0,
                     std::complex<double>(0.0, 0.0))) { ++failures; continue; }
      const std::vector<char> cBefore = rig.cSrc;
      ScalarVal al, be;
      al.Set(tt, 1.0, 0.0);
      be.Set(tt, 0.5, 0.0);
      const ShmSnapshot before = SnapshotHooks(hooks);
      CallV1(tt, prod, cs, cu, m, n, al.Ptr(tt), DPc(rig.aBuf.ptr), m + 1, DPc(rig.bBuf.ptr),
             m + 1, be.Ptr(tt), DPw(rig.cBuf.ptr), m + 1);
      SyncDefault();
      std::vector<char> cAfter((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(cAfter.data(), cAfter.size());
      const ShmSnapshot after = SnapshotHooks(hooks);
      if (cBefore != cAfter) {
        ++failures;
        std::fprintf(stderr, "    [v1deg %s %c%c] C 被写（官方 XERBLA no-op 应不变）\n",
                     TypeName(tt), cs, cu);
      }
      const unsigned long long dR =
          after.reject[static_cast<size_t>(reason)] - before.reject[static_cast<size_t>(reason)];
      if (dR != 1) {
        ++failures;
        std::fprintf(stderr, "    [v1deg %s %c%c] reason=%d 计数 Δ=%llu（期望 1）\n", TypeName(tt),
                     cs, cu, reason, dR);
      }
      if (after.local != before.local) {
        ++failures;
        std::fprintf(stderr, "    [v1deg %s] local 动了（应转发）\n", TypeName(tt));
      }
    }
  }
  // 钩子 Δ：6 符号 × 2 变体 = 12 local（s=2, d=2, c=4, z=4）；非法 char 全转发
  // （side_invalid=6, uplo_invalid=6）。
  const ShmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 12 || snap.s != 2 || snap.d != 2 || snap.c != 4 || snap.z != 4) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 12/2/2/4/4）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  if (snap.reject[kShmRejectSideInvalid] != 6 || snap.reject[kShmRejectUploInvalid] != 6) {
    ++failures;
    std::fprintf(stderr, "    [hooks] side_invalid=%llu uplo_invalid=%llu（期望 6/6）\n",
                 snap.reject[kShmRejectSideInvalid], snap.reject[kShmRejectUploInvalid]);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════════
// 用例 8：binding 申报（18 符号 STB_GLOBAL + defined；8 钩子存在）—— 仅需产物
// ════════════════════════════════════════════════════════════════════════════════
TEST(CublasSymmHemmFamily, BindingAll18AreGlobal) {
  const std::string product = ProductPath();
  if (product.empty() || !opencuda::common::FileExists(product)) SKIP_TEST("找不到产物");
  int failures = 0;
  // symm 12：4 类型 × {"", "_v2", "_v2_64"}；hemm 6：C/Z × 同 suffix。
  static const char* const kSuffixes[3] = {"", "_v2", "_v2_64"};
  for (int t = 0; t < 4; ++t) {
    const ShmTestType tt = static_cast<ShmTestType>(t);
    for (int s = 0; s < 3; ++s) {
      const std::string name = SymName(tt, "symm", kSuffixes[s]);
      const opencuda::cublas_test::DynamicSymbolInfo info = QueryDynamicSymbol(product, name);
      if (info.binding != SymbolBinding::kGlobal || !info.defined || !info.is_function) {
        ++failures;
        std::fprintf(stderr, "    [binding] %s binding=%d defined=%d func=%d\n", name.c_str(),
                     (int)info.binding, (int)info.defined, (int)info.is_function);
      }
    }
  }
  for (int t = 2; t < 4; ++t) {
    const ShmTestType tt = static_cast<ShmTestType>(t);
    for (int s = 0; s < 3; ++s) {
      const std::string name = SymName(tt, "hemm", kSuffixes[s]);
      const opencuda::cublas_test::DynamicSymbolInfo info = QueryDynamicSymbol(product, name);
      if (info.binding != SymbolBinding::kGlobal || !info.defined || !info.is_function) {
        ++failures;
        std::fprintf(stderr, "    [binding] %s binding=%d defined=%d func=%d\n", name.c_str(),
                     (int)info.binding, (int)info.defined, (int)info.is_function);
      }
    }
  }
  // 8 钩子存在。
  static const char* const kHooks[8] = {
      "opencuda_cublas_symmhemm_local_count",
      "opencuda_cublas_symmhemm_s_local_count",
      "opencuda_cublas_symmhemm_d_local_count",
      "opencuda_cublas_symmhemm_c_local_count",
      "opencuda_cublas_symmhemm_z_local_count",
      "opencuda_cublas_symmhemm_reject_count",
      "opencuda_cublas_symmhemm_reject_summary",
      "opencuda_cublas_symmhemm_admit_reset_stats",
  };
  for (const char* hk : kHooks) {
    if (ProdSym(hk) == nullptr) {
      ++failures;
      std::fprintf(stderr, "    [hook] 缺 %s\n", hk);
    }
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════════
// 用例 9：reset 全清零（仅需产物钩子）
// ════════════════════════════════════════════════════════════════════════════════
TEST(CublasSymmHemmFamily, ResetZeroesAllCounters) {
  ShmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  // 制造一些计数（本地 + 拒绝各一）。
  const int m = 4, n = 3, lda = 5, ldb = 5, ldc = 5;
  ShmRig rig;
  if (!rig.Setup(kST, false, 0, 0, m, n, lda, ldb, ldc, 880u, 881u, 882u, 0.0,
                 std::complex<double>(0.0, 0.0))) { OffDestroy()(h); SKIP_TEST("setup"); return; }
  ScalarVal al, be;
  al.Set(kST, 1.0, 0.0);
  be.Set(kST, 0.0, 0.0);
  void* prod = ProdSym("cublasSsymm_v2");
  CallV2(kST, prod, h, 0, 0, m, n, al.Ptr(kST), DPc(rig.aBuf.ptr), lda, DPc(rig.bBuf.ptr), ldb,
         be.Ptr(kST), DPw(rig.cBuf.ptr), ldc);
  SyncDefault();
  CallV2(kST, prod, h, 7, 0, m, n, al.Ptr(kST), DPc(rig.aBuf.ptr), lda, DPc(rig.bBuf.ptr), ldb,
         be.Ptr(kST), DPw(rig.cBuf.ptr), ldc);
  SyncDefault();
  hooks.reset();
  const ShmSnapshot snap = SnapshotHooks(hooks);
  int failures = 0;
  if (snap.local != 0 || snap.s != 0 || snap.d != 0 || snap.c != 0 || snap.z != 0) {
    ++failures;
    std::fprintf(stderr, "    [reset] local/s/d/c/z 未清零\n");
  }
  for (int i = 0; i < kShmReasonCount; ++i) {
    if (snap.reject[static_cast<size_t>(i)] != 0) {
      ++failures;
      std::fprintf(stderr, "    [reset] reject[%d] 未清零\n", i);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════════
// 用例 10：枚举契约（11 条名字 + 顺序钉死 + 越界防御）—— 仅需产物钩子
// ════════════════════════════════════════════════════════════════════════════════
TEST(CublasSymmHemmFamily, ReasonEnumLayoutIsStable) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  CountFn reject = (CountFn)ProdSym("opencuda_cublas_symmhemm_reject_count");
  ASSERT_TRUE(reject != nullptr);
  static const char* const kNames[kShmReasonCount] = {
      "null_handle",       "null_pointer",      "side_invalid",     "uplo_invalid",
      "shape_nonpositive", "leading_dim",       "dim_too_large",    "pointer_mode",
      "stream",            "aliasing",          "driver_launch"};
  // 名字直接核 stats 头（测试二进制与产物链接同一头 —— SA-0125 同款）。
  for (int i = 0; i < kShmReasonCount; ++i) {
    EXPECT_STR_EQ(opencuda::cublas::ShmRejectReasonName(i), kNames[i]);
  }
  if (kShmReasonCount != 11) {
    EXPECT_EQ(kShmReasonCount, 11);
  }
  // 越界防御：reject_count(-1) / reject_count(kCount) 返回 0（不崩）。
  EXPECT_EQ(reject(-1), 0ull);
  EXPECT_EQ(reject(kShmReasonCount), 0ull);
  // summary 契约：reset 后为空串（clear 不重建；下次 Note* 重建）—— 沿 SA-0125/0126。
  ResetFn reset = (ResetFn)ProdSym("opencuda_cublas_symmhemm_admit_reset_stats");
  ASSERT_TRUE(reset != nullptr);
  reset();
  const char* const summaryPtr =
      ((const char* (*)(void))ProdSym("opencuda_cublas_symmhemm_reject_summary"))();
  EXPECT_STR_EQ(summaryPtr, "");
}
