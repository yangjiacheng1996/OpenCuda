// OpenCuda · 单元测试 · trmm 三角矩阵乘族（SA-0130）
//
// 任务：T-cublas-v1-l3-trmm · SA-0130（阶段 3 批 6：(S|D|C|Z)trmm{,_v2,_v2_64} 12 符号 W→T）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   SA-0130 给 12 个 W 符号加强定义（本地 = 新内核 trmm_kernel.cu；一向量（列/行）
//   一线程 grid-stride；扫描方向按 (side,uplo,trans) 判定 = v1 原地安全根基；固定序
//   → 跨运行逐位自洽）：
//   → 数值容差：trmm（4 类型 × 8 代表组合〔覆盖全部 8 个 (side,uplo,trans) 扫描方向
//     类 + diag + trans=C 共轭〕× {v2, _v2_64}）：产物 vs CPU 高精度参考（容差）+
//     产物 vs 官方（容差）+ 跨运行逐位自洽 + 钩子 Δ。容差（探针实测裕量 ≥98×）：
//     fp32 输出（S/C）rtol=1e-5；fp64 输出（D/Z）rtol=1e-10。
//   → **复数 trans=C = 共轭转置 A^H**（sem/tri 探针 zero+conj 命中钉死；⚠ 与 syrk
//     族无共轭不同 —— 双解释对照：产物 vs 官方 + vs conj 参考 err≈0）。
//   → **zero-outside 三角读取**（tri 哨兵探针钉死）：CPU 参照按 zero-outside 构造；
//     非对称哨兵 A 由探针承担（sem/tri），单测用良态零填充 A + 参照互证。
//   → alpha 语义（alpha 探针钉死 —— 纯自然 IEEE 无特例）：=0 → C=0（写零是计算结果；
//     C=NaN 预填 → 产物全零 = C 不读）；=NaN → 全 NaN（产物 + 官方，值级）；
//     =±inf → 只断言 rc 一致（组成 S/D=inf / C/Z=NaN —— 探针钉死的诚实差异，
//     病态角点无框架观测，报告 §已知限制）。
//   → **DEVICE 指针模式 → 转发（hybrid 正常面）**：pointer_mode 计数 +1 + local
//     不动 + rc 一致；恢复 HOST 后本地上 again。⚠ alpha 设备缓冲（禁 host-stack）。
//   → 退化路由（探针实证官方健康 → 转发 + 计数 + rc 一致 + local 不动）：
//     side7/uplofull/uplo7/trans3(OP_CONJG)/trans7/diag7/diag2/m0/n0/mneg/nneg/
//     lda_small/ldb_small/ldc_small/nullhandle/nullalpha/nullC/nullA/nullB（S 代表 ——
//     deg 探针 S 全 rc 同步干净：nullA/B/C/alpha=7、nullhandle=1）/ 混叠 C==A、C==B
//     （官方混叠正确计算 —— alias 探针；转发忠实 → 断言 rc + 计数 + local 不动 +
//     产物输出 == 官方输出逐位〔都是官方算的〕；产物/官方独立缓冲）。
//     **排除**：D/Z nullA/nullB（官方异步 fault 700）/ D/Z nullalpha（官方**段错误**
//     —— deg 探针 rc=139 core dump）—— 污染上下文（§9.2.1#3 + LU/QR 坑#4）；
//     隔离探针 deg_* 覆盖 + 代码评审（null_pointer 准入路径）。
//   → v1 legacy：char 语义 vs CPU 参考（**值不调官方 v1** —— 沿 SA-0120 纪律；探针
//     实证 v1 不毒化 poison_clean=1）；5 组合覆盖双 side 扫描方向；非法 char →
//     转发官方 XERBLA no-op（v1c 探针实证健康 B 不变）→ 断言 B 不变 + 计数。
//     **v1 原地是扫描方向的最大考验**（in-place + zero-outside 推导）—— 全方向类覆盖。
//   → UNIT 对角忽略：NaN 毒化对角 + diag=UNIT → 产物有限 + vs 官方容差（unit 探针
//     32/32 钉死）。trmm 无除法 → 零对角 NON_UNIT 无奇异语义（正常计算 —— 报告注记）。
//   → binding：12 符号在产物 .dynsym 全部 STB_GLOBAL + defined（W→T 证明）+ 8 钩子。
//   → 计数行为：reset 全清零；13 条枚举名字 + 顺序钉死（含越界防御）。
//
// ── 排除出共享套件的路径（§9.2.1#3 + 红线 D；探针证据在 ~/sa0130/out/）────────
//   * D/Z NULL A/B：官方 rc=0 + **异步 fault(700)**（deg_D/Z_nullA/nullB sync=700）；
//     D/Z NULL alpha：官方**段错误**（deg_D/Z_nullalpha rc=139 core dump）—— 污染
//     上下文 → 后续测试假败。隔离探针覆盖 + 代码评审。
//   * alpha=±inf 的 **inf/nan 组成断言**（S/D=inf / C/Z=NaN —— 官方自然 IEEE 的
//     组成；只断言 rc 一致）。
//   * 混叠的 **值断言**（官方正确计算 —— 转发后产物 == 官方，只断言 rc + 计数 +
//     逐位一致〔都是官方算的〕）。
//
// ── 硬规矩对照（§9.2.1 + SA-0118~0129 坑）──────────────────────────────────────
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁；
//   * BLAS 向量永远设备缓冲（坑#9/SA-0117 坑#4）；alpha HOST 模式 → host 标量
//     （传值语义）；DEVICE 用例 alpha 设备缓冲（禁 host-stack 标量 —— 任务书红线）；
//   * 读回缓冲 ≤ 分配宽度（DevBuf::Get 拒绝超量 —— 坑#3）；
//   * **测试用本批符号**（坑#4：trsm/gemm 是别人家的 T）；
//   * 参照缓冲按**被索引最大维**分配（n*ldc / n*ldb —— 坑#1）；
//   * 参考拷贝在 Gen 之后（坑#8）；dlsym name = 真符号名（坑#9）；
//   * 函数指针 typedef 宏 `(*)args` 不带外层括号（SA-0119 坑#5）；
//   * **良态三角阵**（对角 ~U(0.5,1.5)）—— 固定种子；
//   * **枚举直传不钳制**（退化路由要传非法值 7/2/3…）；
//   * NaN 比较**值级**（isnan/isinf —— 禁 !=；SA-0128 坑#3）；
//   * 跨节复用缓冲**显式复位**（SA-0129 坑#1 —— Rig.Reset 系列）；
//   * 指针模式**用完即恢复** + 官方对照放恢复后（SA-0129 坑#2）。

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
#include "libcudart/cublas/cublas_trmm_stats.h"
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

constexpr int kTrmmReasonCount = opencuda::cublas::kTrmmRejectReasonCount;
using opencuda::cublas::kTrmmRejectNullHandle;
using opencuda::cublas::kTrmmRejectNullPointer;
using opencuda::cublas::kTrmmRejectSideInvalid;
using opencuda::cublas::kTrmmRejectUploInvalid;
using opencuda::cublas::kTrmmRejectTransInvalid;
using opencuda::cublas::kTrmmRejectDiagInvalid;
using opencuda::cublas::kTrmmRejectShapeNonPositive;
using opencuda::cublas::kTrmmRejectLeadingDim;
using opencuda::cublas::kTrmmRejectDimTooLarge;
using opencuda::cublas::kTrmmRejectPointerMode;
using opencuda::cublas::kTrmmRejectStream;
using opencuda::cublas::kTrmmRejectAliasing;
using opencuda::cublas::kTrmmRejectDriverLaunch;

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

struct TrmmHooks {
  CountFn reject = nullptr;
  TotalFn local = nullptr;
  TotalFn s = nullptr, d = nullptr, c = nullptr, z = nullptr;
  ResetFn reset = nullptr;
};
struct TrmmSnapshot {
  unsigned long long local = 0;
  unsigned long long s = 0, d = 0, c = 0, z = 0;
  std::vector<unsigned long long> reject;
};

bool ResolveTrmmHooks(TrmmHooks* h, std::string* err) {
  h->reject = (CountFn)ProdSym("opencuda_cublas_trmm_reject_count");
  h->local = (TotalFn)ProdSym("opencuda_cublas_trmm_local_count");
  h->s = (TotalFn)ProdSym("opencuda_cublas_trmm_s_local_count");
  h->d = (TotalFn)ProdSym("opencuda_cublas_trmm_d_local_count");
  h->c = (TotalFn)ProdSym("opencuda_cublas_trmm_c_local_count");
  h->z = (TotalFn)ProdSym("opencuda_cublas_trmm_z_local_count");
  h->reset = (ResetFn)ProdSym("opencuda_cublas_trmm_admit_reset_stats");
  if (!h->reject || !h->local || !h->s || !h->d || !h->c || !h->z || !h->reset) {
    *err = "产物里缺少 trmm 族强定义或钩子";
    return false;
  }
  return true;
}

TrmmSnapshot SnapshotHooks(const TrmmHooks& h) {
  TrmmSnapshot snap;
  snap.local = h.local();
  snap.s = h.s();
  snap.d = h.d();
  snap.c = h.c();
  snap.z = h.z();
  snap.reject.resize(static_cast<size_t>(kTrmmReasonCount), 0);
  for (int i = 0; i < kTrmmReasonCount; ++i) {
    snap.reject[static_cast<size_t>(i)] = h.reject(i);
  }
  return snap;
}

// 场景 A/B 双验的 guard：产物 / 改名副本 / 上下文 / 钩子任一缺失 → SKIP（不 FAIL）。
bool GpuPrerequisites(TrmmHooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveTrmmHooks(h, err);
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
enum TrmmTestType { kST = 0, kDT = 1, kCT = 2, kZT = 3 };
inline int TypeElemSize(TrmmTestType t) {
  return (t == kST) ? 4 : (t == kDT) ? 8 : (t == kCT) ? 8 : 16;
}
inline bool TypeIsCplx(TrmmTestType t) { return t == kCT || t == kZT; }
// 容差（探针实测裕量：tol_* S ≤6.9e-8 / C ≤1.01e-7 / D ≤8.9e-17 / Z ≤1.2e-16 →
// fp32 族 1e-5 ≥98×；fp64 族 1e-10 »1e6×）。
inline double TypeRtol(TrmmTestType t) { return (t == kDT || t == kZT) ? 1e-10 : 1e-5; }
inline const char* TypeName(TrmmTestType t) {
  return (t == kST) ? "S" : (t == kDT) ? "D" : (t == kCT) ? "C" : "Z";
}
inline int TypeFam(TrmmTestType t) {
  return t == kST ? opencuda::cublas::kTrmmTS
       : t == kDT ? opencuda::cublas::kTrmmTD
       : t == kCT ? opencuda::cublas::kTrmmTC
                  : opencuda::cublas::kTrmmTZ;
}

// ── 良态三角阵生成（对角 ~U(0.5,1.5)；非对角小值；三角外 = 0〔zero-outside ——
//    tri 哨兵探针钉死〕；固定种子）─────────────────────────────────────────────────
inline bool TrmmInTriT(int r, int c, int uplo) { return (uplo == 0) ? (r >= c) : (r <= c); }
inline void GenTriReal(int k, int lda, int uplo, uint64_t seed, std::vector<double>* A) {
  A->assign((size_t)lda * k, 0.0);
  Rng rng(seed);
  for (int j = 0; j < k; ++j)
    for (int i = 0; i < k; ++i) {
      if (!TrmmInTriT(i, j, uplo)) continue;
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
      if (!TrmmInTriT(i, j, uplo)) continue;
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
inline std::vector<char> PackReal(TrmmTestType t, const std::vector<double>& v) {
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
inline std::vector<double> DecodeReal(TrmmTestType t, const std::vector<char>& b, size_t count) {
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
inline std::vector<char> PackCplx(TrmmTestType t, const std::vector<std::complex<double>>& v) {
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
inline std::vector<std::complex<double>> DecodeCplx(TrmmTestType t, const std::vector<char>& b,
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

// ── CPU 参考（fp64 累加；trmm 全语义；与探针 sa0130_common.h 同源）────────────────
//   side=L：C = α·op(A)·B（逐列）；side=R：C = α·B·op(A)（逐行）。
//   op(A)(i,j)：存储 (r,c) = trans=N?(i,j):(j,i)；**zero-outside**（三角外 = 0，
//   不读存储 —— tri 哨兵探针钉死）；diag=UNIT → 对角 = 1（不读存储）；
//   trans=C → 取出的存储值共轭（A^H —— sem/tri 探针钉死；⚠ syrk 族无共轭，勿外推）。
//   ⚠ C 按「m×n 列主序、前导维 ldc 分配 n*ldc」（坑#1：被索引最大维）。
inline std::vector<double> TrmmRefReal(int side, int uplo, int trans, int diag, int m, int n,
                                       int lda, int ldb, int ldc, double alpha,
                                       const std::vector<double>& A, const std::vector<double>& B) {
  const int k = (side == 0) ? m : n;
  std::vector<double> C((size_t)n * ldc, 0.0);
  auto elt = [&](int i, int j) -> double {
    const int r = (trans == 0) ? i : j;
    const int c = (trans == 0) ? j : i;
    if (diag == 1 && r == c) return 1.0;
    if (!TrmmInTriT(r, c, uplo)) return 0.0;
    return A[(size_t)r + (size_t)c * lda];
  };
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      double sum = 0.0;
      if (side == 0) {
        for (int l = 0; l < k; ++l) sum += elt(i, l) * B[(size_t)l + (size_t)j * ldb];
      } else {
        for (int l = 0; l < k; ++l) sum += B[(size_t)i + (size_t)l * ldb] * elt(l, j);
      }
      C[(size_t)i + (size_t)j * ldc] = alpha * sum;
    }
  return C;
}
inline std::vector<std::complex<double>> TrmmRefCplx(
    int side, int uplo, int trans, int diag, int m, int n, int lda, int ldb, int ldc,
    const std::complex<double>& alpha, const std::vector<std::complex<double>>& A,
    const std::vector<std::complex<double>>& B) {
  const int k = (side == 0) ? m : n;
  std::vector<std::complex<double>> C((size_t)n * ldc);
  auto elt = [&](int i, int j) -> std::complex<double> {
    const int r = (trans == 0) ? i : j;
    const int c = (trans == 0) ? j : i;
    if (diag == 1 && r == c) return std::complex<double>(1.0, 0.0);
    if (!TrmmInTriT(r, c, uplo)) return std::complex<double>(0.0, 0.0);
    std::complex<double> v = A[(size_t)r + (size_t)c * lda];
    if (trans == 2) v = std::conj(v);  // A^H —— 共轭转置（探针钉死）。
    return v;
  };
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      std::complex<double> sum(0.0, 0.0);
      if (side == 0) {
        for (int l = 0; l < k; ++l) sum += elt(i, l) * B[(size_t)l + (size_t)j * ldb];
      } else {
        for (int l = 0; l < k; ++l) sum += B[(size_t)i + (size_t)l * ldb] * elt(l, j);
      }
      C[(size_t)i + (size_t)j * ldc] = alpha * sum;
    }
  return C;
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
// 有效块提取（m×n 列主序、前导维 ld → 紧凑 m*n）。
inline std::vector<double> ValidReal(const std::vector<double>& full, int m, int n, int ld) {
  std::vector<double> o;
  o.reserve((size_t)m * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) o.push_back(full[(size_t)i + (size_t)j * ld]);
  return o;
}
inline std::vector<std::complex<double>> ValidCplx(
    const std::vector<std::complex<double>>& full, int m, int n, int ld) {
  std::vector<std::complex<double>> o;
  o.reserve((size_t)m * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) o.push_back(full[(size_t)i + (size_t)j * ld]);
  return o;
}

// ── 被测符号函数指针 typedef（⚠ `(*)args` 不带外层括号 —— SA-0119 坑#5）──────────
#define TRMM_V2(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const T*, const T*, int, const T*, int, T*, int);
TRMM_V2(StrmmV2, float)
TRMM_V2(DtrmmV2, double)
TRMM_V2(CtrmmV2, cuComplex)
TRMM_V2(ZtrmmV2, cuDoubleComplex)
#undef TRMM_V2
#define TRMM_64(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const T*, const T*, int64_t, const T*, int64_t, T*, int64_t);
TRMM_64(Strmm64, float)
TRMM_64(Dtrmm64, double)
TRMM_64(Ctrmm64, cuComplex)
TRMM_64(Ztrmm64, cuDoubleComplex)
#undef TRMM_64
// v1（cublas.h：char 参数、无 handle、alpha 传值、**B in/out 无 C**、void 返回）。
using StrmmV1Fn = void (*)(char, char, char, char, int, int, float, const float*, int, float*, int);
using DtrmmV1Fn = void (*)(char, char, char, char, int, int, double, const double*, int, double*, int);
using CtrmmV1Fn = void (*)(char, char, char, char, int, int, cuComplex, const cuComplex*, int, cuComplex*, int);
using ZtrmmV1Fn = void (*)(char, char, char, char, int, int, cuDoubleComplex, const cuDoubleComplex*, int, cuDoubleComplex*, int);

// ⚠ 枚举直传（不钳制）—— 退化路由用例要传非法值（7/2/3…）探官方/准入行为。
inline cublasSideMode_t SideOf(int s) { return static_cast<cublasSideMode_t>(s); }
inline cublasFillMode_t UploOf(int u) { return static_cast<cublasFillMode_t>(u); }
inline cublasOperation_t TransOf(int t) { return static_cast<cublasOperation_t>(t); }
inline cublasDiagType_t DiagOf(int d) { return static_cast<cublasDiagType_t>(d); }

// ── 调用分派（fn = ProdSym/OffSym 的 void*；按类型 cast）─────────────────────────
inline cublasStatus_t CallV2(TrmmTestType t, void* fn, cublasHandle_t h, int side, int uplo,
                             int trans, int diag, int m, int n, const void* alpha, const void* A,
                             int lda, const void* B, int ldb, void* C, int ldc) {
  switch (t) {
    case kST: return ((StrmmV2Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const float*)alpha, (const float*)A, lda, (const float*)B, ldb, (float*)C, ldc);
    case kDT: return ((DtrmmV2Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const double*)alpha, (const double*)A, lda, (const double*)B, ldb, (double*)C, ldc);
    case kCT: return ((CtrmmV2Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const cuComplex*)alpha, (const cuComplex*)A, lda, (const cuComplex*)B, ldb, (cuComplex*)C, ldc);
    default:  return ((ZtrmmV2Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const cuDoubleComplex*)alpha, (const cuDoubleComplex*)A, lda, (const cuDoubleComplex*)B, ldb, (cuDoubleComplex*)C, ldc);
  }
}
inline cublasStatus_t CallV64(TrmmTestType t, void* fn, cublasHandle_t h, int side, int uplo,
                              int trans, int diag, int64_t m, int64_t n, const void* alpha,
                              const void* A, int64_t lda, const void* B, int64_t ldb, void* C,
                              int64_t ldc) {
  switch (t) {
    case kST: return ((Strmm64Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const float*)alpha, (const float*)A, lda, (const float*)B, ldb, (float*)C, ldc);
    case kDT: return ((Dtrmm64Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const double*)alpha, (const double*)A, lda, (const double*)B, ldb, (double*)C, ldc);
    case kCT: return ((Ctrmm64Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const cuComplex*)alpha, (const cuComplex*)A, lda, (const cuComplex*)B, ldb, (cuComplex*)C, ldc);
    default:  return ((Ztrmm64Fn)fn)(h, SideOf(side), UploOf(uplo), TransOf(trans), DiagOf(diag), m, n, (const cuDoubleComplex*)alpha, (const cuDoubleComplex*)A, lda, (const cuDoubleComplex*)B, ldb, (cuDoubleComplex*)C, ldc);
  }
}
inline void CallV1(TrmmTestType t, void* fn, char side, char uplo, char trans, char diag, int m,
                   int n, const void* alpha, const void* A, int lda, void* B, int ldb) {
  switch (t) {
    case kST: ((StrmmV1Fn)fn)(side, uplo, trans, diag, m, n, *(const float*)alpha, (const float*)A, lda, (float*)B, ldb); break;
    case kDT: ((DtrmmV1Fn)fn)(side, uplo, trans, diag, m, n, *(const double*)alpha, (const double*)A, lda, (double*)B, ldb); break;
    case kCT: ((CtrmmV1Fn)fn)(side, uplo, trans, diag, m, n, *(const cuComplex*)alpha, (const cuComplex*)A, lda, (cuComplex*)B, ldb); break;
    default:  ((ZtrmmV1Fn)fn)(side, uplo, trans, diag, m, n, *(const cuDoubleComplex*)alpha, (const cuDoubleComplex*)A, lda, (cuDoubleComplex*)B, ldb); break;
  }
}

std::string SymName(TrmmTestType t, const char* suffix) {
  return std::string("cublas") + TypeName(t) + suffix;
}

// ── 装置：A/B/C 打包上传 + 读回（分配宽度 = 读回宽度，坑#3）─────────────────────────
struct TrmmRig {
  int m = 0, n = 0, k = 0, lda = 0, ldb = 0, ldc = 0;
  int a_elems = 0, b_elems = 0, c_elems = 0;
  DevBuf aBuf, bBuf, cBuf;
  std::vector<char> aSrc, bSrc, cSrc;

  bool Setup(TrmmTestType t, int side, int uplo, int m_, int n_, int lda_, int ldb_, int ldc_,
             uint64_t seedA, uint64_t seedB) {
    m = m_; n = n_; k = (side == 0) ? m_ : n_; lda = lda_; ldb = ldb_; ldc = ldc_;
    a_elems = k * lda;
    b_elems = n * ldb;
    c_elems = n * ldc;
    if (TypeIsCplx(t)) {
      std::vector<std::complex<double>> Ac, Bc, Cc;
      GenTriCplx(k, lda, uplo, seedA, &Ac);
      GenMatCplx(m, n, ldb, seedB, &Bc);
      Cc.assign((size_t)c_elems, std::complex<double>(0.0, 0.0));
      aSrc = PackCplx(t, Ac);
      bSrc = PackCplx(t, Bc);
      cSrc = PackCplx(t, Cc);
    } else {
      std::vector<double> Ad, Bd, Cd;
      GenTriReal(k, lda, uplo, seedA, &Ad);
      GenMatReal(m, n, ldb, seedB, &Bd);
      Cd.assign((size_t)c_elems, 0.0);
      aSrc = PackReal(t, Ad);
      bSrc = PackReal(t, Bd);
      cSrc = PackReal(t, Cd);
    }
    return aBuf.Put(aSrc.data(), aSrc.size()) && bBuf.Put(bSrc.data(), bSrc.size()) &&
           cBuf.Put(cSrc.data(), cSrc.size());
  }
  void ResetB() { bBuf.Put(bSrc.data(), bSrc.size()); }
  void ResetC() { cBuf.Put(cSrc.data(), cSrc.size()); }
  std::vector<double> ReadCReal(TrmmTestType t) const {
    std::vector<char> raw((size_t)c_elems * TypeElemSize(t), 0);
    cBuf.Get(raw.data(), raw.size());
    return DecodeReal(t, raw, c_elems);
  }
  std::vector<std::complex<double>> ReadCCplx(TrmmTestType t) const {
    std::vector<char> raw((size_t)c_elems * TypeElemSize(t), 0);
    cBuf.Get(raw.data(), raw.size());
    return DecodeCplx(t, raw, c_elems);
  }
  std::vector<double> ReadBReal(TrmmTestType t) const {
    std::vector<char> raw((size_t)b_elems * TypeElemSize(t), 0);
    bBuf.Get(raw.data(), raw.size());
    return DecodeReal(t, raw, b_elems);
  }
  std::vector<std::complex<double>> ReadBCplx(TrmmTestType t) const {
    std::vector<char> raw((size_t)b_elems * TypeElemSize(t), 0);
    bBuf.Get(raw.data(), raw.size());
    return DecodeCplx(t, raw, b_elems);
  }
};

// ── 退化路由小工具：产物/官方同输入 → rc 一致 + 指定原因计数 +1 + local 不动 ────
void RunRoute(const TrmmHooks& hooks, const char* name, int reason,
              const std::function<cublasStatus_t()>& prod_call,
              const std::function<cublasStatus_t()>& off_call, int* failures) {
  const TrmmSnapshot before = SnapshotHooks(hooks);
  const cublasStatus_t rc_p = prod_call();
  const cublasStatus_t rc_o = off_call();
  const TrmmSnapshot after = SnapshotHooks(hooks);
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
// 用例 1：trmm v2/_v2_64 容差（4 类型 × 8 代表组合〔全 8 个扫描方向类 + diag +
//         trans=C 共轭〕；产物 vs CPU 参照 + vs 官方 + 跨运行逐位自洽 + 钩子 Δ）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrmmFamily, V2Tolerance) {
  TrmmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  // 8 组合 = 全部 8 个 (side,uplo,trans) 扫描方向类（内核 in-place 安全的方向逻辑
  // 是 v1 的根基 —— v2 也全类覆盖）+ diag 两态 + trans=C 共轭（复数）。
  const int combos[8][4] = {
      {0, 0, 0, 0},  // L L N NON_UNIT（side=L 降序类）
      {0, 1, 0, 1},  // L U N UNIT（side=L 升序类 · UNIT）
      {0, 0, 1, 0},  // L L T NON_UNIT（side=L 升序类）
      {0, 1, 2, 1},  // L U C UNIT（side=L 降序类 · 共轭 · UNIT）
      {1, 1, 0, 0},  // R U N NON_UNIT（side=R 降序类）
      {1, 0, 0, 1},  // R L N UNIT（side=R 升序类 · UNIT）
      {1, 1, 1, 0},  // R U T NON_UNIT（side=R 升序类）
      {1, 0, 2, 1},  // R L C UNIT（side=R 降序类 · 共轭 · UNIT）
  };
  const int m = 4, n = 3;
  for (int t = 0; t < 4; ++t) {
    const TrmmTestType tt = static_cast<TrmmTestType>(t);
    for (int ci = 0; ci < 8; ++ci) {
      const int side = combos[ci][0], uplo = combos[ci][1], trans = combos[ci][2],
                diag = combos[ci][3];
      const int k = (side == 0) ? m : n;
      const int lda = k + 1, ldb = m + 1, ldc = m + 1;
      TrmmRig rig;
      if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, ldc, 100u + (uint64_t)t * 10u + (uint64_t)ci,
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
      const std::string sname = SymName(tt, "trmm_v2");
      void* prod = ProdSym(sname.c_str());
      void* off = OffSym(sname.c_str());
      if (!prod || !off) { ++failures; continue; }

      // 产物 v2。
      const cublasStatus_t rc_p =
          CallV2(tt, prod, h, side, uplo, trans, diag, m, n, alpha, DPc(rig.aBuf.ptr), lda,
                 DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
      SyncDefault();  // launch → sync → 读回（LU/QR 坑#5 模板）
      std::vector<char> rawP((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(rawP.data(), rawP.size());
      ++prod_calls;
      // 官方 v2（独立缓冲：重传 C 源 —— B/A 只读不需重传）。
      rig.ResetC();
      const cublasStatus_t rc_o =
          CallV2(tt, off, h, side, uplo, trans, diag, m, n, alpha, DPc(rig.aBuf.ptr), lda,
                 DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> rawO((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(rawO.data(), rawO.size());

      if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
        ++failures;
        std::fprintf(stderr, "    [v2 %s side%d uplo%d trans%d diag%d] rc 产物=%d 官方=%d\n",
                     TypeName(tt), side, uplo, trans, diag, (int)rc_p, (int)rc_o);
        continue;
      }
      // A/B 只读（产物调用后 A/B 不变 —— v2 B const / A 只读）。
      std::vector<char> aAfter((size_t)rig.a_elems * TypeElemSize(tt), 0);
      rig.aBuf.Get(aAfter.data(), aAfter.size());
      if (aAfter != rig.aSrc) {
        ++failures;
        std::fprintf(stderr, "    [v2 %s] A 被写（应只读）\n", TypeName(tt));
      }
      std::vector<char> bAfter((size_t)rig.b_elems * TypeElemSize(tt), 0);
      rig.bBuf.Get(bAfter.data(), bAfter.size());
      if (bAfter != rig.bSrc) {
        ++failures;
        std::fprintf(stderr, "    [v2 %s] B 被写（v2 应只读）\n", TypeName(tt));
      }

      const double rtol = TypeRtol(tt);
      // vs CPU 参照 + vs 官方（有效块）。
      if (TypeIsCplx(tt)) {
        const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
        const std::vector<std::complex<double>> srcB = DecodeCplx(tt, rig.bSrc, rig.b_elems);
        const std::complex<double> alphaC(1.5, -0.5);
        const std::vector<std::complex<double>> ref = TrmmRefCplx(
            side, uplo, trans, diag, m, n, lda, ldb, ldc, alphaC, srcA, srcB);
        const std::vector<std::complex<double>> gotP =
            ValidCplx(DecodeCplx(tt, rawP, rig.c_elems), m, n, ldc);
        const std::vector<std::complex<double>> gotO =
            ValidCplx(DecodeCplx(tt, rawO, rig.c_elems), m, n, ldc);
        const std::vector<std::complex<double>> refV = ValidCplx(ref, m, n, ldc);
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
            TrmmRefReal(side, uplo, trans, diag, m, n, lda, ldb, ldc, 2.0, srcA, srcB);
        const std::vector<double> gotP = ValidReal(DecodeReal(tt, rawP, rig.c_elems), m, n, ldc);
        const std::vector<double> gotO = ValidReal(DecodeReal(tt, rawO, rig.c_elems), m, n, ldc);
        const std::vector<double> refV = ValidReal(ref, m, n, ldc);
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

      // _v2_64 与 v2 逐位一致（同输入 → 同输出）。⚠ 符号缺失 guard（防 null 调用
      // 段错误杀全套件 —— 干净失败优于崩溃）。
      void* prod64 = ProdSym(SymName(tt, "trmm_v2_64").c_str());
      if (prod64 == nullptr) {
        ++failures;
        std::fprintf(stderr, "    [v2_64 %s] 符号缺失\n", TypeName(tt));
      } else {
        rig.ResetC();
        const cublasStatus_t rc_64 =
            CallV64(tt, prod64, h, side, uplo, trans, diag, m, n,
                    alpha, DPc(rig.aBuf.ptr), lda, DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
        SyncDefault();
        std::vector<char> raw64((size_t)rig.c_elems * TypeElemSize(tt), 0);
        rig.cBuf.Get(raw64.data(), raw64.size());
        ++prod_calls;
        if (rc_64 != CUBLAS_STATUS_SUCCESS || raw64 != rawP) {
          ++failures;
          std::fprintf(stderr, "    [v2_64 %s side%d uplo%d trans%d diag%d] 与 v2 不逐位一致\n",
                       TypeName(tt), side, uplo, trans, diag);
        }

        // 跨运行逐位自洽（重传 C 源 → 再调产物 → 逐位一致）。
        rig.ResetC();
        CallV2(tt, prod, h, side, uplo, trans, diag, m, n, alpha, DPc(rig.aBuf.ptr), lda,
               DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
        SyncDefault();
        std::vector<char> rawP2((size_t)rig.c_elems * TypeElemSize(tt), 0);
        rig.cBuf.Get(rawP2.data(), rawP2.size());
        ++prod_calls;
        if (rawP != rawP2) {
          ++failures;
          std::fprintf(stderr, "    [v2 %s side%d uplo%d trans%d diag%d] 跨运行自洽失败\n",
                       TypeName(tt), side, uplo, trans, diag);
        }
      }
    }
  }
  // 钩子 Δ：4 类型 × 8 组合 × 3 产物调用（v2 + _64 + 自洽）= 96 local；分类型各 24。
  (void)prod_calls;
  const TrmmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 96 || snap.s != 24 || snap.d != 24 || snap.c != 24 || snap.z != 24) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 96/24/24/24/24）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 2：v1 legacy（char 语义 vs CPU 参考 —— **值不调官方 v1**〔SA-0120 纪律〕；
//         5 组合覆盖双 side 扫描方向 + trans=C；B **in/out 原地**是扫描方向的最大
//         考验；非法 char → 转发官方 XERBLA no-op〔探针实证健康〕→ B 不变 + 计数）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrmmFamily, V1LegacySemantics) {
  TrmmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  const int m = 4, n = 3;
  // 5 组合：side=L 降序/升序 + side=R 降序/升序 + 共轭（复数判别）。
  const int combos[5][4] = {
      {0, 0, 0, 0},  // L L N NON_UNIT（降序）
      {0, 1, 0, 1},  // L U N UNIT（升序 · UNIT）
      {0, 0, 2, 0},  // L L C NON_UNIT（升序 · 共轭 —— 复数 A^H）
      {1, 1, 0, 0},  // R U N NON_UNIT（降序）
      {1, 0, 2, 1},  // R L C UNIT（降序 · 共轭 · UNIT）
  };
  // v1 char 映射（side l/r；uplo l/u；trans n/t/c；diag n/u）。
  static const char kSideCh[2] = {'l', 'r'};
  static const char kUploCh[2] = {'l', 'u'};
  static const char kTransCh[3] = {'n', 't', 'c'};
  static const char kDiagCh[2] = {'n', 'u'};

  for (int t = 0; t < 4; ++t) {
    const TrmmTestType tt = static_cast<TrmmTestType>(t);
    for (int ci = 0; ci < 5; ++ci) {
      const int side = combos[ci][0], uplo = combos[ci][1], trans = combos[ci][2],
                diag = combos[ci][3];
      const int k = (side == 0) ? m : n;
      const int lda = k + 1, ldb = m + 1;
      TrmmRig rig;
      if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, ldb, 850u + (uint64_t)t * 10u + (uint64_t)ci,
                     851u + (uint64_t)t * 10u + (uint64_t)ci)) {
        ++failures;
        continue;
      }
      float af = 2.0f; double ad = 2.0; cuComplex ac = CF(1.5f, -0.5f); cuDoubleComplex az = CZ(1.5, -0.5);
      const void* alpha = (tt == kST) ? (const void*)&af : (tt == kDT) ? (const void*)&ad
                        : (tt == kCT) ? (const void*)&ac : (const void*)&az;
      const std::string sname = SymName(tt, "trmm");  // v1 base 名（cublas<t>trmm）
      void* prod = ProdSym(sname.c_str());
      if (!prod) { ++failures; continue; }
      // v1 调用（B in/out 原地 —— B 缓冲同时作 B 与 C）。
      CallV1(tt, prod, kSideCh[side], kUploCh[uplo], kTransCh[trans], kDiagCh[diag], m, n, alpha,
             DPc(rig.aBuf.ptr), lda, DPw(rig.bBuf.ptr), ldb);
      SyncDefault();
      ++prod_calls;
      // A 只读。
      std::vector<char> aAfter((size_t)rig.a_elems * TypeElemSize(tt), 0);
      rig.aBuf.Get(aAfter.data(), aAfter.size());
      if (aAfter != rig.aSrc) {
        ++failures;
        std::fprintf(stderr, "    [v1 %s side%d] A 被写（应只读）\n", TypeName(tt), side);
      }
      // vs CPU 参考（B 原地 = 输出；有效块前导维 ldb）。
      const double rtol = TypeRtol(tt);
      if (TypeIsCplx(tt)) {
        const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
        const std::vector<std::complex<double>> srcB = DecodeCplx(tt, rig.bSrc, rig.b_elems);
        const std::complex<double> alphaC(1.5, -0.5);
        const std::vector<std::complex<double>> ref =
            TrmmRefCplx(side, uplo, trans, diag, m, n, lda, ldb, ldb, alphaC, srcA, srcB);
        const std::vector<std::complex<double>> got =
            ValidCplx(rig.ReadBCplx(tt), m, n, ldb);
        const double e = RelErrCplx(got, ValidCplx(ref, m, n, ldb));
        if (!(e <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [v1 %s side%d uplo%d trans%d diag%d vs ref] e=%.3e\n",
                       TypeName(tt), side, uplo, trans, diag, e);
        }
      } else {
        const std::vector<double> srcA = DecodeReal(tt, rig.aSrc, rig.a_elems);
        const std::vector<double> srcB = DecodeReal(tt, rig.bSrc, rig.b_elems);
        const std::vector<double> ref =
            TrmmRefReal(side, uplo, trans, diag, m, n, lda, ldb, ldb, 2.0, srcA, srcB);
        const std::vector<double> got = ValidReal(rig.ReadBReal(tt), m, n, ldb);
        const double e = RelErrReal(got, ValidReal(ref, m, n, ldb));
        if (!(e <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [v1 %s side%d uplo%d trans%d diag%d vs ref] e=%.3e\n",
                       TypeName(tt), side, uplo, trans, diag, e);
        }
      }
    }
    // 非法 char（diag 'd'）→ 转发官方 XERBLA no-op → B 不变 + diag_invalid 计数 +1。
    {
      const int side = 0, uplo = 0;
      const int k = m;
      const int lda = k + 1, ldb = m + 1;
      TrmmRig rig;
      if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, ldb, 855u + (uint64_t)t, 856u + (uint64_t)t)) {
        ++failures;
        continue;
      }
      float af = 1.0f; double ad = 1.0; cuComplex ac = CF(1.0f, 0.0f); cuDoubleComplex az = CZ(1.0, 0.0);
      const void* alpha = (tt == kST) ? (const void*)&af : (tt == kDT) ? (const void*)&ad
                        : (tt == kCT) ? (const void*)&ac : (const void*)&az;
      const std::vector<char> bBefore = rig.bSrc;
      const TrmmSnapshot before = SnapshotHooks(hooks);
      CallV1(tt, ProdSym(SymName(tt, "trmm").c_str()), 'l', 'l', 'n', 'd', m, n, alpha,
             DPc(rig.aBuf.ptr), lda, DPw(rig.bBuf.ptr), ldb);
      SyncDefault();
      std::vector<char> bAfter((size_t)rig.b_elems * TypeElemSize(tt), 0);
      rig.bBuf.Get(bAfter.data(), bAfter.size());
      const TrmmSnapshot after = SnapshotHooks(hooks);
      if (bBefore != bAfter) {
        ++failures;
        std::fprintf(stderr, "    [v1deg %s] B 被写（官方 XERBLA no-op 应不变）\n", TypeName(tt));
      }
      const unsigned long long dDiag =
          after.reject[kTrmmRejectDiagInvalid] - before.reject[kTrmmRejectDiagInvalid];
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
  // 钩子 Δ：4 类型 × 5 组合 × 1 本地 v1 调用 = 20 local；分类型各 5。
  //（非法 char 走转发不计 local。）
  (void)prod_calls;
  const TrmmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 20 || snap.s != 5 || snap.d != 5 || snap.c != 5 || snap.z != 5) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu（期望 20）\n", snap.local);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 3：alpha 语义（纯自然 IEEE 无特例 —— alpha 探针钉死）：
//   =0 → C=0（C=NaN 预填 → 产物全零 = C 不读；官方同）；=NaN → 全 NaN（值级）；
//   =±inf → 只断言 rc 一致（组成 S/D=inf / C/Z=NaN —— 诚实差异）；ctrl vs 参照。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrmmFamily, AlphaSemantics) {
  TrmmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  const int m = 4, n = 3, side = 0, uplo = 0, trans = 0, diag = 0;
  const int k = m, lda = k + 1, ldb = m + 1, ldc = m + 1;
  for (int t = 0; t < 4; ++t) {
    const TrmmTestType tt = static_cast<TrmmTestType>(t);
    const std::string sname = SymName(tt, "trmm_v2");
    void* prod = ProdSym(sname.c_str());
    void* off = OffSym(sname.c_str());
    if (!prod || !off) { ++failures; continue; }

    // (1) alpha=0：C 预填 NaN → 产物应全零（C 不读 —— 写零是计算结果；官方同）。
    {
      TrmmRig rig;
      if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, ldc, 860u + (uint64_t)t, 861u + (uint64_t)t)) {
        ++failures;
        continue;
      }
      // C 预填 NaN（重打包重传）。
      if (TypeIsCplx(tt)) {
        std::vector<std::complex<double>> Cc((size_t)rig.c_elems, std::complex<double>(std::nan(""), std::nan("")));
        rig.cSrc = PackCplx(tt, Cc);
      } else {
        std::vector<double> Cd((size_t)rig.c_elems, tt == kST ? (double)NanF() : NanD());
        rig.cSrc = PackReal(tt, Cd);
      }
      rig.cBuf.Put(rig.cSrc.data(), rig.cSrc.size());
      float zf = 0.0f; double zd = 0.0; cuComplex zc = CF(0.0f, 0.0f); cuDoubleComplex zz = CZ(0.0, 0.0);
      const void* alpha = (tt == kST) ? (const void*)&zf : (tt == kDT) ? (const void*)&zd
                        : (tt == kCT) ? (const void*)&zc : (const void*)&zz;
      const cublasStatus_t rc_p = CallV2(tt, prod, h, side, uplo, trans, diag, m, n, alpha,
                                         DPc(rig.aBuf.ptr), lda, DPc(rig.bBuf.ptr), ldb,
                                         DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      ++prod_calls;
      // 产物全零（值级 —— 禁 !=；NaN 预填被 0 覆写）。⚠ 有效块提取（ValidCplx）——
      // padding 槽内核不写（pad 探针）→ 全缓冲读会把预填 NaN 算进来（初版假败）。
      bool allZero = true;
      if (TypeIsCplx(tt)) {
        const auto got = ValidCplx(rig.ReadCCplx(tt), m, n, ldc);
        for (const auto& v : got)
          if (!(v.real() == 0.0 && v.imag() == 0.0)) allZero = false;
      } else {
        const auto got = ValidReal(rig.ReadCReal(tt), m, n, ldc);
        for (double v : got)
          if (!(v == 0.0)) allZero = false;
      }
      if (rc_p != CUBLAS_STATUS_SUCCESS || !allZero) {
        ++failures;
        std::fprintf(stderr, "    [alpha0 %s] rc=%d 产物非全零（C 不读 + 0·sum=0 应全零）\n",
                     TypeName(tt), (int)rc_p);
      }
      // 官方同输入 → 逐位一致（都写零）。
      rig.cBuf.Put(rig.cSrc.data(), rig.cSrc.size());
      const cublasStatus_t rc_o = CallV2(tt, off, h, side, uplo, trans, diag, m, n, alpha,
                                         DPc(rig.aBuf.ptr), lda, DPc(rig.bBuf.ptr), ldb,
                                         DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> rawP((size_t)rig.c_elems * TypeElemSize(tt), 0);
      std::vector<char> rawO((size_t)rig.c_elems * TypeElemSize(tt), 0);
      // 重跑产物拿逐位基准（上面已读回 —— 用读回字节比）。
      rig.ResetC();
      CallV2(tt, prod, h, side, uplo, trans, diag, m, n, alpha, DPc(rig.aBuf.ptr), lda,
             DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      rig.cBuf.Get(rawP.data(), rawP.size());
      ++prod_calls;
      CallV2(tt, off, h, side, uplo, trans, diag, m, n, alpha, DPc(rig.aBuf.ptr), lda,
             DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      rig.cBuf.Get(rawO.data(), rawO.size());
      if (rc_o != CUBLAS_STATUS_SUCCESS || rawP != rawO) {
        ++failures;
        std::fprintf(stderr, "    [alpha0 %s] 产物与官方不逐位一致（都写零）\n", TypeName(tt));
      }
    }
    // (2) alpha=NaN → 全 NaN（产物 + 官方；值级 isnan）。
    {
      TrmmRig rig;
      if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, ldc, 862u + (uint64_t)t, 863u + (uint64_t)t)) {
        ++failures;
        continue;
      }
      float nf = NanF(); double nd = NanD(); cuComplex nc = CF(NanF(), NanF()); cuDoubleComplex nz = CZ(NanD(), NanD());
      const void* alpha = (tt == kST) ? (const void*)&nf : (tt == kDT) ? (const void*)&nd
                        : (tt == kCT) ? (const void*)&nc : (const void*)&nz;
      const cublasStatus_t rc_p = CallV2(tt, prod, h, side, uplo, trans, diag, m, n, alpha,
                                         DPc(rig.aBuf.ptr), lda, DPc(rig.bBuf.ptr), ldb,
                                         DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      ++prod_calls;
      bool allNan = true;
      if (TypeIsCplx(tt)) {
        const auto got = ValidCplx(rig.ReadCCplx(tt), m, n, ldc);  // ⚠ 有效块（同上）
        for (const auto& v : got)
          if (!(std::isnan(v.real()) || std::isnan(v.imag()))) allNan = false;
      } else {
        const auto got = ValidReal(rig.ReadCReal(tt), m, n, ldc);
        for (double v : got)
          if (!std::isnan(v)) allNan = false;
      }
      if (rc_p != CUBLAS_STATUS_SUCCESS || !allNan) {
        ++failures;
        std::fprintf(stderr, "    [alphaNaN %s] rc=%d 产物非全 NaN\n", TypeName(tt), (int)rc_p);
      }
    }
    // (3) alpha=±inf → 只断言 rc 一致（组成 S/D=inf / C/Z=NaN —— 探针钉死的诚实差异）。
    {
      TrmmRig rig;
      if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, ldc, 864u + (uint64_t)t, 865u + (uint64_t)t)) {
        ++failures;
        continue;
      }
      float if_ = InfF(); double id = InfD(); cuComplex ic = CF(InfF(), -InfF()); cuDoubleComplex iz = CZ(InfD(), -InfD());
      const void* alpha = (tt == kST) ? (const void*)&if_ : (tt == kDT) ? (const void*)&id
                        : (tt == kCT) ? (const void*)&ic : (const void*)&iz;
      const cublasStatus_t rc_p = CallV2(tt, prod, h, side, uplo, trans, diag, m, n, alpha,
                                         DPc(rig.aBuf.ptr), lda, DPc(rig.bBuf.ptr), ldb,
                                         DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      ++prod_calls;
      rig.ResetC();
      const cublasStatus_t rc_o = CallV2(tt, off, h, side, uplo, trans, diag, m, n, alpha,
                                         DPc(rig.aBuf.ptr), lda, DPc(rig.bBuf.ptr), ldb,
                                         DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      if (rc_p != rc_o) {
        ++failures;
        std::fprintf(stderr, "    [alphaInf %s] rc 不一致：产物=%d 官方=%d\n", TypeName(tt),
                     (int)rc_p, (int)rc_o);
      }
    }
    // (4) ctrl：alpha=2（实）/ 1.5-0.5i（复）→ vs CPU 参照。
    {
      TrmmRig rig;
      if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, ldc, 866u + (uint64_t)t, 867u + (uint64_t)t)) {
        ++failures;
        continue;
      }
      float af = 2.0f; double ad = 2.0; cuComplex ac = CF(1.5f, -0.5f); cuDoubleComplex az = CZ(1.5, -0.5);
      const void* alpha = (tt == kST) ? (const void*)&af : (tt == kDT) ? (const void*)&ad
                        : (tt == kCT) ? (const void*)&ac : (const void*)&az;
      const cublasStatus_t rc_p = CallV2(tt, prod, h, side, uplo, trans, diag, m, n, alpha,
                                         DPc(rig.aBuf.ptr), lda, DPc(rig.bBuf.ptr), ldb,
                                         DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      ++prod_calls;
      if (rc_p != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
      const double rtol = TypeRtol(tt);
      if (TypeIsCplx(tt)) {
        const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
        const std::vector<std::complex<double>> srcB = DecodeCplx(tt, rig.bSrc, rig.b_elems);
        const std::complex<double> alphaC(1.5, -0.5);
        const auto ref = TrmmRefCplx(side, uplo, trans, diag, m, n, lda, ldb, ldc, alphaC, srcA, srcB);
        const double e = RelErrCplx(ValidCplx(rig.ReadCCplx(tt), m, n, ldc), ValidCplx(ref, m, n, ldc));
        if (!(e <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [ctrl %s vs ref] e=%.3e\n", TypeName(tt), e);
        }
      } else {
        const std::vector<double> srcA = DecodeReal(tt, rig.aSrc, rig.a_elems);
        const std::vector<double> srcB = DecodeReal(tt, rig.bSrc, rig.b_elems);
        const auto ref = TrmmRefReal(side, uplo, trans, diag, m, n, lda, ldb, ldc, 2.0, srcA, srcB);
        const double e = RelErrReal(ValidReal(rig.ReadCReal(tt), m, n, ldc), ValidReal(ref, m, n, ldc));
        if (!(e <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [ctrl %s vs ref] e=%.3e\n", TypeName(tt), e);
        }
      }
    }
  }
  // 钩子 Δ：4 类型 × 5 产物调用（alpha0 ×2〔NaN 预填 + 逐位基准〕+ NaN + inf + ctrl）。
  (void)prod_calls;
  const TrmmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 20 || snap.s != 5 || snap.d != 5 || snap.c != 5 || snap.z != 5) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu（期望 20）\n", snap.local);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 4：DEVICE 指针模式 → 转发（hybrid 正常面，非 EP）：pointer_mode 计数 +1 +
//         local 不动 + rc 一致；恢复 HOST 后本地上。⚠ alpha 设备缓冲（禁 host-stack）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrmmFamily, PointerModeDeviceForward) {
  TrmmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int m = 4, n = 3, side = 0, uplo = 0, trans = 0, diag = 0;
  const int k = m, lda = k + 1, ldb = m + 1, ldc = m + 1;
  SetPointerModeFn setMode = OffSetPointerMode();
  GetPointerModeFn getMode = OffGetPointerMode();
  if (!setMode || !getMode) {
    OffDestroy()(h);
    SKIP_TEST("SetPointerMode/GetPointerMode 不可用");
    return;
  }
  for (int t = 0; t < 4; ++t) {
    const TrmmTestType tt = static_cast<TrmmTestType>(t);
    TrmmRig rig;
    if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, ldc, 700u + (uint64_t)t, 701u + (uint64_t)t)) {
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

    const std::string sname = SymName(tt, "trmm_v2");
    void* prod = ProdSym(sname.c_str());
    void* off = OffSym(sname.c_str());
    if (!prod || !off) { ++failures; continue; }
    const TrmmSnapshot before = SnapshotHooks(hooks);
    const cublasStatus_t rc_p =
        CallV2(tt, prod, h, side, uplo, trans, diag, m, n, DPc(aDev.ptr), DPc(rig.aBuf.ptr),
               lda, DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
    SyncDefault();
    const cublasStatus_t rc_o =
        CallV2(tt, off, h, side, uplo, trans, diag, m, n, DPc(aDev.ptr), DPc(rig.aBuf.ptr),
               lda, DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
    SyncDefault();
    const TrmmSnapshot after = SnapshotHooks(hooks);
    if (rc_p != rc_o) {
      ++failures;
      std::fprintf(stderr, "    [ptrmode %s] rc 不一致：产物=%d 官方=%d\n", TypeName(tt),
                   (int)rc_p, (int)rc_o);
    }
    const unsigned long long dMode =
        after.reject[kTrmmRejectPointerMode] - before.reject[kTrmmRejectPointerMode];
    if (dMode != 1) {
      ++failures;
      std::fprintf(stderr, "    [ptrmode %s] pointer_mode 计数 Δ=%llu（期望 1）\n", TypeName(tt),
                   dMode);
    }
    if (after.local != before.local) {
      ++failures;
      std::fprintf(stderr, "    [ptrmode %s] local 动了（应转发不本地）\n", TypeName(tt));
    }
    // 恢复 HOST → 产物本地上（local +1）。⚠ 恢复后官方对照（SA-0129 坑#2）。
    setMode(h, CUBLAS_POINTER_MODE_HOST);
    rig.ResetC();
    const TrmmSnapshot before2 = SnapshotHooks(hooks);
    const cublasStatus_t rc_h =
        CallV2(tt, prod, h, side, uplo, trans, diag, m, n, aHost, DPc(rig.aBuf.ptr), lda,
               DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
    SyncDefault();
    const TrmmSnapshot after2 = SnapshotHooks(hooks);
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
// 用例 5：退化路由（官方健康路径 → 转发 + 计数 + rc 一致 + local 不动）
//   ⚠ 排除 D/Z nullA/nullB（异步 fault 700）/ D/Z nullalpha（**段错误** rc=139 ——
//     deg 探针钉死；污染上下文）—— 隔离探针 deg_* 覆盖。S 代表全 null 矩阵（rc 同步
//     干净：nullA/B/C/alpha=7、nullhandle=1）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrmmFamily, ForwardDegenerateRouting) {
  TrmmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const TrmmTestType tt = kST;  // 代表类型（S；deg 探针 S 全 null 矩阵 rc 同步干净）
  const int m = 4, n = 3;
  const int k = m, lda0 = k + 1, ldb0 = m + 1, ldc0 = m + 1;
  const std::string sname = SymName(tt, "trmm_v2");
  void* prod = ProdSym(sname.c_str());
  void* off = OffSym(sname.c_str());
  if (!prod || !off) { EXPECT_EQ(1, 0); OffDestroy()(h); return; }

  TrmmRig rig;
  if (!rig.Setup(tt, 0, 0, m, n, lda0, ldb0, ldc0, 800u, 801u)) { EXPECT_EQ(1, 0); OffDestroy()(h); return; }
  float af = 1.0f;
  const void* alpha = (const void*)&af;
  const void* A = DPc(rig.aBuf.ptr);
  const void* B = DPc(rig.bBuf.ptr);
  void* C = DPw(rig.cBuf.ptr);

  // 通用路由 case lambda。
  auto route = [&](const char* name, int reason, int side, int uplo, int trans, int diag, int mm,
                   int nn, int lda, int ldb, int ldc, const void* a, const void* b, void* c,
                   const void* al, cublasHandle_t hh) {
    RunRoute(hooks, name, reason,
             [&]() { return CallV2(tt, prod, hh, side, uplo, trans, diag, mm, nn, al, a, lda, b, ldb, c, ldc); },
             [&]() { return CallV2(tt, off, hh, side, uplo, trans, diag, mm, nn, al, a, lda, b, ldb, c, ldc); },
             &failures);
    SyncDefault();  // 每 case 后 sync（官方健康路径 sync=0；防异步残留 —— 坑#4 纪律）
  };

  route("side7", kTrmmRejectSideInvalid, 7, 0, 0, 0, m, n, lda0, ldb0, ldc0, A, B, C, alpha, h);
  route("uplofull", kTrmmRejectUploInvalid, 0, 2, 0, 0, m, n, lda0, ldb0, ldc0, A, B, C, alpha, h);
  route("uplo7", kTrmmRejectUploInvalid, 0, 7, 0, 0, m, n, lda0, ldb0, ldc0, A, B, C, alpha, h);
  route("trans3", kTrmmRejectTransInvalid, 0, 0, 3, 0, m, n, lda0, ldb0, ldc0, A, B, C, alpha, h);
  route("trans7", kTrmmRejectTransInvalid, 0, 0, 7, 0, m, n, lda0, ldb0, ldc0, A, B, C, alpha, h);
  route("diag7", kTrmmRejectDiagInvalid, 0, 0, 0, 7, m, n, lda0, ldb0, ldc0, A, B, C, alpha, h);
  route("diag2", kTrmmRejectDiagInvalid, 0, 0, 0, 2, m, n, lda0, ldb0, ldc0, A, B, C, alpha, h);
  route("m0", kTrmmRejectShapeNonPositive, 0, 0, 0, 0, 0, n, lda0, ldb0, ldc0, A, B, C, alpha, h);
  route("n0", kTrmmRejectShapeNonPositive, 0, 0, 0, 0, m, 0, lda0, ldb0, ldc0, A, B, C, alpha, h);
  route("mneg", kTrmmRejectShapeNonPositive, 0, 0, 0, 0, -1, n, lda0, ldb0, ldc0, A, B, C, alpha, h);
  route("nneg", kTrmmRejectShapeNonPositive, 0, 0, 0, 0, m, -1, lda0, ldb0, ldc0, A, B, C, alpha, h);
  route("lda_small", kTrmmRejectLeadingDim, 0, 0, 0, 0, m, n, k - 1, ldb0, ldc0, A, B, C, alpha, h);
  route("ldb_small", kTrmmRejectLeadingDim, 0, 0, 0, 0, m, n, lda0, m - 1, ldc0, A, B, C, alpha, h);
  route("ldc_small", kTrmmRejectLeadingDim, 0, 0, 0, 0, m, n, lda0, ldb0, m - 1, A, B, C, alpha, h);
  route("nullhandle", kTrmmRejectNullHandle, 0, 0, 0, 0, m, n, lda0, ldb0, ldc0, A, B, C, alpha, nullptr);
  route("nullalpha", kTrmmRejectNullPointer, 0, 0, 0, 0, m, n, lda0, ldb0, ldc0, A, B, C, nullptr, h);
  route("nullC", kTrmmRejectNullPointer, 0, 0, 0, 0, m, n, lda0, ldb0, ldc0, A, B, nullptr, alpha, h);
  // S 代表：nullA/nullB 官方 rc=7 同步（deg_S 探针）→ 共享套件安全。
  route("nullA", kTrmmRejectNullPointer, 0, 0, 0, 0, m, n, lda0, ldb0, ldc0, nullptr, B, C, alpha, h);
  route("nullB", kTrmmRejectNullPointer, 0, 0, 0, 0, m, n, lda0, ldb0, ldc0, A, nullptr, C, alpha, h);

  // 混叠 C==A / C==B（官方正确计算 —— alias 探针；转发忠实 → rc + 计数 + local 不动 +
  // 产物输出 == 官方输出逐位〔都是官方算的〕）。⚠ 产物/官方各自独立缓冲 —— 共用缓冲
  // 会让第一次调用的输出成为第二次的输入 → 假不等。
  {
    DevBuf caP, caO;
    if (caP.Put(rig.aSrc.data(), rig.aSrc.size()) &&
        caO.Put(rig.aSrc.data(), rig.aSrc.size())) {
      const TrmmSnapshot before = SnapshotHooks(hooks);
      const cublasStatus_t rc_p =
          CallV2(tt, prod, h, 0, 0, 0, 0, m, n, alpha, DPc(caP.ptr), lda0, DPc(rig.bBuf.ptr),
                 ldb0, DPw(caP.ptr), lda0);  // C==A
      SyncDefault();
      std::vector<char> outP((size_t)rig.a_elems * TypeElemSize(tt), 0);
      caP.Get(outP.data(), outP.size());
      const cublasStatus_t rc_o =
          CallV2(tt, off, h, 0, 0, 0, 0, m, n, alpha, DPc(caO.ptr), lda0, DPc(rig.bBuf.ptr),
                 ldb0, DPw(caO.ptr), lda0);
      SyncDefault();
      std::vector<char> outO((size_t)rig.a_elems * TypeElemSize(tt), 0);
      caO.Get(outO.data(), outO.size());
      const TrmmSnapshot after = SnapshotHooks(hooks);
      if (rc_p != rc_o) {
        ++failures;
        std::fprintf(stderr, "    [alias ca] rc 不一致：产物=%d 官方=%d\n", (int)rc_p, (int)rc_o);
      }
      const unsigned long long dAlias =
          after.reject[kTrmmRejectAliasing] - before.reject[kTrmmRejectAliasing];
      if (dAlias != 1) {
        ++failures;
        std::fprintf(stderr, "    [alias ca] aliasing 计数 Δ=%llu（期望 1）\n", dAlias);
      }
      if (after.local != before.local) {
        ++failures;
        std::fprintf(stderr, "    [alias ca] local 动了（应转发）\n");
      }
      if (outP != outO) {
        ++failures;
        std::fprintf(stderr, "    [alias ca] 产物输出 != 官方输出（转发应逐位一致）\n");
      }
    }
  }
  {
    DevBuf cbP, cbO;
    if (cbP.Put(rig.bSrc.data(), rig.bSrc.size()) &&
        cbO.Put(rig.bSrc.data(), rig.bSrc.size())) {
      const TrmmSnapshot before = SnapshotHooks(hooks);
      const cublasStatus_t rc_p =
          CallV2(tt, prod, h, 0, 0, 0, 0, m, n, alpha, DPc(rig.aBuf.ptr), lda0, DPc(cbP.ptr),
                 ldb0, DPw(cbP.ptr), ldb0);  // C==B
      SyncDefault();
      std::vector<char> outP((size_t)rig.b_elems * TypeElemSize(tt), 0);
      cbP.Get(outP.data(), outP.size());
      const cublasStatus_t rc_o =
          CallV2(tt, off, h, 0, 0, 0, 0, m, n, alpha, DPc(rig.aBuf.ptr), lda0, DPc(cbO.ptr),
                 ldb0, DPw(cbO.ptr), ldb0);
      SyncDefault();
      std::vector<char> outO((size_t)rig.b_elems * TypeElemSize(tt), 0);
      cbO.Get(outO.data(), outO.size());
      const TrmmSnapshot after = SnapshotHooks(hooks);
      if (rc_p != rc_o) {
        ++failures;
        std::fprintf(stderr, "    [alias cb] rc 不一致：产物=%d 官方=%d\n", (int)rc_p, (int)rc_o);
      }
      const unsigned long long dAlias =
          after.reject[kTrmmRejectAliasing] - before.reject[kTrmmRejectAliasing];
      if (dAlias != 1) {
        ++failures;
        std::fprintf(stderr, "    [alias cb] aliasing 计数 Δ=%llu（期望 1）\n", dAlias);
      }
      if (after.local != before.local) {
        ++failures;
        std::fprintf(stderr, "    [alias cb] local 动了（应转发）\n");
      }
      if (outP != outO) {
        ++failures;
        std::fprintf(stderr, "    [alias cb] 产物输出 != 官方输出（转发应逐位一致）\n");
      }
    }
  }

  // 计数向量精确匹配（13 维 —— 除上述 case 外全 0）。
  const TrmmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu（期望 0 —— 全转发）\n", snap.local);
  }
  const unsigned long long expectReject[13] = {
      /*null_handle*/ 1, /*null_pointer*/ 4, /*side_invalid*/ 1, /*uplo_invalid*/ 2,
      /*trans_invalid*/ 2, /*diag_invalid*/ 2, /*shape_nonpositive*/ 4, /*leading_dim*/ 3,
      /*dim_too_large*/ 0, /*pointer_mode*/ 0, /*stream*/ 0, /*aliasing*/ 2,
      /*driver_launch*/ 0};
  for (int i = 0; i < 13; ++i) {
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
// 用例 6：UNIT 对角忽略（NaN 毒化对角 + diag=UNIT → 产物有限 + vs 官方容差；
//         unit 探针 32/32 钉死）。trmm 无除法 → 零对角 NON_UNIT 无奇异语义
//         （正常计算 —— 与 trsm 不同；报告注记）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrmmFamily, UnitDiagIgnored) {
  TrmmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  const int m = 4, n = 3, side = 0, uplo = 0, trans = 0;
  const int k = m, lda = k + 1, ldb = m + 1, ldc = m + 1;
  for (int t = 0; t < 4; ++t) {
    const TrmmTestType tt = static_cast<TrmmTestType>(t);
    const std::string sname = SymName(tt, "trmm_v2");
    void* prod = ProdSym(sname.c_str());
    void* off = OffSym(sname.c_str());
    if (!prod || !off) { ++failures; continue; }
    float af = 1.0f; double ad = 1.0; cuComplex ac = CF(1.0f, 0.0f); cuDoubleComplex az = CZ(1.0, 0.0);
    const void* alpha = (tt == kST) ? (const void*)&af : (tt == kDT) ? (const void*)&ad
                      : (tt == kCT) ? (const void*)&ac : (const void*)&az;

    TrmmRig rig;
    if (!rig.Setup(tt, side, uplo, m, n, lda, ldb, ldc, 870u + (uint64_t)t, 871u + (uint64_t)t)) {
      ++failures;
      continue;
    }
    // NaN 毒化对角（存储对角 = NaN；diag=UNIT 应忽略 → 产物有限）。
    if (TypeIsCplx(tt)) {
      std::vector<std::complex<double>> Ac = DecodeCplx(tt, rig.aSrc, rig.a_elems);
      for (int i = 0; i < k; ++i)
        Ac[(size_t)i + (size_t)i * lda] = std::complex<double>(std::nan(""), 0.0);
      rig.aSrc = PackCplx(tt, Ac);
    } else {
      std::vector<double> Ad = DecodeReal(tt, rig.aSrc, rig.a_elems);
      for (int i = 0; i < k; ++i)
        Ad[(size_t)i + (size_t)i * lda] = (tt == kST) ? (double)NanF() : NanD();
      rig.aSrc = PackReal(tt, Ad);
    }
    rig.aBuf.Put(rig.aSrc.data(), rig.aSrc.size());
    const cublasStatus_t rc_p =
        CallV2(tt, prod, h, side, uplo, trans, 1, m, n, alpha, DPc(rig.aBuf.ptr), lda,
               DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
    SyncDefault();
    ++prod_calls;
    rig.ResetC();
    const cublasStatus_t rc_o =
        CallV2(tt, off, h, side, uplo, trans, 1, m, n, alpha, DPc(rig.aBuf.ptr), lda,
               DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
    SyncDefault();
    if (rc_p != rc_o || rc_p != CUBLAS_STATUS_SUCCESS) {
      ++failures;
      std::fprintf(stderr, "    [unit %s] rc 不一致：产物=%d 官方=%d\n", TypeName(tt),
                   (int)rc_p, (int)rc_o);
      continue;
    }
    // 产物有限（UNIT 忽略 NaN 对角）+ vs 官方容差。
    const double rtol = TypeRtol(tt);
    bool allFinite = true;
    if (TypeIsCplx(tt)) {
      const auto gotP = ValidCplx(rig.ReadCCplx(tt), m, n, ldc);
      std::vector<char> rawO((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(rawO.data(), rawO.size());
      const auto gotO = ValidCplx(DecodeCplx(tt, rawO, rig.c_elems), m, n, ldc);
      for (const auto& v : gotP)
        if (std::isnan(v.real()) || std::isnan(v.imag()) || std::isinf(v.real()) ||
            std::isinf(v.imag()))
          allFinite = false;
      if (!(RelErrCplx(gotP, gotO) <= rtol)) {
        ++failures;
        std::fprintf(stderr, "    [unit %s vs off] e=%.3e\n", TypeName(tt),
                     RelErrCplx(gotP, gotO));
      }
    } else {
      const auto gotP = ValidReal(rig.ReadCReal(tt), m, n, ldc);
      std::vector<char> rawO((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(rawO.data(), rawO.size());
      const auto gotO = ValidReal(DecodeReal(tt, rawO, rig.c_elems), m, n, ldc);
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
  // 钩子 Δ：4 类型 × 1 产物调用 = 4 local；分类型各 1。
  (void)prod_calls;
  const TrmmSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 4 || snap.s != 1 || snap.d != 1 || snap.c != 1 || snap.z != 1) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu（期望 4）\n", snap.local);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 7：binding 申报（12 符号 STB_GLOBAL + defined + 钩子存在）—— 仅需产物
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrmmFamily, BindingAll12AreGlobal) {
  const std::string product = ProductPath();
  if (product.empty() || !opencuda::common::FileExists(product)) SKIP_TEST("找不到产物");
  int failures = 0;
  const char* suffixes[3] = {"trmm", "trmm_v2", "trmm_v2_64"};
  for (int t = 0; t < 4; ++t) {
    const TrmmTestType tt = static_cast<TrmmTestType>(t);
    for (int s = 0; s < 3; ++s) {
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
      "opencuda_cublas_trmm_local_count",
      "opencuda_cublas_trmm_s_local_count",
      "opencuda_cublas_trmm_d_local_count",
      "opencuda_cublas_trmm_c_local_count",
      "opencuda_cublas_trmm_z_local_count",
      "opencuda_cublas_trmm_reject_count",
      "opencuda_cublas_trmm_reject_summary",
      "opencuda_cublas_trmm_admit_reset_stats",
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
// 用例 8：reset 全清零（仅需产物钩子）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrmmFamily, ResetZeroesAllCounters) {
  TrmmHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  // 制造一些计数（本地 + 拒绝各一）。
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  const int m = 4, n = 3, lda = 5, ldb = 5, ldc = 5;
  TrmmRig rig;
  if (!rig.Setup(kST, 0, 0, m, n, lda, ldb, ldc, 880u, 881u)) { OffDestroy()(h); SKIP_TEST("setup"); return; }
  float af = 1.0f;
  const void* alpha = (const void*)&af;
  void* prod = ProdSym("cublasStrmm_v2");
  CallV2(kST, prod, h, 0, 0, 0, 0, m, n, alpha, DPc(rig.aBuf.ptr), lda, DPc(rig.bBuf.ptr), ldb,
         DPw(rig.cBuf.ptr), ldc);
  SyncDefault();
  CallV2(kST, prod, h, 7, 0, 0, 0, m, n, alpha, DPc(rig.aBuf.ptr), lda, DPc(rig.bBuf.ptr), ldb,
         DPw(rig.cBuf.ptr), ldc);
  SyncDefault();
  hooks.reset();
  const TrmmSnapshot snap = SnapshotHooks(hooks);
  int failures = 0;
  if (snap.local != 0 || snap.s != 0 || snap.d != 0 || snap.c != 0 || snap.z != 0) {
    ++failures;
    std::fprintf(stderr, "    [reset] local/s/d/c/z 未清零\n");
  }
  for (int i = 0; i < kTrmmReasonCount; ++i) {
    if (snap.reject[static_cast<size_t>(i)] != 0) {
      ++failures;
      std::fprintf(stderr, "    [reset] reject[%d] 未清零\n", i);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 9：枚举契约（13 条名字 + 顺序钉死 + 越界防御）—— 仅需产物钩子
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTrmmFamily, ReasonEnumLayoutIsStable) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  CountFn reject = (CountFn)ProdSym("opencuda_cublas_trmm_reject_count");
  ASSERT_TRUE(reject != nullptr);
  static const char* const kNames[kTrmmReasonCount] = {
      "null_handle",      "null_pointer",     "side_invalid",     "uplo_invalid",
      "trans_invalid",    "diag_invalid",     "shape_nonpositive", "leading_dim",
      "dim_too_large",    "pointer_mode",     "stream",           "aliasing",
      "driver_launch"};
  // 名字直接对 stats 头（测试二进制与产物链接同一份 —— SA-0125 同款）。
  for (int i = 0; i < kTrmmReasonCount; ++i) {
    EXPECT_STR_EQ(opencuda::cublas::TrmmRejectReasonName(i), kNames[i]);
  }
  if (kTrmmReasonCount != 13) {
    EXPECT_EQ(kTrmmReasonCount, 13);
  }
  // 越界防御：reject_count(-1) / reject_count(kCount) 返回 0（不崩）。
  EXPECT_EQ(reject(-1), 0ull);
  EXPECT_EQ(reject(kTrmmReasonCount), 0ull);
  // summary 形态：reset 后为空串（契约：clear 不重建；下一次 Note* 重建）。
  ResetFn reset = (ResetFn)ProdSym("opencuda_cublas_trmm_admit_reset_stats");
  ASSERT_TRUE(reset != nullptr);
  reset();
  const char* const summaryPtr =
      ((const char* (*)(void))ProdSym("opencuda_cublas_trmm_reject_summary"))();
  EXPECT_STR_EQ(summaryPtr, "");
}
