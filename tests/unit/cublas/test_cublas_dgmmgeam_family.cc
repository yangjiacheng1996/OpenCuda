// OpenCuda · 单元测试 · dgmm/geam 族（SA-0131）
//
// 任务：T-cublas-v1-l3-dgmmgeam · SA-0131（阶段 3 批 7：dgmm 8 + geam 8 = 16 符号 W→T）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   SA-0131 给 16 个 W 符号加强定义（本地 = 新内核 dgmmgeam_kernel.cu；一元素一线程
//   grid-stride；逐元素族零依赖；固定计算序 → 跨运行逐位自洽）：
//   → 数值容差：dgmm（4 类型 × mode{0,1} × {base,_64}）+ geam（4 类型 × 7 代表
//     (ta,tb) 组合〔N/T/C 全覆盖 + 共轭〕× {base,_64}）：产物 vs CPU 高精度参考
//     （容差）+ 产物 vs 官方（容差）+ 跨运行逐位自洽 + 钩子 Δ。容差（探针实测裕量
//     dtol/gtol：dgmm S ≤5e-8 / D 0 / C ≤5e-8 / Z ≤1e-16；geam S ≤3.5e-8 / D 0 /
//     C ≤4.4e-8 / Z ≤7.2e-17）：fp32 输出（S/C）rtol=1e-5；fp64 输出（D/Z）
//     rtol=1e-10。
//   → **dgmm mode 语义**（dsem 探针钉死：mode=0 逐行 x[i·incx] / mode=1 逐列
//     x[j·incx]）：CPU 参照按钉死语义构造（双独立互证 —— 探针对官方钉死 + 本文件
//     对产物独立互证）。
//   → **geam trans=C = 共轭**（gsem 探针 errConj≈0 钉死；⚠ 与 syrk 族无共轭不同
//     —— 双解释对照由探针承担，本文件参照按共轭构造 + vs 官方互证）。
//   → **geam α/β 状态机**（gAB 探针 15 variant 钉死）：α==0 → A 不读（A=NaN 输出
//     仍 = β·B 值级无 NaN）；β==0 → B 不读；α0∧β0 → C:=0 写（NaN 预填被覆盖为 0
//     值级断言）；α/β=NaN → 全 NaN（值级，与官方 NaN 模式一致）。
//   → **DEVICE 指针模式 → 转发（hybrid 正常面）**：pointer_mode 计数 +1 + local
//     不动 + rc 一致 + 输出与官方逐位（都是官方算的）；恢复 HOST 后本地上 again。
//     ⚠ alpha/beta 设备缓冲（禁 host-stack）。dgmm 无 alpha/beta → 无此面
//     （dptr 探针 pointer mode 无关）。
//   → 退化路由（探针实证官方健康 → 转发 + 计数 + rc 一致 + local 不动）：
//     dgmm：mode2/mode7/modeneg/mneg/nneg/m0/n0/ldas/ldcs/incx0/nullhandle/C==A(S)；
//     geam：ta7/ta3/tb7/mneg/nneg/m0/n0/ldas/ldbs/ldcs/ldat/nullhandle/nullalpha/
//     nullbeta/catt/cbt/ca2（Z 抽查 ta7/nullhandle/nullalpha/catt）。
//     **排除**：NULL A/B/C/x（官方 rc=0 + 异步 fault 700 毒化上下文 —— dnull/gnull
//     探针全类型；§9.2.1#3）/ dgmm C==A 的 C/Z（官方堆损坏崩溃 —— dalias 探针）。
//     隔离探针 dnull_*/gnull_*/dalias_* 覆盖 + 代码评审。
//   → geam C==A/B ∧ N/N 混叠：官方正确计算（galias can/cb/cab）+ 本内核同元素安全
//     → **本地**：local +1 + vs 官方容差（产物/官方独立缓冲）。
//   → binding：16 符号在产物 .dynsym 全部 STB_GLOBAL + defined（W→T 证明）+ 10 钩子。
//   → 计数行为：reset 全清零；12 条枚举名字 + 顺序钉死（含越界防御）。
//
// ── 排除出共享套件的路径（§9.2.1#3 + 红线 D；探针证据在 ~/sa0131/out/）────────
//   * NULL A/B/C/x（dgmm/geam 全类型）：官方 rc=0 + **异步 fault(700)** —— 污染
//     上下文 → 后续测试假败。隔离探针覆盖 + 代码评审。
//   * dgmm C==A 的 C/Z：官方**堆损坏崩溃**（core dump）—— 污染上下文。
//   * dgmm C==A 的 S/D：官方写 A 的 padding（有效块正确）—— 只断言 rc + 计数，
//     **不断言值**（padding 损坏是官方行为）。
//   * 混叠/0 短路的 **值断言**（转发面产物 == 官方，只断言 rc + 计数 + local 不动）。
//
// ── 硬规矩对照（§9.2.1 + SA-0118~0130 坑）──────────────────────────────────────
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁；
//   * BLAS 向量（dgmm 的 x）永远设备缓冲（坑#4）；geam HOST 模式 alpha/beta →
//     host 标量（传值语义）；DEVICE 用例 alpha/beta 设备缓冲（禁 host-stack）；
//   * 读回缓冲 ≤ 分配宽度（DevBuf::Get 拒绝超量 —— 坑#3）；
//   * **测试用本批符号**（坑#4：trmm/gemm 是别人家的 T）；
//   * 参照缓冲按**被索引最大维**分配（a_elems 按 trans 取向 / x_elems = max(m,n)
//     —— 坑#1）；
//   * 参考拷贝在 Gen 之后（坑#8）；dlsym name = 真符号名（坑#9）；
//   * 函数指针 typedef 宏 `(*)args` 不带外层括号（SA-0119 坑#5）；
//   * **良态随机输入**（U(-1,1) / x ~U(0.5,1.5)）—— 固定种子；
//   * **枚举直传不钳制**（退化路由要传非法值 7/3/2…）；
//   * NaN 比较**值级**（isnan/isinf —— 禁 !=；SA-0128 坑#3）；
//   * 跨节复用缓冲**显式复位**（SA-0129 坑#1 —— Rig.ResetC）；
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
#include "libcudart/cublas/cublas_dgmmgeam_stats.h"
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

constexpr int kDgmmGeamReasonCount = opencuda::cublas::kDgmmGeamRejectReasonCount;
using opencuda::cublas::kDgmmGeamRejectNullHandle;
using opencuda::cublas::kDgmmGeamRejectNullPointer;
using opencuda::cublas::kDgmmGeamRejectModeInvalid;
using opencuda::cublas::kDgmmGeamRejectTransInvalid;
using opencuda::cublas::kDgmmGeamRejectIncxInvalid;
using opencuda::cublas::kDgmmGeamRejectShapeNonPositive;
using opencuda::cublas::kDgmmGeamRejectLeadingDim;
using opencuda::cublas::kDgmmGeamRejectDimTooLarge;
using opencuda::cublas::kDgmmGeamRejectPointerMode;
using opencuda::cublas::kDgmmGeamRejectStream;
using opencuda::cublas::kDgmmGeamRejectAliasing;
using opencuda::cublas::kDgmmGeamRejectDriverLaunch;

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

// ── 钩子 + 快照 ───────────────────────────────────────────────────────────────
using CountFn = unsigned long long (*)(int);
using TotalFn = unsigned long long (*)(void);
using SummaryFn = const char* (*)(void);
using ResetFn = void (*)(void);

struct DgmmGeamHooks {
  CountFn reject = nullptr;
  TotalFn local = nullptr;
  TotalFn dgmm = nullptr, geam = nullptr;
  TotalFn s = nullptr, d = nullptr, c = nullptr, z = nullptr;
  SummaryFn summary = nullptr;
  ResetFn reset = nullptr;
};
struct DgmmGeamSnapshot {
  unsigned long long local = 0;
  unsigned long long dgmm = 0, geam = 0;
  unsigned long long s = 0, d = 0, c = 0, z = 0;
  std::vector<unsigned long long> reject;
};

bool ResolveDgmmGeamHooks(DgmmGeamHooks* h, std::string* err) {
  h->reject = (CountFn)ProdSym("opencuda_cublas_dgmmgeam_reject_count");
  h->local = (TotalFn)ProdSym("opencuda_cublas_dgmmgeam_local_count");
  h->dgmm = (TotalFn)ProdSym("opencuda_cublas_dgmmgeam_dgmm_local_count");
  h->geam = (TotalFn)ProdSym("opencuda_cublas_dgmmgeam_geam_local_count");
  h->s = (TotalFn)ProdSym("opencuda_cublas_dgmmgeam_s_local_count");
  h->d = (TotalFn)ProdSym("opencuda_cublas_dgmmgeam_d_local_count");
  h->c = (TotalFn)ProdSym("opencuda_cublas_dgmmgeam_c_local_count");
  h->z = (TotalFn)ProdSym("opencuda_cublas_dgmmgeam_z_local_count");
  h->summary = (SummaryFn)ProdSym("opencuda_cublas_dgmmgeam_reject_summary");
  h->reset = (ResetFn)ProdSym("opencuda_cublas_dgmmgeam_admit_reset_stats");
  if (!h->reject || !h->local || !h->dgmm || !h->geam || !h->s || !h->d || !h->c || !h->z ||
      !h->summary || !h->reset) {
    *err = "产物里缺少 dgmm/geam 族强定义或钩子";
    return false;
  }
  return true;
}

DgmmGeamSnapshot SnapshotHooks(const DgmmGeamHooks& h) {
  DgmmGeamSnapshot snap;
  snap.local = h.local();
  snap.dgmm = h.dgmm();
  snap.geam = h.geam();
  snap.s = h.s();
  snap.d = h.d();
  snap.c = h.c();
  snap.z = h.z();
  snap.reject.resize(static_cast<size_t>(kDgmmGeamReasonCount), 0);
  for (int i = 0; i < kDgmmGeamReasonCount; ++i) {
    snap.reject[static_cast<size_t>(i)] = h.reject(i);
  }
  return snap;
}

// 场景 A/B 双验的 guard：产物 / 改名副本 / 上下文 / 钩子任一缺失 → SKIP（不 FAIL）。
bool GpuPrerequisites(DgmmGeamHooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveDgmmGeamHooks(h, err);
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
enum DgmmGeamTestType { kST = 0, kDT = 1, kCT = 2, kZT = 3 };
inline int TypeElemSize(DgmmGeamTestType t) {
  return (t == kST) ? 4 : (t == kDT) ? 8 : (t == kCT) ? 8 : 16;
}
inline bool TypeIsCplx(DgmmGeamTestType t) { return t == kCT || t == kZT; }
// 容差（探针实测裕量：dtol S ≤5e-8 / D 0 / C ≤5e-8 / Z ≤1e-16；gtol S ≤3.5e-8 /
// D 0 / C ≤4.4e-8 / Z ≤7.2e-17 → fp32 族 1e-5 »100×；fp64 族 1e-10 »1e6×）。
inline double TypeRtol(DgmmGeamTestType t) { return (t == kDT || t == kZT) ? 1e-10 : 1e-5; }
inline const char* TypeName(DgmmGeamTestType t) {
  return (t == kST) ? "S" : (t == kDT) ? "D" : (t == kCT) ? "C" : "Z";
}

// ── 良态随机生成（固定种子；x ~U(0.5,1.5) 良态对角）──────────────────────────────
inline void GenMatReal(int rows, int cols, int ld, uint64_t seed, std::vector<double>* M) {
  M->assign((size_t)ld * cols, 0.0);
  Rng rng(seed);
  for (int j = 0; j < cols; ++j)
    for (int i = 0; i < rows; ++i) (*M)[(size_t)i + (size_t)j * ld] = rng.Uniform(-1.0, 1.0);
}
inline void GenMatCplx(int rows, int cols, int ld, uint64_t seed,
                       std::vector<std::complex<double>>* M) {
  M->assign((size_t)ld * cols, std::complex<double>(0.0, 0.0));
  Rng rng(seed);
  for (int j = 0; j < cols; ++j)
    for (int i = 0; i < rows; ++i)
      (*M)[(size_t)i + (size_t)j * ld] =
          std::complex<double>(rng.Uniform(-1.0, 1.0), rng.Uniform(-1.0, 1.0));
}
inline void GenVecReal(int count, uint64_t seed, std::vector<double>* v) {
  v->assign(count, 0.0);
  Rng rng(seed);
  for (int i = 0; i < count; ++i) (*v)[(size_t)i] = rng.Uniform(0.5, 1.5);
}
inline void GenVecCplx(int count, uint64_t seed, std::vector<std::complex<double>>* v) {
  v->assign(count, std::complex<double>(0.0, 0.0));
  Rng rng(seed);
  for (int i = 0; i < count; ++i)
    (*v)[(size_t)i] = std::complex<double>(rng.Uniform(0.5, 1.5), rng.Uniform(-0.5, 0.5));
}

// ── 存储打包/解码（host double/complex<double> ↔ 设备字节）───────────────────────
inline std::vector<char> PackReal(DgmmGeamTestType t, const std::vector<double>& v) {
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
inline std::vector<double> DecodeReal(DgmmGeamTestType t, const std::vector<char>& b, size_t count) {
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
inline std::vector<char> PackCplx(DgmmGeamTestType t, const std::vector<std::complex<double>>& v) {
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
inline std::vector<std::complex<double>> DecodeCplx(DgmmGeamTestType t, const std::vector<char>& b,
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

// ── CPU 参考（fp64 累加；语义 = 探针钉死；与本文件双独立互证）──────────────────────
//   dgmm：mode=0 → C(i,j) = A(i,j)·x[i·incx]（逐行）；mode=1 → x[j·incx]（逐列）。
//   ⚠ C 按「m×n 列主序、前导维 ldc 分配 n*ldc」（坑#1）。
inline std::vector<double> DgmmRefReal(int mode, int m, int n, int lda, int ldc, int incx,
                                       const std::vector<double>& A, const std::vector<double>& x) {
  std::vector<double> C((size_t)n * ldc, 0.0);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      const double xv = x[(size_t)((mode == 0) ? i : j) * incx];
      C[(size_t)i + (size_t)j * ldc] = A[(size_t)i + (size_t)j * lda] * xv;
    }
  return C;
}
inline std::vector<std::complex<double>> DgmmRefCplx(
    int mode, int m, int n, int lda, int ldc, int incx,
    const std::vector<std::complex<double>>& A, const std::vector<std::complex<double>>& x) {
  std::vector<std::complex<double>> C((size_t)n * ldc);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      const std::complex<double> xv = x[(size_t)((mode == 0) ? i : j) * incx];
      C[(size_t)i + (size_t)j * ldc] = A[(size_t)i + (size_t)j * lda] * xv;
    }
  return C;
}

//   geam：C = α·op(A) + β·op(B)；op(X)(i,j)：N→X(i,j)；T/C→X(j,i)；trans=C →
//   取出值共轭（gsem 探针钉死；实数无共轭）。
inline std::vector<double> GeamRefReal(int m, int n, int lda, int ldb, int ldc, double alpha,
                                       const std::vector<double>& A, int ta, double beta,
                                       const std::vector<double>& B, int tb) {
  std::vector<double> C((size_t)n * ldc, 0.0);
  auto elt = [&](const std::vector<double>& X, int ld, int i, int j, int trans) -> double {
    const int r = (trans == 0) ? i : j;
    const int cc = (trans == 0) ? j : i;
    return X[(size_t)r + (size_t)cc * ld];
  };
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i)
      C[(size_t)i + (size_t)j * ldc] =
          alpha * elt(A, lda, i, j, ta) + beta * elt(B, ldb, i, j, tb);
  return C;
}
inline std::vector<std::complex<double>> GeamRefCplx(
    int m, int n, int lda, int ldb, int ldc, const std::complex<double>& alpha,
    const std::vector<std::complex<double>>& A, int ta, const std::complex<double>& beta,
    const std::vector<std::complex<double>>& B, int tb) {
  std::vector<std::complex<double>> C((size_t)n * ldc);
  auto elt = [&](const std::vector<std::complex<double>>& X, int ld, int i, int j,
                 int trans) -> std::complex<double> {
    const int r = (trans == 0) ? i : j;
    const int cc = (trans == 0) ? j : i;
    std::complex<double> v = X[(size_t)r + (size_t)cc * ld];
    if (trans == 2) v = std::conj(v);  // 共轭（gsem 探针钉死）。
    return v;
  };
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i)
      C[(size_t)i + (size_t)j * ldc] =
          alpha * elt(A, lda, i, j, ta) + beta * elt(B, ldb, i, j, tb);
  return C;
}

// ── 误差度量 + 有效块提取 ─────────────────────────────────────────────────────────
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
// NaN 计数（值级 —— 坑#3 禁 !=）。
inline int CountNanReal(const std::vector<double>& v) {
  int c = 0;
  for (double x : v) if (std::isnan(x)) ++c;
  return c;
}
inline int CountNanCplx(const std::vector<std::complex<double>>& v) {
  int c = 0;
  for (const auto& x : v) if (std::isnan(x.real()) || std::isnan(x.imag())) ++c;
  return c;
}

// ── 被测符号函数指针 typedef（⚠ `(*)args` 不带外层括号 —— SA-0119 坑#5）──────────
#define DGMM_V(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, int, int, const T*, int, const T*, int, T*, int);
DGMM_V(Sdgmm, float)
DGMM_V(Ddgmm, double)
DGMM_V(Cdgmm, cuComplex)
DGMM_V(Zdgmm, cuDoubleComplex)
#undef DGMM_V
#define DGMM_64(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t, int64_t, int64_t, const T*, int64_t, const T*, int64_t, T*, int64_t);
DGMM_64(Sdgmm64, float)
DGMM_64(Ddgmm64, double)
DGMM_64(Cdgmm64, cuComplex)
DGMM_64(Zdgmm64, cuDoubleComplex)
#undef DGMM_64
#define GEAM_V(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, const T*, const T*, int, const T*, const T*, int, T*, int);
GEAM_V(Sgeam, float)
GEAM_V(Dgeam, double)
GEAM_V(Cgeam, cuComplex)
GEAM_V(Zgeam, cuDoubleComplex)
#undef GEAM_V
#define GEAM_64(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int64_t, int64_t, const T*, const T*, int64_t, const T*, const T*, int64_t, T*, int64_t);
GEAM_64(Sgeam64, float)
GEAM_64(Dgeam64, double)
GEAM_64(Cgeam64, cuComplex)
GEAM_64(Zgeam64, cuDoubleComplex)
#undef GEAM_64

// ⚠ 枚举直传（不钳制）—— 退化路由用例要传非法值（7/3/2…）探官方/准入行为。
inline cublasSideMode_t ModeOf(int m) { return static_cast<cublasSideMode_t>(m); }
inline cublasOperation_t TransOf(int t) { return static_cast<cublasOperation_t>(t); }

// ── 调用分派（fn = ProdSym/OffSym 的 void*；按类型 cast）─────────────────────────
inline cublasStatus_t CallDgmm(DgmmGeamTestType t, void* fn, cublasHandle_t h, int mode, int m,
                               int n, const void* A, int lda, const void* x, int incx, void* C,
                               int ldc) {
  switch (t) {
    case kST: return ((SdgmmFn)fn)(h, ModeOf(mode), m, n, (const float*)A, lda, (const float*)x, incx, (float*)C, ldc);
    case kDT: return ((DdgmmFn)fn)(h, ModeOf(mode), m, n, (const double*)A, lda, (const double*)x, incx, (double*)C, ldc);
    case kCT: return ((CdgmmFn)fn)(h, ModeOf(mode), m, n, (const cuComplex*)A, lda, (const cuComplex*)x, incx, (cuComplex*)C, ldc);
    default:  return ((ZdgmmFn)fn)(h, ModeOf(mode), m, n, (const cuDoubleComplex*)A, lda, (const cuDoubleComplex*)x, incx, (cuDoubleComplex*)C, ldc);
  }
}
inline cublasStatus_t CallDgmm64(DgmmGeamTestType t, void* fn, cublasHandle_t h, int mode,
                                 int64_t m, int64_t n, const void* A, int64_t lda, const void* x,
                                 int64_t incx, void* C, int64_t ldc) {
  switch (t) {
    case kST: return ((Sdgmm64Fn)fn)(h, ModeOf(mode), m, n, (const float*)A, lda, (const float*)x, incx, (float*)C, ldc);
    case kDT: return ((Ddgmm64Fn)fn)(h, ModeOf(mode), m, n, (const double*)A, lda, (const double*)x, incx, (double*)C, ldc);
    case kCT: return ((Cdgmm64Fn)fn)(h, ModeOf(mode), m, n, (const cuComplex*)A, lda, (const cuComplex*)x, incx, (cuComplex*)C, ldc);
    default:  return ((Zdgmm64Fn)fn)(h, ModeOf(mode), m, n, (const cuDoubleComplex*)A, lda, (const cuDoubleComplex*)x, incx, (cuDoubleComplex*)C, ldc);
  }
}
inline cublasStatus_t CallGeam(DgmmGeamTestType t, void* fn, cublasHandle_t h, int ta, int tb,
                               int m, int n, const void* alpha, const void* A, int lda,
                               const void* beta, const void* B, int ldb, void* C, int ldc) {
  switch (t) {
    case kST: return ((SgeamFn)fn)(h, TransOf(ta), TransOf(tb), m, n, (const float*)alpha, (const float*)A, lda, (const float*)beta, (const float*)B, ldb, (float*)C, ldc);
    case kDT: return ((DgeamFn)fn)(h, TransOf(ta), TransOf(tb), m, n, (const double*)alpha, (const double*)A, lda, (const double*)beta, (const double*)B, ldb, (double*)C, ldc);
    case kCT: return ((CgeamFn)fn)(h, TransOf(ta), TransOf(tb), m, n, (const cuComplex*)alpha, (const cuComplex*)A, lda, (const cuComplex*)beta, (const cuComplex*)B, ldb, (cuComplex*)C, ldc);
    default:  return ((ZgeamFn)fn)(h, TransOf(ta), TransOf(tb), m, n, (const cuDoubleComplex*)alpha, (const cuDoubleComplex*)A, lda, (const cuDoubleComplex*)beta, (const cuDoubleComplex*)B, ldb, (cuDoubleComplex*)C, ldc);
  }
}
inline cublasStatus_t CallGeam64(DgmmGeamTestType t, void* fn, cublasHandle_t h, int ta, int tb,
                                 int64_t m, int64_t n, const void* alpha, const void* A,
                                 int64_t lda, const void* beta, const void* B, int64_t ldb,
                                 void* C, int64_t ldc) {
  switch (t) {
    case kST: return ((Sgeam64Fn)fn)(h, TransOf(ta), TransOf(tb), m, n, (const float*)alpha, (const float*)A, lda, (const float*)beta, (const float*)B, ldb, (float*)C, ldc);
    case kDT: return ((Dgeam64Fn)fn)(h, TransOf(ta), TransOf(tb), m, n, (const double*)alpha, (const double*)A, lda, (const double*)beta, (const double*)B, ldb, (double*)C, ldc);
    case kCT: return ((Cgeam64Fn)fn)(h, TransOf(ta), TransOf(tb), m, n, (const cuComplex*)alpha, (const cuComplex*)A, lda, (const cuComplex*)beta, (const cuComplex*)B, ldb, (cuComplex*)C, ldc);
    default:  return ((Zgeam64Fn)fn)(h, TransOf(ta), TransOf(tb), m, n, (const cuDoubleComplex*)alpha, (const cuDoubleComplex*)A, lda, (const cuDoubleComplex*)beta, (const cuDoubleComplex*)B, ldb, (cuDoubleComplex*)C, ldc);
  }
}

std::string SymName(DgmmGeamTestType t, const char* suffix) {
  return std::string("cublas") + TypeName(t) + suffix;
}

// ── 装置：dgmm（A/x/C 打包上传 + 读回；分配宽度 = 读回宽度 —— 坑#3）─────────────────
struct DgmmRig {
  int m = 0, n = 0, lda = 0, ldc = 0;
  int a_elems = 0, x_elems = 0, c_elems = 0;
  DevBuf aBuf, xBuf, cBuf;
  std::vector<char> aSrc, xSrc, cSrc;

  bool Setup(DgmmGeamTestType t, int m_, int n_, int lda_, int ldc_, uint64_t seedA,
             uint64_t seedX) {
    m = m_; n = n_; lda = lda_; ldc = ldc_;
    a_elems = lda_ * n_;               // A 存储 m×n @lda（被索引最大维）。
    x_elems = (m_ > n_) ? m_ : n_;     // x 消费 max(m,n)（mode 无关上界 —— 坑#1）。
    c_elems = ldc_ * n_;
    if (TypeIsCplx(t)) {
      std::vector<std::complex<double>> Ac, xc, Cc;
      GenMatCplx(m, n, lda, seedA, &Ac);
      GenVecCplx(x_elems, seedX, &xc);
      Cc.assign((size_t)c_elems, std::complex<double>(0.0, 0.0));
      aSrc = PackCplx(t, Ac);
      xSrc = PackCplx(t, xc);
      cSrc = PackCplx(t, Cc);
    } else {
      std::vector<double> Ad, xd, Cd;
      GenMatReal(m, n, lda, seedA, &Ad);
      GenVecReal(x_elems, seedX, &xd);
      Cd.assign((size_t)c_elems, 0.0);
      aSrc = PackReal(t, Ad);
      xSrc = PackReal(t, xd);
      cSrc = PackReal(t, Cd);
    }
    return aBuf.Put(aSrc.data(), aSrc.size()) && xBuf.Put(xSrc.data(), xSrc.size()) &&
           cBuf.Put(cSrc.data(), cSrc.size());
  }
  void ResetC() { cBuf.Put(cSrc.data(), cSrc.size()); }
  std::vector<double> ReadCReal(DgmmGeamTestType t) const {
    std::vector<char> raw((size_t)c_elems * TypeElemSize(t), 0);
    cBuf.Get(raw.data(), raw.size());
    return DecodeReal(t, raw, c_elems);
  }
  std::vector<std::complex<double>> ReadCCplx(DgmmGeamTestType t) const {
    std::vector<char> raw((size_t)c_elems * TypeElemSize(t), 0);
    cBuf.Get(raw.data(), raw.size());
    return DecodeCplx(t, raw, c_elems);
  }
};

// ── 装置：geam（A/B/C；lda/ldb 按 trans 取向分配 —— 坑#1）──────────────────────────
struct GeamRig {
  int m = 0, n = 0, lda = 0, ldb = 0, ldc = 0;
  int ta = 0, tb = 0;
  int a_elems = 0, b_elems = 0, c_elems = 0;
  DevBuf aBuf, bBuf, cBuf;
  std::vector<char> aSrc, bSrc, cSrc;

  bool Setup(DgmmGeamTestType t, int ta_, int tb_, int m_, int n_, int lda_, int ldb_, int ldc_,
             uint64_t seedA, uint64_t seedB) {
    m = m_; n = n_; ta = ta_; tb = tb_; lda = lda_; ldb = ldb_; ldc = ldc_;
    // A 存储：ta=0 → m×n @lda（lda·n 元素）；ta≠0 → n×m @lda（lda·m 元素）。
    a_elems = (ta_ == 0) ? lda_ * n_ : lda_ * m_;
    b_elems = (tb_ == 0) ? ldb_ * n_ : ldb_ * m_;
    c_elems = ldc_ * n_;
    const int aRows = (ta_ == 0) ? m_ : n_;
    const int aCols = (ta_ == 0) ? n_ : m_;
    const int bRows = (tb_ == 0) ? m_ : n_;
    const int bCols = (tb_ == 0) ? n_ : m_;
    if (TypeIsCplx(t)) {
      std::vector<std::complex<double>> Ac, Bc, Cc;
      GenMatCplx(aRows, aCols, lda, seedA, &Ac);
      GenMatCplx(bRows, bCols, ldb, seedB, &Bc);
      Cc.assign((size_t)c_elems, std::complex<double>(0.0, 0.0));
      aSrc = PackCplx(t, Ac);
      bSrc = PackCplx(t, Bc);
      cSrc = PackCplx(t, Cc);
    } else {
      std::vector<double> Ad, Bd, Cd;
      GenMatReal(aRows, aCols, lda, seedA, &Ad);
      GenMatReal(bRows, bCols, ldb, seedB, &Bd);
      Cd.assign((size_t)c_elems, 0.0);
      aSrc = PackReal(t, Ad);
      bSrc = PackReal(t, Bd);
      cSrc = PackReal(t, Cd);
    }
    return aBuf.Put(aSrc.data(), aSrc.size()) && bBuf.Put(bSrc.data(), bSrc.size()) &&
           cBuf.Put(cSrc.data(), cSrc.size());
  }
  void ResetC() { cBuf.Put(cSrc.data(), cSrc.size()); }
  std::vector<double> ReadCReal(DgmmGeamTestType t) const {
    std::vector<char> raw((size_t)c_elems * TypeElemSize(t), 0);
    cBuf.Get(raw.data(), raw.size());
    return DecodeReal(t, raw, c_elems);
  }
  std::vector<std::complex<double>> ReadCCplx(DgmmGeamTestType t) const {
    std::vector<char> raw((size_t)c_elems * TypeElemSize(t), 0);
    cBuf.Get(raw.data(), raw.size());
    return DecodeCplx(t, raw, c_elems);
  }
};

// ── 退化路由小工具：产物/官方同输入 → rc 一致 + 指定原因计数 +1 + local 不动 ────
void RunRoute(const DgmmGeamHooks& hooks, const char* name, int reason,
              const std::function<cublasStatus_t()>& prod_call,
              const std::function<cublasStatus_t()>& off_call, int* failures) {
  const DgmmGeamSnapshot before = SnapshotHooks(hooks);
  const cublasStatus_t rc_p = prod_call();
  const cublasStatus_t rc_o = off_call();
  const DgmmGeamSnapshot after = SnapshotHooks(hooks);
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
// 用例 1：dgmm 容差（4 类型 × mode{0,1} × {base,_64} = 16 组合；产物 vs CPU 参照
//         + vs 官方 + 跨运行逐位自洽 + A/x 只读 + 钩子 Δ）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasDgmmGeamFamily, DgmmTolerance) {
  DgmmGeamHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  const int m = 5, n = 4;  // 非方（mode L/R 的 m/n 消费差异可观测）。
  for (int t = 0; t < 4; ++t) {
    const DgmmGeamTestType tt = static_cast<DgmmGeamTestType>(t);
    for (int mode = 0; mode < 2; ++mode) {
      for (int variant = 0; variant < 2; ++variant) {
        const int lda = m + 1, ldc = m + 1;
        DgmmRig rig;
        if (!rig.Setup(tt, m, n, lda, ldc, 200u + (uint64_t)t * 20u + (uint64_t)mode * 10u +
                                        (uint64_t)variant,
                       800u + (uint64_t)t * 20u + (uint64_t)mode * 10u)) {
          ++failures;
          continue;
        }
        const std::string sname = SymName(tt, variant == 0 ? "dgmm" : "dgmm_64");
        void* prod = ProdSym(sname.c_str());
        void* off = OffSym(sname.c_str());
        if (!prod || !off) { ++failures; continue; }

        // 产物（base 或 _64）。
        const cublasStatus_t rc_p =
            variant == 0
                ? CallDgmm(tt, prod, h, mode, m, n, DPc(rig.aBuf.ptr), lda, DPc(rig.xBuf.ptr), 1,
                           DPw(rig.cBuf.ptr), ldc)
                : CallDgmm64(tt, prod, h, mode, m, n, DPc(rig.aBuf.ptr), lda, DPc(rig.xBuf.ptr),
                             1, DPw(rig.cBuf.ptr), ldc);
        SyncDefault();
        std::vector<char> rawP((size_t)rig.c_elems * TypeElemSize(tt), 0);
        rig.cBuf.Get(rawP.data(), rawP.size());
        ++prod_calls;
        // 跨运行逐位自洽（重传 C → 再跑一次产物 → 逐位比较）。
        rig.ResetC();
        const cublasStatus_t rc_p2 =
            variant == 0
                ? CallDgmm(tt, prod, h, mode, m, n, DPc(rig.aBuf.ptr), lda, DPc(rig.xBuf.ptr), 1,
                           DPw(rig.cBuf.ptr), ldc)
                : CallDgmm64(tt, prod, h, mode, m, n, DPc(rig.aBuf.ptr), lda, DPc(rig.xBuf.ptr),
                             1, DPw(rig.cBuf.ptr), ldc);
        SyncDefault();
        std::vector<char> rawP2((size_t)rig.c_elems * TypeElemSize(tt), 0);
        rig.cBuf.Get(rawP2.data(), rawP2.size());
        if (rc_p2 != rc_p || rawP != rawP2) {
          ++failures;
          std::fprintf(stderr, "    [dgmm %s mode%d v%d] 跨运行不自洽\n", TypeName(tt), mode,
                       variant);
        }
        // 官方（独立缓冲：重传 C —— A/x 只读不需重传）。
        rig.ResetC();
        const cublasStatus_t rc_o =
            variant == 0
                ? CallDgmm(tt, off, h, mode, m, n, DPc(rig.aBuf.ptr), lda, DPc(rig.xBuf.ptr), 1,
                           DPw(rig.cBuf.ptr), ldc)
                : CallDgmm64(tt, off, h, mode, m, n, DPc(rig.aBuf.ptr), lda, DPc(rig.xBuf.ptr),
                             1, DPw(rig.cBuf.ptr), ldc);
        SyncDefault();
        std::vector<char> rawO((size_t)rig.c_elems * TypeElemSize(tt), 0);
        rig.cBuf.Get(rawO.data(), rawO.size());

        if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
          ++failures;
          std::fprintf(stderr, "    [dgmm %s mode%d v%d] rc 产物=%d 官方=%d\n", TypeName(tt),
                       mode, variant, (int)rc_p, (int)rc_o);
          continue;
        }
        // A/x 只读。
        std::vector<char> aAfter((size_t)rig.a_elems * TypeElemSize(tt), 0);
        rig.aBuf.Get(aAfter.data(), aAfter.size());
        if (aAfter != rig.aSrc) {
          ++failures;
          std::fprintf(stderr, "    [dgmm %s] A 被写（应只读）\n", TypeName(tt));
        }
        std::vector<char> xAfter((size_t)rig.x_elems * TypeElemSize(tt), 0);
        rig.xBuf.Get(xAfter.data(), xAfter.size());
        if (xAfter != rig.xSrc) {
          ++failures;
          std::fprintf(stderr, "    [dgmm %s] x 被写（应只读）\n", TypeName(tt));
        }

        const double rtol = TypeRtol(tt);
        if (TypeIsCplx(tt)) {
          const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
          const std::vector<std::complex<double>> srcX = DecodeCplx(tt, rig.xSrc, rig.x_elems);
          const std::vector<std::complex<double>> ref = ValidCplx(
              DgmmRefCplx(mode, m, n, lda, ldc, 1, srcA, srcX), m, n, ldc);
          const std::vector<std::complex<double>> gotP =
              ValidCplx(DecodeCplx(tt, rawP, rig.c_elems), m, n, ldc);
          const std::vector<std::complex<double>> gotO =
              ValidCplx(DecodeCplx(tt, rawO, rig.c_elems), m, n, ldc);
          const double eRef = RelErrCplx(gotP, ref);
          const double eOff = RelErrCplx(gotP, gotO);
          if (!(eRef <= rtol)) {
            ++failures;
            std::fprintf(stderr, "    [dgmm %s mode%d v%d vs ref] e=%.3e\n", TypeName(tt), mode,
                         variant, eRef);
          }
          if (!(eOff <= rtol)) {
            ++failures;
            std::fprintf(stderr, "    [dgmm %s mode%d v%d vs off] e=%.3e\n", TypeName(tt), mode,
                         variant, eOff);
          }
        } else {
          const std::vector<double> srcA = DecodeReal(tt, rig.aSrc, rig.a_elems);
          const std::vector<double> srcX = DecodeReal(tt, rig.xSrc, rig.x_elems);
          const std::vector<double> ref =
              ValidReal(DgmmRefReal(mode, m, n, lda, ldc, 1, srcA, srcX), m, n, ldc);
          const std::vector<double> gotP = ValidReal(DecodeReal(tt, rawP, rig.c_elems), m, n, ldc);
          const std::vector<double> gotO = ValidReal(DecodeReal(tt, rawO, rig.c_elems), m, n, ldc);
          const double eRef = RelErrReal(gotP, ref);
          const double eOff = RelErrReal(gotP, gotO);
          if (!(eRef <= rtol)) {
            ++failures;
            std::fprintf(stderr, "    [dgmm %s mode%d v%d vs ref] e=%.3e\n", TypeName(tt), mode,
                         variant, eRef);
          }
          if (!(eOff <= rtol)) {
            ++failures;
            std::fprintf(stderr, "    [dgmm %s mode%d v%d vs off] e=%.3e\n", TypeName(tt), mode,
                         variant, eOff);
          }
        }
      }
    }
  }
  // 钩子 Δ：4T × 2 mode × 2 variant × 2（跨运行重跑也计数）= 32 local；
  // dgmm_local=32；分类型各 8。
  const DgmmGeamSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 32 || snap.dgmm != 32 || snap.geam != 0 || snap.s != 8 || snap.d != 8 ||
      snap.c != 8 || snap.z != 8) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu dgmm=%llu geam=%llu s=%llu d=%llu c=%llu z=%llu"
                         "（期望 32/32/0/8/8/8/8）\n",
                 snap.local, snap.dgmm, snap.geam, snap.s, snap.d, snap.c, snap.z);
  }
  (void)prod_calls;
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 2：geam 容差（4 类型 × 7 代表 (ta,tb)〔N/T/C 全覆盖 + 共轭单/双侧〕×
//         {base,_64} = 56 组合；产物 vs CPU 参照 + vs 官方 + 跨运行逐位自洽 +
//         A/B 只读 + 钩子 Δ）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasDgmmGeamFamily, GeamTolerance) {
  DgmmGeamHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  // 7 组合：N/N、T/N、N/T、T/T、C/C（双侧共轭）、C/N（单侧）、N/C。
  const int combos[7][2] = {
      {0, 0}, {1, 0}, {0, 1}, {1, 1}, {2, 2}, {2, 0}, {0, 2},
  };
  const int m = 4, n = 3;
  for (int t = 0; t < 4; ++t) {
    const DgmmGeamTestType tt = static_cast<DgmmGeamTestType>(t);
    for (int ci = 0; ci < 7; ++ci) {
      const int ta = combos[ci][0], tb = combos[ci][1];
      const int lda = ((ta == 0) ? m : n) + 1;
      const int ldb = ((tb == 0) ? m : n) + 1;
      const int ldc = m + 1;
      for (int variant = 0; variant < 2; ++variant) {
        GeamRig rig;
        if (!rig.Setup(tt, ta, tb, m, n, lda, ldb, ldc,
                       300u + (uint64_t)t * 100u + (uint64_t)ci * 10u + (uint64_t)variant,
                       700u + (uint64_t)t * 100u + (uint64_t)ci * 10u + (uint64_t)variant)) {
          ++failures;
          continue;
        }
        // alpha/beta（host 标量；复数非平凡值）。
        float af = 1.5f, bf = -0.5f;
        double ad = 1.5, bd = -0.5;
        cuComplex ac = CF(1.5f, -0.5f), bc = CF(-1.0f, 2.0f);
        cuDoubleComplex az = CZ(1.5, -0.5), bz = CZ(-1.0, 2.0);
        const void* alpha = (tt == kST) ? (const void*)&af : (tt == kDT) ? (const void*)&ad
                          : (tt == kCT) ? (const void*)&ac : (const void*)&az;
        const void* beta = (tt == kST) ? (const void*)&bf : (tt == kDT) ? (const void*)&bd
                           : (tt == kCT) ? (const void*)&bc : (const void*)&bz;
        const std::string sname = SymName(tt, variant == 0 ? "geam" : "geam_64");
        void* prod = ProdSym(sname.c_str());
        void* off = OffSym(sname.c_str());
        if (!prod || !off) { ++failures; continue; }

        const cublasStatus_t rc_p =
            variant == 0
                ? CallGeam(tt, prod, h, ta, tb, m, n, alpha, DPc(rig.aBuf.ptr), lda, beta,
                           DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc)
                : CallGeam64(tt, prod, h, ta, tb, m, n, alpha, DPc(rig.aBuf.ptr), lda, beta,
                             DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
        SyncDefault();
        std::vector<char> rawP((size_t)rig.c_elems * TypeElemSize(tt), 0);
        rig.cBuf.Get(rawP.data(), rawP.size());
        // 跨运行逐位自洽。
        rig.ResetC();
        const cublasStatus_t rc_p2 =
            variant == 0
                ? CallGeam(tt, prod, h, ta, tb, m, n, alpha, DPc(rig.aBuf.ptr), lda, beta,
                           DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc)
                : CallGeam64(tt, prod, h, ta, tb, m, n, alpha, DPc(rig.aBuf.ptr), lda, beta,
                             DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
        SyncDefault();
        std::vector<char> rawP2((size_t)rig.c_elems * TypeElemSize(tt), 0);
        rig.cBuf.Get(rawP2.data(), rawP2.size());
        if (rc_p2 != rc_p || rawP != rawP2) {
          ++failures;
          std::fprintf(stderr, "    [geam %s ta%d tb%d v%d] 跨运行不自洽\n", TypeName(tt), ta,
                       tb, variant);
        }
        rig.ResetC();
        const cublasStatus_t rc_o =
            variant == 0
                ? CallGeam(tt, off, h, ta, tb, m, n, alpha, DPc(rig.aBuf.ptr), lda, beta,
                           DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc)
                : CallGeam64(tt, off, h, ta, tb, m, n, alpha, DPc(rig.aBuf.ptr), lda, beta,
                             DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
        SyncDefault();
        std::vector<char> rawO((size_t)rig.c_elems * TypeElemSize(tt), 0);
        rig.cBuf.Get(rawO.data(), rawO.size());

        if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
          ++failures;
          std::fprintf(stderr, "    [geam %s ta%d tb%d v%d] rc 产物=%d 官方=%d\n", TypeName(tt),
                       ta, tb, variant, (int)rc_p, (int)rc_o);
          continue;
        }
        // A/B 只读。
        std::vector<char> aAfter((size_t)rig.a_elems * TypeElemSize(tt), 0);
        rig.aBuf.Get(aAfter.data(), aAfter.size());
        if (aAfter != rig.aSrc) {
          ++failures;
          std::fprintf(stderr, "    [geam %s] A 被写（应只读）\n", TypeName(tt));
        }
        std::vector<char> bAfter((size_t)rig.b_elems * TypeElemSize(tt), 0);
        rig.bBuf.Get(bAfter.data(), bAfter.size());
        if (bAfter != rig.bSrc) {
          ++failures;
          std::fprintf(stderr, "    [geam %s] B 被写（应只读）\n", TypeName(tt));
        }

        const double rtol = TypeRtol(tt);
        if (TypeIsCplx(tt)) {
          const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
          const std::vector<std::complex<double>> srcB = DecodeCplx(tt, rig.bSrc, rig.b_elems);
          const std::complex<double> al(1.5, -0.5), be(-1.0, 2.0);
          const std::vector<std::complex<double>> ref = ValidCplx(
              GeamRefCplx(m, n, lda, ldb, ldc, al, srcA, ta, be, srcB, tb), m, n, ldc);
          const std::vector<std::complex<double>> gotP =
              ValidCplx(DecodeCplx(tt, rawP, rig.c_elems), m, n, ldc);
          const std::vector<std::complex<double>> gotO =
              ValidCplx(DecodeCplx(tt, rawO, rig.c_elems), m, n, ldc);
          const double eRef = RelErrCplx(gotP, ref);
          const double eOff = RelErrCplx(gotP, gotO);
          if (!(eRef <= rtol)) {
            ++failures;
            std::fprintf(stderr, "    [geam %s ta%d tb%d v%d vs ref] e=%.3e\n", TypeName(tt), ta,
                         tb, variant, eRef);
          }
          if (!(eOff <= rtol)) {
            ++failures;
            std::fprintf(stderr, "    [geam %s ta%d tb%d v%d vs off] e=%.3e\n", TypeName(tt), ta,
                         tb, variant, eOff);
          }
        } else {
          const std::vector<double> srcA = DecodeReal(tt, rig.aSrc, rig.a_elems);
          const std::vector<double> srcB = DecodeReal(tt, rig.bSrc, rig.b_elems);
          const std::vector<double> ref =
              ValidReal(GeamRefReal(m, n, lda, ldb, ldc, 1.5, srcA, ta, -0.5, srcB, tb), m, n, ldc);
          const std::vector<double> gotP = ValidReal(DecodeReal(tt, rawP, rig.c_elems), m, n, ldc);
          const std::vector<double> gotO = ValidReal(DecodeReal(tt, rawO, rig.c_elems), m, n, ldc);
          const double eRef = RelErrReal(gotP, ref);
          const double eOff = RelErrReal(gotP, gotO);
          if (!(eRef <= rtol)) {
            ++failures;
            std::fprintf(stderr, "    [geam %s ta%d tb%d v%d vs ref] e=%.3e\n", TypeName(tt), ta,
                         tb, variant, eRef);
          }
          if (!(eOff <= rtol)) {
            ++failures;
            std::fprintf(stderr, "    [geam %s ta%d tb%d v%d vs off] e=%.3e\n", TypeName(tt), ta,
                         tb, variant, eOff);
          }
        }
      }
    }
  }
  // 钩子 Δ：4T × 7 组合 × 2 variant × 2（跨运行重跑也计数）= 112 local；
  // geam_local=112；分类型各 28。
  const DgmmGeamSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 112 || snap.geam != 112 || snap.dgmm != 0 || snap.s != 28 || snap.d != 28 ||
      snap.c != 28 || snap.z != 28) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu geam=%llu dgmm=%llu s=%llu d=%llu c=%llu z=%llu"
                         "（期望 112/112/0/28/28/28/28）\n",
                 snap.local, snap.geam, snap.dgmm, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 3：geam α/β 状态机（gAB 探针钉死语义的值级互证 —— 4T × {ctrl, a0, b0,
//         a0_anan, b0_anan, a0b0_cnan, anan, bnan}）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasDgmmGeamFamily, GeamAlphaBetaSemantics) {
  DgmmGeamHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  const int m = 4, n = 3, lda = m + 1, ldb = m + 1, ldc = m + 1;
  for (int t = 0; t < 4; ++t) {
    const DgmmGeamTestType tt = static_cast<DgmmGeamTestType>(t);
    for (int v = 0; v < 8; ++v) {
      GeamRig rig;
      if (!rig.Setup(tt, 0, 0, m, n, lda, ldb, ldc, 400u + (uint64_t)t * 10u + (uint64_t)v,
                     600u + (uint64_t)t * 10u + (uint64_t)v)) {
        ++failures;
        continue;
      }
      // 标量与预填按 variant（NaN 毒化 A/B；C 预填 NaN）。
      double aRe = 1.5, aIm = -0.5, bRe = -1.0, bIm = 2.0;
      if (tt == kST || tt == kDT) { aRe = 1.5; aIm = 0.0; bRe = -0.5; bIm = 0.0; }
      bool cNan = false, aNan = false, bNan = false, aZero = false, bZero = false;
      switch (v) {
        case 0: break;  // ctrl
        case 1: aZero = true; break;                       // a0：α=0 → C=β·B
        case 2: bZero = true; break;                       // b0：β=0 → C=α·A
        case 3: aZero = true; aNan = true; break;          // a0_anan：A=NaN → 仍 = β·B
        case 4: bZero = true; bNan = true; break;          // b0_anan
        case 5: aZero = true; bZero = true; cNan = true; break;  // a0b0_cnan：C:=0 写
        case 6: aRe = std::nan(""); if (TypeIsCplx(tt)) aIm = std::nan(""); break;  // anan
        case 7: bRe = std::nan(""); if (TypeIsCplx(tt)) bIm = std::nan(""); break;  // bnan
        default: break;
      }
      if (aZero) { aRe = 0.0; aIm = 0.0; }
      if (bZero) { bRe = 0.0; bIm = 0.0; }
      if (aNan) {
        if (TypeIsCplx(tt)) {
          std::vector<std::complex<double>> Ac = DecodeCplx(tt, rig.aSrc, rig.a_elems);
          for (auto& x : Ac) x = std::complex<double>(std::nan(""), std::nan(""));
          rig.aSrc = PackCplx(tt, Ac);
        } else {
          std::vector<double> Ad = DecodeReal(tt, rig.aSrc, rig.a_elems);
          for (auto& x : Ad) x = (tt == kST) ? (double)NanF() : NanD();
          rig.aSrc = PackReal(tt, Ad);
        }
        rig.aBuf.Put(rig.aSrc.data(), rig.aSrc.size());
      }
      if (bNan) {
        if (TypeIsCplx(tt)) {
          std::vector<std::complex<double>> Bc = DecodeCplx(tt, rig.bSrc, rig.b_elems);
          for (auto& x : Bc) x = std::complex<double>(std::nan(""), std::nan(""));
          rig.bSrc = PackCplx(tt, Bc);
        } else {
          std::vector<double> Bd = DecodeReal(tt, rig.bSrc, rig.b_elems);
          for (auto& x : Bd) x = (tt == kST) ? (double)NanF() : NanD();
          rig.bSrc = PackReal(tt, Bd);
        }
        rig.bBuf.Put(rig.bSrc.data(), rig.bSrc.size());
      }
      if (cNan) {
        if (TypeIsCplx(tt)) {
          std::vector<std::complex<double>> Cc((size_t)rig.c_elems,
                                               std::complex<double>(std::nan(""), std::nan("")));
          rig.cSrc = PackCplx(tt, Cc);
        } else {
          std::vector<double> Cd((size_t)rig.c_elems, (tt == kST) ? (double)NanF() : NanD());
          rig.cSrc = PackReal(tt, Cd);
        }
        rig.cBuf.Put(rig.cSrc.data(), rig.cSrc.size());
      }
      // 标量字节（HOST 模式 alpha/beta = host 指针传值语义）。
      std::vector<char> aS, bS;
      if (TypeIsCplx(tt)) {
        std::vector<std::complex<double>> av(1, std::complex<double>(aRe, aIm)),
            bv(1, std::complex<double>(bRe, bIm));
        aS = PackCplx(tt, av);
        bS = PackCplx(tt, bv);
      } else {
        std::vector<double> av(1, aRe), bv(1, bRe);
        aS = PackReal(tt, av);
        bS = PackReal(tt, bv);
      }

      void* prod = ProdSym(SymName(tt, "geam").c_str());
      void* off = OffSym(SymName(tt, "geam").c_str());
      if (!prod || !off) { ++failures; continue; }

      const cublasStatus_t rc_p =
          CallGeam(tt, prod, h, 0, 0, m, n, aS.data(), DPc(rig.aBuf.ptr), lda, bS.data(),
                   DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> rawP((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(rawP.data(), rawP.size());
      ++prod_calls;
      rig.ResetC();  // cNan 时 cSrc 即 NaN 预填（ResetC 重传同一预填）。
      const cublasStatus_t rc_o =
          CallGeam(tt, off, h, 0, 0, m, n, aS.data(), DPc(rig.aBuf.ptr), lda, bS.data(),
                   DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> rawO((size_t)rig.c_elems * TypeElemSize(tt), 0);
      rig.cBuf.Get(rawO.data(), rawO.size());

      if (rc_p != rc_o) {
        ++failures;
        std::fprintf(stderr, "    [ab %s v%d] rc 不一致：产物=%d 官方=%d\n", TypeName(tt), v,
                     (int)rc_p, (int)rc_o);
        continue;
      }
      if (rc_p != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }

      // 值级断言（NaN 模式 + 语义特征）。
      const double rtol = TypeRtol(tt);
      if (TypeIsCplx(tt)) {
        const std::vector<std::complex<double>> gotP =
            ValidCplx(DecodeCplx(tt, rawP, rig.c_elems), m, n, ldc);
        const std::vector<std::complex<double>> gotO =
            ValidCplx(DecodeCplx(tt, rawO, rig.c_elems), m, n, ldc);
        const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
        const std::vector<std::complex<double>> srcB = DecodeCplx(tt, rig.bSrc, rig.b_elems);
        const std::complex<double> al(aRe, aIm), be(bRe, bIm);
        // 项缺席参照（gAB 探针钉死：α==0 → A 项缺席；β==0 → B 项缺席；双零 → 全零）
        // —— 与 GeamRefCplx（全量公式）独立，双互证。
        std::vector<std::complex<double>> refFull((size_t)n * ldc);
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < m; ++i) {
            const std::complex<double> tA = aZero ? std::complex<double>(0.0, 0.0)
                                                  : al * srcA[(size_t)i + (size_t)j * lda];
            const std::complex<double> tB = bZero ? std::complex<double>(0.0, 0.0)
                                                  : be * srcB[(size_t)i + (size_t)j * ldb];
            refFull[(size_t)i + (size_t)j * ldc] = tA + tB;
          }
        const std::vector<std::complex<double>> ref = ValidCplx(refFull, m, n, ldc);
        const int nanP = CountNanCplx(gotP), nanO = CountNanCplx(gotO);
        if (nanP != nanO) {
          ++failures;
          std::fprintf(stderr, "    [ab %s v%d] NaN 模式不一致：产物=%d 官方=%d\n", TypeName(tt),
                       v, nanP, nanO);
        }
        // NaN 槽跳过数值比较（RelErrCplx 已跳 NaN）—— 有限槽 vs 参照容差。
        const double eRef = RelErrCplx(gotP, ref);
        const double eOff = RelErrCplx(gotP, gotO);
        if (!(eRef <= rtol) && nanP < (int)gotP.size()) {
          ++failures;
          std::fprintf(stderr, "    [ab %s v%d vs ref] e=%.3e（nan=%d）\n", TypeName(tt), v, eRef,
                       nanP);
        }
        if (!(eOff <= rtol) && nanP < (int)gotP.size()) {
          ++failures;
          std::fprintf(stderr, "    [ab %s v%d vs off] e=%.3e（nan=%d）\n", TypeName(tt), v, eOff,
                       nanP);
        }
        // 特征断言：a0b0_cnan → 全 0（NaN 预填被覆盖）；anan/bnan → 全 NaN。
        if (v == 5) {
          bool allZero = true;
          for (const auto& g : gotP)
            if (!(g.real() == 0.0 && g.imag() == 0.0)) allZero = false;
          if (!allZero) {
            ++failures;
            std::fprintf(stderr, "    [ab %s v5] α0∧β0 应写 0（NaN 预填被覆盖）\n", TypeName(tt));
          }
        }
        if (v == 6 || v == 7) {
          if (nanP != (int)gotP.size()) {
            ++failures;
            std::fprintf(stderr, "    [ab %s v%d] α/β=NaN 应全 NaN（nan=%d/%d）\n", TypeName(tt),
                         v, nanP, (int)gotP.size());
          }
        }
        if (v == 3 || v == 4) {
          // A/B=NaN 但 α/β=0 短路 → 输出有限 = 另一项。
          if (nanP != 0) {
            ++failures;
            std::fprintf(stderr, "    [ab %s v%d] 0 短路应不读 NaN 矩阵（nan=%d）\n", TypeName(tt),
                         v, nanP);
          }
        }
      } else {
        const std::vector<double> gotP = ValidReal(DecodeReal(tt, rawP, rig.c_elems), m, n, ldc);
        const std::vector<double> gotO = ValidReal(DecodeReal(tt, rawO, rig.c_elems), m, n, ldc);
        const std::vector<double> srcA = DecodeReal(tt, rig.aSrc, rig.a_elems);
        const std::vector<double> srcB = DecodeReal(tt, rig.bSrc, rig.b_elems);
        // 项缺席参照（同复数分支 —— gAB 探针钉死语义）。
        std::vector<double> refFull((size_t)n * ldc, 0.0);
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < m; ++i) {
            const double tA = aZero ? 0.0 : aRe * srcA[(size_t)i + (size_t)j * lda];
            const double tB = bZero ? 0.0 : bRe * srcB[(size_t)i + (size_t)j * ldb];
            refFull[(size_t)i + (size_t)j * ldc] = tA + tB;
          }
        const std::vector<double> ref = ValidReal(refFull, m, n, ldc);
        const int nanP = CountNanReal(gotP), nanO = CountNanReal(gotO);
        if (nanP != nanO) {
          ++failures;
          std::fprintf(stderr, "    [ab %s v%d] NaN 模式不一致：产物=%d 官方=%d\n", TypeName(tt),
                       v, nanP, nanO);
        }
        const double eRef = RelErrReal(gotP, ref);
        const double eOff = RelErrReal(gotP, gotO);
        if (!(eRef <= rtol) && nanP < (int)gotP.size()) {
          ++failures;
          std::fprintf(stderr, "    [ab %s v%d vs ref] e=%.3e（nan=%d）\n", TypeName(tt), v, eRef,
                       nanP);
        }
        if (!(eOff <= rtol) && nanP < (int)gotP.size()) {
          ++failures;
          std::fprintf(stderr, "    [ab %s v%d vs off] e=%.3e（nan=%d）\n", TypeName(tt), v, eOff,
                       nanP);
        }
        if (v == 5) {
          bool allZero = true;
          for (double g : gotP) if (g != 0.0) allZero = false;
          if (!allZero) {
            ++failures;
            std::fprintf(stderr, "    [ab %s v5] α0∧β0 应写 0\n", TypeName(tt));
          }
        }
        if (v == 6 || v == 7) {
          if (nanP != (int)gotP.size()) {
            ++failures;
            std::fprintf(stderr, "    [ab %s v%d] α/β=NaN 应全 NaN\n", TypeName(tt), v);
          }
        }
        if (v == 3 || v == 4) {
          if (nanP != 0) {
            ++failures;
            std::fprintf(stderr, "    [ab %s v%d] 0 短路应不读 NaN 矩阵\n", TypeName(tt), v);
          }
        }
      }
    }
  }
  // 钩子 Δ：4T × 8 variant = 32 local（全部本地下 —— 状态机语义本地路径验证）。
  const DgmmGeamSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 32 || snap.geam != 32) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu geam=%llu（期望 32/32）\n", snap.local,
                 snap.geam);
  }
  (void)prod_calls;
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 4：geam DEVICE 指针模式 → 转发（hybrid 正常面）+ 恢复 HOST 后本地
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasDgmmGeamFamily, PointerModeDeviceForward) {
  DgmmGeamHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int m = 4, n = 3, lda = m + 1, ldb = m + 1, ldc = m + 1;
  for (int t = 0; t < 4; ++t) {
    const DgmmGeamTestType tt = static_cast<DgmmGeamTestType>(t);
    GeamRig rig;
    if (!rig.Setup(tt, 0, 0, m, n, lda, ldb, ldc, 500u + (uint64_t)t, 650u + (uint64_t)t)) {
      ++failures;
      continue;
    }
    // alpha/beta 设备缓冲（⚠ 禁 host-stack —— DEVICE 模式语义）。
    std::vector<char> aS, bS;
    if (TypeIsCplx(tt)) {
      std::vector<std::complex<double>> av(1, std::complex<double>(1.5, -0.5)),
          bv(1, std::complex<double>(-1.0, 2.0));
      aS = PackCplx(tt, av);
      bS = PackCplx(tt, bv);
    } else {
      std::vector<double> av(1, 1.5), bv(1, -0.5);
      aS = PackReal(tt, av);
      bS = PackReal(tt, bv);
    }
    DevBuf aSc, bSc;
    if (!aSc.Put(aS.data(), aS.size()) || !bSc.Put(bS.data(), bS.size())) {
      ++failures;
      continue;
    }
    void* prod = ProdSym(SymName(tt, "geam").c_str());
    void* off = OffSym(SymName(tt, "geam").c_str());
    if (!prod || !off) { ++failures; continue; }

    const DgmmGeamSnapshot before = SnapshotHooks(hooks);
    // DEVICE 模式：产物转发（pointer_mode +1、local 不动）。
    if (OffSetPointerMode()(h, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS) {
      ++failures;
      continue;
    }
    const cublasStatus_t rc_p =
        CallGeam(tt, prod, h, 0, 0, m, n, DPc(aSc.ptr), DPc(rig.aBuf.ptr), lda, DPc(bSc.ptr),
                 DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
    SyncDefault();
    std::vector<char> rawP((size_t)rig.c_elems * TypeElemSize(tt), 0);
    rig.cBuf.Get(rawP.data(), rawP.size());
    // 官方对照（同 DEVICE 模式同设备标量 —— 都是官方算的 → 逐位一致）。
    rig.ResetC();
    const cublasStatus_t rc_o =
        CallGeam(tt, off, h, 0, 0, m, n, DPc(aSc.ptr), DPc(rig.aBuf.ptr), lda, DPc(bSc.ptr),
                 DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
    SyncDefault();
    std::vector<char> rawO((size_t)rig.c_elems * TypeElemSize(tt), 0);
    rig.cBuf.Get(rawO.data(), rawO.size());
    // 恢复 HOST（⚠ 用完即恢复 + 官方对照放恢复后 —— SA-0129 坑#2）。
    OffSetPointerMode()(h, CUBLAS_POINTER_MODE_HOST);
    const DgmmGeamSnapshot afterDev = SnapshotHooks(hooks);
    if (rc_p != rc_o || rc_p != CUBLAS_STATUS_SUCCESS) {
      ++failures;
      std::fprintf(stderr, "    [ptrdev %s] rc 产物=%d 官方=%d\n", TypeName(tt), (int)rc_p,
                   (int)rc_o);
    }
    if (rawP != rawO) {
      ++failures;
      std::fprintf(stderr, "    [ptrdev %s] DEVICE 输出与官方不逐位\n", TypeName(tt));
    }
    if (afterDev.reject[kDgmmGeamRejectPointerMode] -
            before.reject[kDgmmGeamRejectPointerMode] !=
        1) {
      ++failures;
      std::fprintf(stderr, "    [ptrdev %s] pointer_mode 计数 Δ≠1\n", TypeName(tt));
    }
    if (afterDev.local != before.local) {
      ++failures;
      std::fprintf(stderr, "    [ptrdev %s] local 动了\n", TypeName(tt));
    }
    // 恢复 HOST 后本地上（host 标量）。
    rig.ResetC();
    const cublasStatus_t rc_h =
        CallGeam(tt, prod, h, 0, 0, m, n, aS.data(), DPc(rig.aBuf.ptr), lda, bS.data(),
                 DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
    SyncDefault();
    std::vector<char> rawHostP((size_t)rig.c_elems * TypeElemSize(tt), 0);
    rig.cBuf.Get(rawHostP.data(), rawHostP.size());
    const DgmmGeamSnapshot afterHost = SnapshotHooks(hooks);
    if (rc_h != CUBLAS_STATUS_SUCCESS) {
      ++failures;
      std::fprintf(stderr, "    [ptrdev %s] 恢复 HOST 后本地上 rc=%d\n", TypeName(tt), (int)rc_h);
    }
    if (afterHost.local != afterDev.local + 1) {
      ++failures;
      std::fprintf(stderr, "    [ptrdev %s] 恢复 HOST 后 local 未 +1\n", TypeName(tt));
    }
    // HOST 本地（产物）vs 官方（恢复后官方对照 —— 坑#2 顺序）。
    rig.ResetC();
    CallGeam(tt, off, h, 0, 0, m, n, aS.data(), DPc(rig.aBuf.ptr), lda, bS.data(),
             DPc(rig.bBuf.ptr), ldb, DPw(rig.cBuf.ptr), ldc);
    SyncDefault();
    std::vector<char> rawH((size_t)rig.c_elems * TypeElemSize(tt), 0);
    rig.cBuf.Get(rawH.data(), rawH.size());
    if (TypeIsCplx(tt)) {
      const std::vector<std::complex<double>> gotP =
          ValidCplx(DecodeCplx(tt, rawHostP, rig.c_elems), m, n, ldc);
      const std::vector<std::complex<double>> gotO =
          ValidCplx(DecodeCplx(tt, rawH, rig.c_elems), m, n, ldc);
      const double eOff = RelErrCplx(gotP, gotO);
      if (!(eOff <= TypeRtol(tt))) {
        ++failures;
        std::fprintf(stderr, "    [ptrdev %s HOST 本地 vs 官方] e=%.3e\n", TypeName(tt), eOff);
      }
    } else {
      const std::vector<double> gotP = ValidReal(DecodeReal(tt, rawHostP, rig.c_elems), m, n, ldc);
      const std::vector<double> gotO = ValidReal(DecodeReal(tt, rawH, rig.c_elems), m, n, ldc);
      const double eOff = RelErrReal(gotP, gotO);
      if (!(eOff <= TypeRtol(tt))) {
        ++failures;
        std::fprintf(stderr, "    [ptrdev %s HOST 本地 vs 官方] e=%.3e\n", TypeName(tt), eOff);
      }
    }
  }
  // 钩子总账：4 次 pointer_mode 拒绝 + 4 次本地（恢复 HOST 后）。
  const DgmmGeamSnapshot snap = SnapshotHooks(hooks);
  if (snap.reject[kDgmmGeamRejectPointerMode] != 4 || snap.local != 4 || snap.geam != 4) {
    ++failures;
    std::fprintf(stderr, "    [hooks] pointer_mode=%llu local=%llu geam=%llu（期望 4/4/4）\n",
                 snap.reject[kDgmmGeamRejectPointerMode], snap.local, snap.geam);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 5：退化路由（转发 + 计数 + rc 一致 + local 不动；S 代表 + Z 抽查）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasDgmmGeamFamily, ForwardDegenerateRouting) {
  DgmmGeamHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int m = 4, n = 3;
  const int lda = m + 1, ldb = m + 1, ldc = m + 1;

  // ── dgmm（S 代表）──
  {
    const DgmmGeamTestType tt = kST;
    DgmmRig rig;
    if (!rig.Setup(tt, m, n, lda, ldc, 900u, 950u)) { ++failures; }
    void* prod = ProdSym("cublasSdgmm");
    void* off = OffSym("cublasSdgmm");
    if (!prod || !off) { ++failures; }
    const void* A = DPc(rig.aBuf.ptr);
    const void* x = DPc(rig.xBuf.ptr);
    void* C = DPw(rig.cBuf.ptr);
    // mode 非法（2/7/-1）→ mode_invalid（官方 rc=7「param 1」）。
    RunRoute(hooks, "dgmm_mode2", kDgmmGeamRejectModeInvalid,
             [&] { return CallDgmm(tt, prod, h, 2, m, n, A, lda, x, 1, C, ldc); },
             [&] { return CallDgmm(tt, off, h, 2, m, n, A, lda, x, 1, C, ldc); }, &failures);
    RunRoute(hooks, "dgmm_mode7", kDgmmGeamRejectModeInvalid,
             [&] { return CallDgmm(tt, prod, h, 7, m, n, A, lda, x, 1, C, ldc); },
             [&] { return CallDgmm(tt, off, h, 7, m, n, A, lda, x, 1, C, ldc); }, &failures);
    RunRoute(hooks, "dgmm_modeneg", kDgmmGeamRejectModeInvalid,
             [&] { return CallDgmm(tt, prod, h, -1, m, n, A, lda, x, 1, C, ldc); },
             [&] { return CallDgmm(tt, off, h, -1, m, n, A, lda, x, 1, C, ldc); }, &failures);
    // m/n 负 → shape_nonpositive（rc=7）；m/n=0 → rc=0 no-op（C 不动）。
    RunRoute(hooks, "dgmm_mneg", kDgmmGeamRejectShapeNonPositive,
             [&] { return CallDgmm(tt, prod, h, 0, -1, n, A, lda, x, 1, C, ldc); },
             [&] { return CallDgmm(tt, off, h, 0, -1, n, A, lda, x, 1, C, ldc); }, &failures);
    RunRoute(hooks, "dgmm_nneg", kDgmmGeamRejectShapeNonPositive,
             [&] { return CallDgmm(tt, prod, h, 0, m, -1, A, lda, x, 1, C, ldc); },
             [&] { return CallDgmm(tt, off, h, 0, m, -1, A, lda, x, 1, C, ldc); }, &failures);
    RunRoute(hooks, "dgmm_m0", kDgmmGeamRejectShapeNonPositive,
             [&] { return CallDgmm(tt, prod, h, 0, 0, n, A, lda, x, 1, C, ldc); },
             [&] { return CallDgmm(tt, off, h, 0, 0, n, A, lda, x, 1, C, ldc); }, &failures);
    RunRoute(hooks, "dgmm_n0", kDgmmGeamRejectShapeNonPositive,
             [&] { return CallDgmm(tt, prod, h, 0, m, 0, A, lda, x, 1, C, ldc); },
             [&] { return CallDgmm(tt, off, h, 0, m, 0, A, lda, x, 1, C, ldc); }, &failures);
    // lda/ldc 太小 → leading_dim（rc=7「param 5/9」）。
    RunRoute(hooks, "dgmm_ldas", kDgmmGeamRejectLeadingDim,
             [&] { return CallDgmm(tt, prod, h, 0, m, n, A, 2, x, 1, C, ldc); },
             [&] { return CallDgmm(tt, off, h, 0, m, n, A, 2, x, 1, C, ldc); }, &failures);
    RunRoute(hooks, "dgmm_ldcs", kDgmmGeamRejectLeadingDim,
             [&] { return CallDgmm(tt, prod, h, 0, m, n, A, lda, x, 1, C, 2); },
             [&] { return CallDgmm(tt, off, h, 0, m, n, A, lda, x, 1, C, 2); }, &failures);
    // incx=0 → incx_invalid 转发（官方 x[0] 重复计算 —— rc=0）。
    RunRoute(hooks, "dgmm_incx0", kDgmmGeamRejectIncxInvalid,
             [&] { return CallDgmm(tt, prod, h, 0, m, n, A, lda, x, 0, C, ldc); },
             [&] { return CallDgmm(tt, off, h, 0, m, n, A, lda, x, 0, C, ldc); }, &failures);
    // NULL handle → null_handle（rc=1）。
    RunRoute(hooks, "dgmm_nullh", kDgmmGeamRejectNullHandle,
             [&] { return CallDgmm(tt, prod, nullptr, 0, m, n, A, lda, x, 1, C, ldc); },
             [&] { return CallDgmm(tt, off, nullptr, 0, m, n, A, lda, x, 1, C, ldc); }, &failures);
    // C==A 混叠（S 代表）→ aliasing 转发（官方 S/D 写 padding + 有效块正确 ——
    // 只断言 rc + 计数；**C/Z 官方崩溃排除** —— dalias 探针）。⚠ C 参数 = A 同指针。
    RunRoute(hooks, "dgmm_CeqA", kDgmmGeamRejectAliasing,
             [&] { return CallDgmm(tt, prod, h, 0, m, n, A, lda, x, 1, const_cast<void*>(A), ldc); },
             [&] { return CallDgmm(tt, off, h, 0, m, n, A, lda, x, 1, const_cast<void*>(A), ldc); },
             &failures);
  }

  // ── geam（S 代表全参数 + Z 抽查）──
  for (int zi = 0; zi < 2; ++zi) {
    const DgmmGeamTestType tt = (zi == 0) ? kST : kZT;
    const char* tn = TypeName(tt);
    GeamRig rig;
    if (!rig.Setup(tt, 0, 0, m, n, lda, ldb, ldc, 910u + (uint64_t)zi, 960u + (uint64_t)zi)) {
      ++failures;
    }
    const std::string base = std::string("cublas") + tn + "geam";
    void* prod = ProdSym(base.c_str());
    void* off = OffSym(base.c_str());
    if (!prod || !off) { ++failures; continue; }
    // 标量（host）。
    std::vector<char> aS, bS;
    if (TypeIsCplx(tt)) {
      std::vector<std::complex<double>> av(1, std::complex<double>(1.5, -0.5)),
          bv(1, std::complex<double>(-1.0, 2.0));
      aS = PackCplx(tt, av);
      bS = PackCplx(tt, bv);
    } else {
      std::vector<double> av(1, 1.5), bv(1, -0.5);
      aS = PackReal(tt, av);
      bS = PackReal(tt, bv);
    }
    const void* alpha = aS.data();
    const void* beta = bS.data();
    const void* A = DPc(rig.aBuf.ptr);
    const void* B = DPc(rig.bBuf.ptr);
    void* C = DPw(rig.cBuf.ptr);
    // trans 非法（7/3）→ trans_invalid（rc=7「param 1/2」）。
    RunRoute(hooks, (std::string("geam_ta7_") + tn).c_str(), kDgmmGeamRejectTransInvalid,
             [&] { return CallGeam(tt, prod, h, 7, 0, m, n, alpha, A, lda, beta, B, ldb, C, ldc); },
             [&] { return CallGeam(tt, off, h, 7, 0, m, n, alpha, A, lda, beta, B, ldb, C, ldc); },
             &failures);
    RunRoute(hooks, (std::string("geam_ta3_") + tn).c_str(), kDgmmGeamRejectTransInvalid,
             [&] { return CallGeam(tt, prod, h, 3, 0, m, n, alpha, A, lda, beta, B, ldb, C, ldc); },
             [&] { return CallGeam(tt, off, h, 3, 0, m, n, alpha, A, lda, beta, B, ldb, C, ldc); },
             &failures);
    RunRoute(hooks, (std::string("geam_tb7_") + tn).c_str(), kDgmmGeamRejectTransInvalid,
             [&] { return CallGeam(tt, prod, h, 0, 7, m, n, alpha, A, lda, beta, B, ldb, C, ldc); },
             [&] { return CallGeam(tt, off, h, 0, 7, m, n, alpha, A, lda, beta, B, ldb, C, ldc); },
             &failures);
    // shape。
    RunRoute(hooks, (std::string("geam_mneg_") + tn).c_str(), kDgmmGeamRejectShapeNonPositive,
             [&] { return CallGeam(tt, prod, h, 0, 0, -1, n, alpha, A, lda, beta, B, ldb, C, ldc); },
             [&] { return CallGeam(tt, off, h, 0, 0, -1, n, alpha, A, lda, beta, B, ldb, C, ldc); },
             &failures);
    RunRoute(hooks, (std::string("geam_m0_") + tn).c_str(), kDgmmGeamRejectShapeNonPositive,
             [&] { return CallGeam(tt, prod, h, 0, 0, 0, n, alpha, A, lda, beta, B, ldb, C, ldc); },
             [&] { return CallGeam(tt, off, h, 0, 0, 0, n, alpha, A, lda, beta, B, ldb, C, ldc); },
             &failures);
    // ld 太小（含 trans 相关最小：ta=1 时 lda≥n —— ldat）。
    RunRoute(hooks, (std::string("geam_ldas_") + tn).c_str(), kDgmmGeamRejectLeadingDim,
             [&] { return CallGeam(tt, prod, h, 0, 0, m, n, alpha, A, 2, beta, B, ldb, C, ldc); },
             [&] { return CallGeam(tt, off, h, 0, 0, m, n, alpha, A, 2, beta, B, ldb, C, ldc); },
             &failures);
    RunRoute(hooks, (std::string("geam_ldat_") + tn).c_str(), kDgmmGeamRejectLeadingDim,
             [&] { return CallGeam(tt, prod, h, 1, 0, m, n, alpha, A, 2, beta, B, ldb, C, ldc); },
             [&] { return CallGeam(tt, off, h, 1, 0, m, n, alpha, A, 2, beta, B, ldb, C, ldc); },
             &failures);
    RunRoute(hooks, (std::string("geam_ldcs_") + tn).c_str(), kDgmmGeamRejectLeadingDim,
             [&] { return CallGeam(tt, prod, h, 0, 0, m, n, alpha, A, lda, beta, B, ldb, C, 2); },
             [&] { return CallGeam(tt, off, h, 0, 0, m, n, alpha, A, lda, beta, B, ldb, C, 2); },
             &failures);
    // NULL handle / NULL alpha / NULL beta（官方干净 —— gnull/gnull2 探针）。
    RunRoute(hooks, (std::string("geam_nullh_") + tn).c_str(), kDgmmGeamRejectNullHandle,
             [&] { return CallGeam(tt, prod, nullptr, 0, 0, m, n, alpha, A, lda, beta, B, ldb, C, ldc); },
             [&] { return CallGeam(tt, off, nullptr, 0, 0, m, n, alpha, A, lda, beta, B, ldb, C, ldc); },
             &failures);
    RunRoute(hooks, (std::string("geam_nullalpha_") + tn).c_str(), kDgmmGeamRejectNullPointer,
             [&] { return CallGeam(tt, prod, h, 0, 0, m, n, nullptr, A, lda, beta, B, ldb, C, ldc); },
             [&] { return CallGeam(tt, off, h, 0, 0, m, n, nullptr, A, lda, beta, B, ldb, C, ldc); },
             &failures);
    RunRoute(hooks, (std::string("geam_nullbeta_") + tn).c_str(), kDgmmGeamRejectNullPointer,
             [&] { return CallGeam(tt, prod, h, 0, 0, m, n, alpha, A, lda, nullptr, B, ldb, C, ldc); },
             [&] { return CallGeam(tt, off, h, 0, 0, m, n, alpha, A, lda, nullptr, B, ldb, C, ldc); },
             &failures);
    // 混叠 catt（C==A, ta=1）→ aliasing 转发（官方 rc=7 静默拒 —— galias 探针）。
    // ⚠ C 参数 = A 同指针（ta=1 时 A 存储 n×m；官方先查混叠+trans → rc=7 不读）。
    RunRoute(hooks, (std::string("geam_catt_") + tn).c_str(), kDgmmGeamRejectAliasing,
             [&] { return CallGeam(tt, prod, h, 1, 0, m, n, alpha, A, lda, beta, B, ldb, const_cast<void*>(A), ldc); },
             [&] { return CallGeam(tt, off, h, 1, 0, m, n, alpha, A, lda, beta, B, ldb, const_cast<void*>(A), ldc); },
             &failures);
  }

  // ── geam C==A/B ∧ N/N → 本地（官方正确 + 内核同元素安全）──
  {
    const DgmmGeamTestType tt = kST;
    GeamRig rig;
    if (!rig.Setup(tt, 0, 0, m, n, lda, ldb, ldc, 920u, 970u)) { ++failures; }
    void* prod = ProdSym("cublasSgeam");
    void* off = OffSym("cublasSgeam");
    if (!prod || !off) { ++failures; }
    std::vector<double> av(1, 1.5), bv(1, -0.5);
    const std::vector<char> aS = PackReal(tt, av), bS = PackReal(tt, bv);
    const DgmmGeamSnapshot before = SnapshotHooks(hooks);
    // 产物：C==A 同缓冲（N/N → 本地）。
    const cublasStatus_t rc_p =
        CallGeam(tt, prod, h, 0, 0, m, n, aS.data(), DPc(rig.aBuf.ptr), lda, bS.data(),
                 DPc(rig.bBuf.ptr), ldb, DPw(rig.aBuf.ptr), ldc);
    SyncDefault();
    std::vector<char> rawP((size_t)rig.a_elems * TypeElemSize(tt), 0);
    rig.aBuf.Get(rawP.data(), rawP.size());
    const DgmmGeamSnapshot after = SnapshotHooks(hooks);
    if (rc_p != CUBLAS_STATUS_SUCCESS) {
      ++failures;
      std::fprintf(stderr, "    [geam_can_S] rc=%d\n", (int)rc_p);
    }
    if (after.local != before.local + 1 || after.geam != before.geam + 1) {
      ++failures;
      std::fprintf(stderr, "    [geam_can_S] local/geam 未 +1（本地路径）\n");
    }
    // 官方对照（独立 rig —— A 缓冲未被产物写坏）。
    GeamRig rig2;
    if (!rig2.Setup(tt, 0, 0, m, n, lda, ldb, ldc, 920u, 970u)) { ++failures; }
    CallGeam(tt, off, h, 0, 0, m, n, aS.data(), DPc(rig2.aBuf.ptr), lda, bS.data(),
             DPc(rig2.bBuf.ptr), ldb, DPw(rig2.aBuf.ptr), ldc);
    SyncDefault();
    std::vector<char> rawO((size_t)rig2.a_elems * TypeElemSize(tt), 0);
    rig2.aBuf.Get(rawO.data(), rawO.size());
    const std::vector<double> gotP = ValidReal(DecodeReal(tt, rawP, rig.a_elems), m, n, lda);
    const std::vector<double> gotO = ValidReal(DecodeReal(tt, rawO, rig2.a_elems), m, n, lda);
    const double eOff = RelErrReal(gotP, gotO);
    if (!(eOff <= TypeRtol(tt))) {
      ++failures;
      std::fprintf(stderr, "    [geam_can_S vs off] e=%.3e\n", eOff);
    }
  }

  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 6：binding 申报（16 符号 STB_GLOBAL + defined + 10 钩子）—— 仅需产物
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasDgmmGeamFamily, BindingAll16AreGlobal) {
  const std::string product = ProductPath();
  if (product.empty() || !opencuda::common::FileExists(product)) SKIP_TEST("找不到产物");
  int failures = 0;
  const char* suffixes[4] = {"dgmm", "dgmm_64", "geam", "geam_64"};
  for (int t = 0; t < 4; ++t) {
    const DgmmGeamTestType tt = static_cast<DgmmGeamTestType>(t);
    for (int s = 0; s < 4; ++s) {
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
  // 10 钩子存在。
  static const char* const kHooks[10] = {
      "opencuda_cublas_dgmmgeam_local_count",
      "opencuda_cublas_dgmmgeam_dgmm_local_count",
      "opencuda_cublas_dgmmgeam_geam_local_count",
      "opencuda_cublas_dgmmgeam_s_local_count",
      "opencuda_cublas_dgmmgeam_d_local_count",
      "opencuda_cublas_dgmmgeam_c_local_count",
      "opencuda_cublas_dgmmgeam_z_local_count",
      "opencuda_cublas_dgmmgeam_reject_count",
      "opencuda_cublas_dgmmgeam_reject_summary",
      "opencuda_cublas_dgmmgeam_admit_reset_stats",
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
// 用例 7：reset 全清零（含分操作计数）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasDgmmGeamFamily, ResetZeroesAllCounters) {
  DgmmGeamHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  // 制造计数（本地 1 + 拒绝 1）。
  const int m = 4, n = 3, lda = 5, ldc = 5;
  DgmmRig rig;
  if (!rig.Setup(kST, m, n, lda, ldc, 880u, 881u)) { OffDestroy()(h); SKIP_TEST("setup"); return; }
  void* prod = ProdSym("cublasSdgmm");
  CallDgmm(kST, prod, h, 0, m, n, DPc(rig.aBuf.ptr), lda, DPc(rig.xBuf.ptr), 1,
           DPw(rig.cBuf.ptr), ldc);
  SyncDefault();
  CallDgmm(kST, prod, h, 7, m, n, DPc(rig.aBuf.ptr), lda, DPc(rig.xBuf.ptr), 1,
           DPw(rig.cBuf.ptr), ldc);
  SyncDefault();
  hooks.reset();
  const DgmmGeamSnapshot snap = SnapshotHooks(hooks);
  int failures = 0;
  if (snap.local != 0 || snap.dgmm != 0 || snap.geam != 0 || snap.s != 0 || snap.d != 0 ||
      snap.c != 0 || snap.z != 0) {
    ++failures;
    std::fprintf(stderr, "    [reset] local/dgmm/geam/s/d/c/z 未清零\n");
  }
  for (int i = 0; i < kDgmmGeamReasonCount; ++i) {
    if (snap.reject[static_cast<size_t>(i)] != 0) {
      ++failures;
      std::fprintf(stderr, "    [reset] reject[%d] 未清零\n", i);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 8：枚举契约（12 条名字 + 顺序钉死 + 越界防御）—— 仅需产物钩子
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasDgmmGeamFamily, ReasonEnumLayoutIsStable) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  CountFn reject = (CountFn)ProdSym("opencuda_cublas_dgmmgeam_reject_count");
  ASSERT_TRUE(reject != nullptr);
  static const char* const kNames[kDgmmGeamReasonCount] = {
      "null_handle",      "null_pointer",     "mode_invalid",     "trans_invalid",
      "incx_invalid",     "shape_nonpositive", "leading_dim",     "dim_too_large",
      "pointer_mode",     "stream",           "aliasing",         "driver_launch"};
  // 名字直接对 stats 头（测试二进制与产物链接同一份 —— SA-0125 同款）。
  for (int i = 0; i < kDgmmGeamReasonCount; ++i) {
    EXPECT_STR_EQ(opencuda::cublas::DgmmGeamRejectReasonName(i), kNames[i]);
  }
  if (kDgmmGeamReasonCount != 12) {
    EXPECT_EQ(kDgmmGeamReasonCount, 12);
  }
  // 越界防御：reject_count(-1) / reject_count(kCount) 返回 0（不崩）。
  EXPECT_EQ(reject(-1), 0ull);
  EXPECT_EQ(reject(kDgmmGeamReasonCount), 0ull);
  // summary 形态：reset 后为空串（契约：clear 不重建；下一次 Note* 重建）。
  ResetFn reset = (ResetFn)ProdSym("opencuda_cublas_dgmmgeam_admit_reset_stats");
  ASSERT_TRUE(reset != nullptr);
  reset();
  const char* const summaryPtr =
      ((SummaryFn)ProdSym("opencuda_cublas_dgmmgeam_reject_summary"))();
  EXPECT_STR_EQ(summaryPtr, "");
}
