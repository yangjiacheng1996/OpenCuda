// OpenCuda · 单元测试 · tpsv packed + tbsv band 三角求解族（SA-0134）
//
// 任务：T-cublas-v1-l3-tpsvtbsv · SA-0134（阶段 3 批 10：{S,D,C,Z}tpsv{,_v2,_v2_64}
// + {S,D,C,Z}tbsv{,_v2,_v2_64} 24 符号）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   SA-0134 给 24 个 W 符号加强定义（本地 = 新内核 tpsv_tbsv_kernel.cu，单线程
//   顺序前代/回代 + packed/band 槽访问器；in-place 天然安全 → 无 scratch；固定序
//   → 跨运行逐位自洽）：
//   → 数值容差：tpsv/tbsv（4 类型 × uplo×trans×diag 代表组合 × {_v2, _v2_64} ×
//     n=1/k=0 边界 × 实数 trans=C）：产物 vs CPU 高精度参考（容差）+ 产物 vs 官方
//     （容差）+ 跨运行逐位自洽 + 钩子 Δ。
//     容差（htol_* 探针实测裕量 ≥70×）：fp32 输出（S/C）rtol=1e-5；fp64 输出（D/Z）
//     rtol=1e-10。（solver 族先例 SA-0124/0126/0133：tolerance.json 无本族条目，
//     探针标定值硬钉 —— 沿 trsv/trsm/bs 惯例。）
//   → **复数 trans=C = 共轭转置 A^H**（双解释对照：产物 vs 官方 + vs conj/noconj；
//     td_* 探针 e_conj~1e-7 vs e_noconj~0.1-0.7 —— cuBLAS ≠ BLAS 教科书）。
//   → 退化路由（探针实证官方健康 → 转发 + 计数 + rc 一致 + local 不动）：
//     n0（rc=0）/n_neg（rc=7）/uplo7+uploFull（rc=7）/trans7（rc=7）/diag7（rc=7）/
//     k_neg（rc=7）/lda_small（rc=7）/incx0（rc=7）/incx2（官方真 stride，本地拒绝
//     转发）/**overlap（官方不校验输出垃圾 —— 本地拒绝转发精确保持）**。
//   → NULL handle：rc=1 不崩（fail_* 探针 —— 与 trsv/trmv 同）。
//   → v1 legacy：char 语义 vs CPU 参考（**不调官方 v1** —— 沿 SA-0120 纪律；探针
//     实证 v1 tpsv/tbsv 不毒化，但单测仍用 CPU 参照保守）。
//   → binding：24 符号在产物 .dynsym 全部 STB_GLOBAL + defined（W→T 证明）。
//   → 计数行为：reset 全清零（两套钩子一次清）；13 条枚举名字 + 顺序钉死（含越界）。
//
// ── 排除出共享套件的路径（§9.2.1#3 + 红线 D；探针证据在 ~/sa0134/out/）────────
//   * NULL 数据指针（官方 rc=0 no-op）只断言 rc 一致 + 计数，不断言 x 值；
//   * 奇异/零对角的 **inf/nan 值断言**（官方 rc=0 + inf/nan —— 值比对无意义；本地
//     朴素除法自然复刻，路由由计数枚举契约承担 —— 诚实标注报告 §8）；
//   * incx≠1 的 stride 值断言（官方真 stride / 负值官方自有效果，本地拒绝转发 ——
//     只断言 rc + 计数）；
//   * overlap 的 x 值断言（官方输出垃圾 —— 只断言 rc 一致 + 计数）；
//   * pointer mode 面（无标量 → 无关；ptrmode_S 探针 DEVICE ≡ HOST 逐位 —— 沿
//     trsv 先例不进共享套件）。
//
// ── 硬规矩对照（§9.2.1 + 历批坑）──────────────────────────────────────────────
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁；
//   * BLAS 向量永远设备缓冲（坑#9/SA-0117 坑#4）；tpsv/tbsv 无标量 → 指针模式无关；
//   * 读回缓冲 ≤ 分配宽度（DevBuf::Get 拒绝超量 —— 坑#3）；
//   * **产物/官方装置各自独立 x 缓冲**（SA-0133 坑#5/#6；AP 只读可共享）；
//   * in-place：自洽重跑前**显式重传 b**（探针第一轮教训 —— xb 被解污染）；
//   * **测试用本批符号**（坑#4）；参考缓冲拷贝在 Gen 之后（坑#8）；
//   * dlsym name = 真符号名（坑#9/SA-0118 坑#8）；
//   * 函数指针 typedef 宏 `(*)args` 不带外层括号（SA-0119 坑#5）；
//   * **良态三角阵**（对角 ~U(1.5,2.5)，非对角 ~U(-0.2,0.2)）—— 求解是条件数放大
//     面，病态阵 κ·eps 假红（htol_* 探针同配方 → 裕量 ≥70×）。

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
#include "libcudart/cublas/cublas_tpsv_tbsv_stats.h"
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

constexpr int kTTReasonCount = opencuda::cublas::kTpsvTbsvRejectReasonCount;
using opencuda::cublas::kTpsvTbsvRejectNullHandle;
using opencuda::cublas::kTpsvTbsvRejectNullPointer;
using opencuda::cublas::kTpsvTbsvRejectUploInvalid;
using opencuda::cublas::kTpsvTbsvRejectTransInvalid;
using opencuda::cublas::kTpsvTbsvRejectDiagInvalid;
using opencuda::cublas::kTpsvTbsvRejectShapeNonPositive;
using opencuda::cublas::kTpsvTbsvRejectKNegative;
using opencuda::cublas::kTpsvTbsvRejectLeadingDim;
using opencuda::cublas::kTpsvTbsvRejectIncNotOne;
using opencuda::cublas::kTpsvTbsvRejectDimTooLarge;
using opencuda::cublas::kTpsvTbsvRejectOverlap;
using opencuda::cublas::kTpsvTbsvRejectStream;
using opencuda::cublas::kTpsvTbsvRejectDriverLaunch;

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

// ── 钩子 + 快照（两操作各自一套 —— 惯例申报见 cublas_tpsv_tbsv_stats.h）────────
using CountFn = unsigned long long (*)(int);
using TotalFn = unsigned long long (*)(void);
using ResetFn = void (*)(void);

struct TpsvTbsvHooks {
  CountFn tpsv_reject = nullptr;
  CountFn tbsv_reject = nullptr;
  TotalFn tpsv_local = nullptr;
  TotalFn tpsv_s = nullptr, tpsv_d = nullptr, tpsv_c = nullptr, tpsv_z = nullptr;
  TotalFn tbsv_local = nullptr;
  TotalFn tbsv_s = nullptr, tbsv_d = nullptr, tbsv_c = nullptr, tbsv_z = nullptr;
  ResetFn tpsv_reset = nullptr;
  ResetFn tbsv_reset = nullptr;
};
struct TpsvTbsvSnapshot {
  unsigned long long tpsv_local = 0;
  unsigned long long tpsv_s = 0, tpsv_d = 0, tpsv_c = 0, tpsv_z = 0;
  unsigned long long tbsv_local = 0;
  unsigned long long tbsv_s = 0, tbsv_d = 0, tbsv_c = 0, tbsv_z = 0;
  std::vector<unsigned long long> reject;
};

bool ResolveTpsvTbsvHooks(TpsvTbsvHooks* h, std::string* err) {
  h->tpsv_reject = (CountFn)ProdSym("opencuda_cublas_tpsv_reject_count");
  h->tbsv_reject = (CountFn)ProdSym("opencuda_cublas_tbsv_reject_count");
  h->tpsv_local = (TotalFn)ProdSym("opencuda_cublas_tpsv_local_count");
  h->tpsv_s = (TotalFn)ProdSym("opencuda_cublas_tpsv_s_local_count");
  h->tpsv_d = (TotalFn)ProdSym("opencuda_cublas_tpsv_d_local_count");
  h->tpsv_c = (TotalFn)ProdSym("opencuda_cublas_tpsv_c_local_count");
  h->tpsv_z = (TotalFn)ProdSym("opencuda_cublas_tpsv_z_local_count");
  h->tbsv_local = (TotalFn)ProdSym("opencuda_cublas_tbsv_local_count");
  h->tbsv_s = (TotalFn)ProdSym("opencuda_cublas_tbsv_s_local_count");
  h->tbsv_d = (TotalFn)ProdSym("opencuda_cublas_tbsv_d_local_count");
  h->tbsv_c = (TotalFn)ProdSym("opencuda_cublas_tbsv_c_local_count");
  h->tbsv_z = (TotalFn)ProdSym("opencuda_cublas_tbsv_z_local_count");
  h->tpsv_reset = (ResetFn)ProdSym("opencuda_cublas_tpsv_admit_reset_stats");
  h->tbsv_reset = (ResetFn)ProdSym("opencuda_cublas_tbsv_admit_reset_stats");
  if (!h->tpsv_reject || !h->tbsv_reject || !h->tpsv_local || !h->tpsv_s || !h->tpsv_d ||
      !h->tpsv_c || !h->tpsv_z || !h->tbsv_local || !h->tbsv_s || !h->tbsv_d || !h->tbsv_c ||
      !h->tbsv_z || !h->tpsv_reset || !h->tbsv_reset) {
    *err = "产物里缺少 tpsv/tbsv 族强定义或钩子";
    return false;
  }
  return true;
}

TpsvTbsvSnapshot SnapshotHooks(const TpsvTbsvHooks& h) {
  TpsvTbsvSnapshot snap;
  snap.tpsv_local = h.tpsv_local();
  snap.tpsv_s = h.tpsv_s();
  snap.tpsv_d = h.tpsv_d();
  snap.tpsv_c = h.tpsv_c();
  snap.tpsv_z = h.tpsv_z();
  snap.tbsv_local = h.tbsv_local();
  snap.tbsv_s = h.tbsv_s();
  snap.tbsv_d = h.tbsv_d();
  snap.tbsv_c = h.tbsv_c();
  snap.tbsv_z = h.tbsv_z();
  snap.reject.resize(static_cast<size_t>(kTTReasonCount), 0);
  for (int i = 0; i < kTTReasonCount; ++i) {
    snap.reject[static_cast<size_t>(i)] = h.tpsv_reject(i);
  }
  return snap;
}

// 场景 A/B 双验的 guard：产物 / 改名副本 / 上下文 / 钩子任一缺失 → SKIP（不 FAIL）。
bool GpuPrerequisites(TpsvTbsvHooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveTpsvTbsvHooks(h, err);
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
enum TpsvTbsvTestType { kST = 0, kDT = 1, kCT = 2, kZT = 3 };
inline int TypeElemSize(TpsvTbsvTestType t) {
  return (t == kST) ? 4 : (t == kDT) ? 8 : (t == kCT) ? 8 : 16;
}
inline bool TypeIsCplx(TpsvTbsvTestType t) { return t == kCT || t == kZT; }
// 容差（htol_* 探针实测裕量：S/C max~1.4e-7 / D/Z max~2.3e-16 → fp32 族 1e-5
// ≥70×；fp64 族 1e-10 »1000×）。
inline double TypeRtol(TpsvTbsvTestType t) { return (t == kDT || t == kZT) ? 1e-10 : 1e-5; }
inline const char* TypeName(TpsvTbsvTestType t) {
  return (t == kST) ? "S" : (t == kDT) ? "D" : (t == kCT) ? "C" : "Z";
}

// ── 存储布局（钉死结论 —— anchor 探针 + micro_kn5 三重验证）──────────────────────
// tpsv packed：L = 列主序下三角（列 j = rows j..n-1）；U = 列主序上三角（列 j =
// rows 0..j）。tbsv band：L = row i-j（对角 row 0）；U = row k-(j-i)（对角 row k）。
inline int TpsvSlot(int i, int j, int n, int uplo) {
  if (uplo == 0) {  // L
    if (i < j) return -1;
    return j * n - j * (j - 1) / 2 + (i - j);
  }
  if (i > j) return -1;  // U
  return i + j * (j + 1) / 2;
}
inline int TbsvSlot(int i, int j, int n, int k, int lda, int uplo) {
  if (uplo == 0) {  // L：row = i-j
    const int d = i - j;
    if (d < 0 || d > k) return -1;
    return d + j * lda;
  }
  const int d = j - i;  // U：row = k-(j-i)
  if (d < 0 || d > k) return -1;
  return (k - d) + j * lda;
}

// ── 良态三角生成（对角 ~U(1.5,2.5)，非对角 ~U(-0.2,0.2)；固定种子）───────────────
inline void GenTriRealD(int n, int uplo, uint64_t seed, std::vector<double>* A) {
  A->assign((size_t)n * n, 0.0);
  Rng rng(seed);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const bool in_tri = (uplo == 0) ? (i >= j) : (i <= j);
      if (!in_tri) continue;
      (*A)[(size_t)i + (size_t)j * n] =
          (i == j) ? rng.Uniform(1.5, 2.5) : rng.Uniform(-0.2, 0.2);
    }
}
inline void GenTriCplxD(int n, int uplo, uint64_t seed,
                        std::vector<std::complex<double>>* A) {
  A->assign((size_t)n * n, std::complex<double>(0.0, 0.0));
  Rng rng(seed);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const bool in_tri = (uplo == 0) ? (i >= j) : (i <= j);
      if (!in_tri) continue;
      (*A)[(size_t)i + (size_t)j * n] =
          (i == j) ? std::complex<double>(rng.Uniform(1.5, 2.5), 0.0)
                   : std::complex<double>(rng.Uniform(-0.2, 0.2), rng.Uniform(-0.2, 0.2));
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

// ── 完整三角 → 存储（packed / band）；diag=UNIT 或带外 padding 毒化 NaN ──────────
//   tpsv：槽全在三角内 —— UNIT 毒化 = 对角槽置 NaN（不读判据）。
//   tbsv：UNIT 毒化对角槽 + **带外 padding 行毒化 NaN**（不读 padding 判据 ——
//   输出含 nan = 官方读了 padding → 失败）。
inline std::vector<double> PackTpsvReal(const std::vector<double>& Afull, int n, int uplo,
                                        int diag) {
  std::vector<double> ap((size_t)n * (n + 1) / 2, 0.0);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const int s = TpsvSlot(i, j, n, uplo);
      if (s < 0) continue;
      ap[(size_t)s] = (diag == 1 && i == j) ? NanD() : Afull[(size_t)i + (size_t)j * n];
    }
  return ap;
}
inline std::vector<std::complex<double>> PackTpsvCplx(
    const std::vector<std::complex<double>>& Afull, int n, int uplo, int diag) {
  std::vector<std::complex<double>> ap((size_t)n * (n + 1) / 2);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const int s = TpsvSlot(i, j, n, uplo);
      if (s < 0) continue;
      ap[(size_t)s] = (diag == 1 && i == j) ? std::complex<double>(NanD(), NanD())
                                             : Afull[(size_t)i + (size_t)j * n];
    }
  return ap;
}
inline std::vector<double> PackTbsvReal(const std::vector<double>& Afull, int n, int k, int uplo,
                                        int lda, int diag) {
  std::vector<double> ap((size_t)n * lda, NanD());  // 全 NaN 起步 → 带外/padding 毒化
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const int s = TbsvSlot(i, j, n, k, lda, uplo);
      if (s < 0) continue;
      ap[(size_t)s] = (diag == 1 && i == j) ? NanD() : Afull[(size_t)i + (size_t)j * n];
    }
  return ap;
}
inline std::vector<std::complex<double>> PackTbsvCplx(const std::vector<std::complex<double>>& Afull,
                                                      int n, int k, int uplo, int lda, int diag) {
  std::vector<std::complex<double>> ap(
      (size_t)n * lda, std::complex<double>(NanD(), NanD()));
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const int s = TbsvSlot(i, j, n, k, lda, uplo);
      if (s < 0) continue;
      ap[(size_t)s] = (diag == 1 && i == j) ? std::complex<double>(NanD(), NanD())
                                             : Afull[(size_t)i + (size_t)j * n];
    }
  return ap;
}

// ── CPU 参考求解（fp64 累加；op(A)·x = b；槽访问由 TpsvSlot/TbsvSlot 注入）────────
inline bool IsForward(int uplo, int trans) {
  return (uplo == 0 && trans == 0) || (uplo == 1 && trans != 0);
}
inline std::vector<double> SolveRefReal(int n, int uplo, int trans, int diag,
                                        const std::vector<double>& ap,
                                        const std::vector<double>& b, bool tbsv, int k, int lda) {
  std::vector<double> x(n, 0.0);
  const bool fwd = IsForward(uplo, trans);
  auto elt = [&](int i, int j) -> double {
    const int r = (trans == 0) ? i : j;
    const int c = (trans == 0) ? j : i;
    const int s = tbsv ? TbsvSlot(r, c, n, k, lda, uplo) : TpsvSlot(r, c, n, uplo);
    return (s < 0) ? 0.0 : ap[(size_t)s];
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
    int n, int uplo, int trans, int diag, const std::vector<std::complex<double>>& ap,
    const std::vector<std::complex<double>>& b, bool tbsv, int k, int lda, int conj_mode) {
  std::vector<std::complex<double>> x(n);
  const bool fwd = IsForward(uplo, trans);
  auto elt = [&](int i, int j) -> std::complex<double> {
    const int r = (trans == 0) ? i : j;
    const int c = (trans == 0) ? j : i;
    const int s = tbsv ? TbsvSlot(r, c, n, k, lda, uplo) : TpsvSlot(r, c, n, uplo);
    std::complex<double> v = (s < 0) ? std::complex<double>(0.0, 0.0) : ap[(size_t)s];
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
#define TPTPSV_V2(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, const T*, T*, int);
TPTPSV_V2(StrpsvV2, float)
TPTPSV_V2(DtrpsvV2, double)
TPTPSV_V2(CtrpsvV2, cuComplex)
TPTPSV_V2(ZtrpsvV2, cuDoubleComplex)
#undef TPTPSV_V2
#define TPTPSV_64(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, const T*, T*, int64_t);
TPTPSV_64(Strpsv64, float)
TPTPSV_64(Dtrpsv64, double)
TPTPSV_64(Ctrpsv64, cuComplex)
TPTPSV_64(Ztrpsv64, cuDoubleComplex)
#undef TPTPSV_64
#define TPTBSV_V2(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int, int, const T*, int, T*, int);
TPTBSV_V2(StbsvV2, float)
TPTBSV_V2(DtbsvV2, double)
TPTBSV_V2(CtbsvV2, cuComplex)
TPTBSV_V2(ZtbsvV2, cuDoubleComplex)
#undef TPTBSV_V2
#define TPTBSV_64(name, T) \
  using name##Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const T*, int64_t, T*, int64_t);
TPTBSV_64(Stbsv64, float)
TPTBSV_64(Dtbsv64, double)
TPTBSV_64(Ctbsv64, cuComplex)
TPTBSV_64(Ztbsv64, cuDoubleComplex)
#undef TPTBSV_64
// v1（cublas.h：char 参数、无 handle、void 返回）。
using StrpsvV1Fn = void (*)(char, char, char, int, const float*, float*, int);
using DtrpsvV1Fn = void (*)(char, char, char, int, const double*, double*, int);
using CtrpsvV1Fn = void (*)(char, char, char, int, const cuComplex*, cuComplex*, int);
using ZtrpsvV1Fn = void (*)(char, char, char, int, const cuDoubleComplex*, cuDoubleComplex*, int);
using StbsvV1Fn = void (*)(char, char, char, int, int, const float*, int, float*, int);
using DtbsvV1Fn = void (*)(char, char, char, int, int, const double*, int, double*, int);
using CtbsvV1Fn = void (*)(char, char, char, int, int, const cuComplex*, int, cuComplex*, int);
using ZtbsvV1Fn = void (*)(char, char, char, int, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);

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
struct TTData {
  std::vector<char> bytes;
};
template <typename T>
TTData PackVec(const std::vector<T>& v) {
  const char* b = reinterpret_cast<const char*>(v.data());
  return TTData{std::vector<char>(b, b + v.size() * sizeof(T))};
}
inline TTData PackRealD(TpsvTbsvTestType t, const std::vector<double>& src) {
  if (t == kST) {
    std::vector<float> v(src.size());
    for (size_t i = 0; i < src.size(); ++i)
      v[i] = std::isnan(src[i]) ? NanF() : (float)src[i];
    return PackVec(v);
  }
  return PackVec(src);  // D：double 原样（NaN 保留）
}
inline TTData PackCplxD(TpsvTbsvTestType t, const std::vector<std::complex<double>>& src) {
  if (t == kCT) {
    std::vector<cuComplex> v(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
      cuComplex c;
      c.x = std::isnan(src[i].real()) ? NanF() : (float)src[i].real();
      c.y = std::isnan(src[i].imag()) ? NanF() : (float)src[i].imag();
      v[i] = c;
    }
    return PackVec(v);
  }
  std::vector<cuDoubleComplex> v(src.size());
  for (size_t i = 0; i < src.size(); ++i) {
    cuDoubleComplex z;
    z.x = src[i].real();
    z.y = src[i].imag();
    v[i] = z;
  }
  return PackVec(v);
}
inline void DecodeRealD(TpsvTbsvTestType t, const std::vector<char>& bytes, int n,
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
inline void DecodeCplxD(TpsvTbsvTestType t, const std::vector<char>& bytes, int n,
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
inline cublasStatus_t CallTpsv(TpsvTbsvTestType t, void* fn, cublasHandle_t h, int uplo, int trans,
                               int diag, int n, const void* AP, void* x, int incx, bool use64) {
  if (use64) {
    switch (t) {
      case kST:
        return ((Strpsv64Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const float*)AP,
                                (float*)x, incx);
      case kDT:
        return ((Dtrpsv64Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const double*)AP,
                                (double*)x, incx);
      case kCT:
        return ((Ctrpsv64Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const cuComplex*)AP,
                                (cuComplex*)x, incx);
      default:
        return ((Ztrpsv64Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n,
                                (const cuDoubleComplex*)AP, (cuDoubleComplex*)x, incx);
    }
  }
  switch (t) {
    case kST:
      return ((StrpsvV2Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const float*)AP,
                              (float*)x, incx);
    case kDT:
      return ((DtrpsvV2Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const double*)AP,
                              (double*)x, incx);
    case kCT:
      return ((CtrpsvV2Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, (const cuComplex*)AP,
                              (cuComplex*)x, incx);
    default:
      return ((ZtrpsvV2Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n,
                              (const cuDoubleComplex*)AP, (cuDoubleComplex*)x, incx);
  }
}
inline cublasStatus_t CallTbsv(TpsvTbsvTestType t, void* fn, cublasHandle_t h, int uplo, int trans,
                               int diag, int n, int k, const void* A, int lda, void* x, int incx,
                               bool use64) {
  if (use64) {
    switch (t) {
      case kST:
        return ((Stbsv64Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, k, (const float*)A,
                               lda, (float*)x, incx);
      case kDT:
        return ((Dtbsv64Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, k, (const double*)A,
                               lda, (double*)x, incx);
      case kCT:
        return ((Ctbsv64Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, k,
                               (const cuComplex*)A, lda, (cuComplex*)x, incx);
      default:
        return ((Ztbsv64Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, k,
                               (const cuDoubleComplex*)A, lda, (cuDoubleComplex*)x, incx);
    }
  }
  switch (t) {
    case kST:
      return ((StbsvV2Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, k, (const float*)A,
                             lda, (float*)x, incx);
    case kDT:
      return ((DtbsvV2Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, k, (const double*)A,
                             lda, (double*)x, incx);
    case kCT:
      return ((CtbsvV2Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, k, (const cuComplex*)A,
                             lda, (cuComplex*)x, incx);
    default:
      return ((ZtbsvV2Fn)fn)(h, UploOf(uplo), OpOf(trans), DiagOf(diag), n, k,
                             (const cuDoubleComplex*)A, lda, (cuDoubleComplex*)x, incx);
  }
}

std::string TpsvSymbolName(TpsvTbsvTestType t, bool use64) {
  return std::string("cublas") + TypeName(t) + (use64 ? "tpsv_v2_64" : "tpsv_v2");
}
std::string TbsvSymbolName(TpsvTbsvTestType t, bool use64) {
  return std::string("cublas") + TypeName(t) + (use64 ? "tbsv_v2_64" : "tbsv_v2");
}

// ── tpsv/tbsv 数值 runner（in-place：x 既读（b）既写（解）；返回产物调用次数 = 2）──
//   A：良态三角（对角 ~U(1.5,2.5)）；非三角 + UNIT 对角 + tbsv 带外 padding → NaN
//   毒化（未读判据）。产物 vs CPU 参考（容差）+ 产物 vs 官方（容差）+ 跨运行逐位
//   自洽。**产物/官方各自独立 x 缓冲**（SA-0133 坑#5/#6；AP 只读共享）。
int RunTpsvCase(cublasHandle_t h, TpsvTbsvTestType t, int uplo, int trans, int diag, int n,
                uint64_t seed, bool use64, int* failures) {
  const char* tag = use64 ? "tpsv64" : "tpsv";
  std::vector<double> A_r;
  std::vector<std::complex<double>> A_c;
  std::vector<double> b_r;
  std::vector<std::complex<double>> b_c;
  std::vector<char> ap_bytes, b_bytes;
  std::vector<double> ref_r;
  std::vector<std::complex<double>> ref_c;
  if (TypeIsCplx(t)) {
    GenTriCplxD(n, uplo, seed, &A_c);
    const auto ap = PackTpsvCplx(A_c, n, uplo, diag);
    GenRhsCplxD(n, seed + 7, &b_c);
    ref_c = SolveRefCplx(n, uplo, trans, diag, ap, b_c, false, 0, 0, 1);
    TTData pa = PackCplxD(t, ap), pb = PackCplxD(t, b_c);
    ap_bytes = pa.bytes;
    b_bytes = pb.bytes;
  } else {
    GenTriRealD(n, uplo, seed, &A_r);
    const auto ap = PackTpsvReal(A_r, n, uplo, diag);
    GenRhsD(n, seed + 7, &b_r);
    ref_r = SolveRefReal(n, uplo, trans, diag, ap, b_r, false, 0, 0);
    TTData pa = PackRealD(t, ap), pb = PackRealD(t, b_r);
    ap_bytes = pa.bytes;
    b_bytes = pb.bytes;
  }
  // 设备缓冲：AP 共享（只读）；x 产物/官方各自独立。
  DevBuf apb, xpb, xob;
  if (!apb.Put(ap_bytes.data(), ap_bytes.size()) || !xpb.Put(b_bytes.data(), b_bytes.size()) ||
      !xob.Put(b_bytes.data(), b_bytes.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 设备缓冲建败\n", tag, TypeName(t));
    return 0;
  }
  const std::string sname = TpsvSymbolName(t, use64);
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
      CallTpsv(t, prod_fn, h, uplo, trans, diag, n, DPc(apb.ptr), DPw(xpb.ptr), 1, use64);
  SyncDefault();
  std::vector<char> xback((size_t)n * es, 0);
  if (!xpb.Get(xback.data(), xback.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 产物读回失败\n", tag, TypeName(t));
    return 1;
  }
  const cublasStatus_t rc_o =
      CallTpsv(t, off_fn, h, uplo, trans, diag, n, DPc(apb.ptr), DPw(xob.ptr), 1, use64);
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
    // 跨运行逐位自洽（⚠ 重传 b —— in-place：xpb 已被解污染）。
    xpb.Upload(b_bytes.data(), b_bytes.size());
    CallTpsv(t, prod_fn, h, uplo, trans, diag, n, DPc(apb.ptr), DPw(xpb.ptr), 1, use64);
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
    CallTpsv(t, prod_fn, h, uplo, trans, diag, n, DPc(apb.ptr), DPw(xpb.ptr), 1, use64);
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

int RunTbsvCase(cublasHandle_t h, TpsvTbsvTestType t, int uplo, int trans, int diag, int n, int k,
                int lda, uint64_t seed, bool use64, int* failures) {
  const char* tag = use64 ? "tbsv64" : "tbsv";
  std::vector<double> A_r;
  std::vector<std::complex<double>> A_c;
  std::vector<double> b_r;
  std::vector<std::complex<double>> b_c;
  std::vector<char> ap_bytes, b_bytes;
  std::vector<double> ref_r;
  std::vector<std::complex<double>> ref_c;
  if (TypeIsCplx(t)) {
    GenTriCplxD(n, uplo, seed, &A_c);
    const auto ap = PackTbsvCplx(A_c, n, k, uplo, lda, diag);
    GenRhsCplxD(n, seed + 7, &b_c);
    ref_c = SolveRefCplx(n, uplo, trans, diag, ap, b_c, true, k, lda, 1);
    TTData pa = PackCplxD(t, ap), pb = PackCplxD(t, b_c);
    ap_bytes = pa.bytes;
    b_bytes = pb.bytes;
  } else {
    GenTriRealD(n, uplo, seed, &A_r);
    const auto ap = PackTbsvReal(A_r, n, k, uplo, lda, diag);
    GenRhsD(n, seed + 7, &b_r);
    ref_r = SolveRefReal(n, uplo, trans, diag, ap, b_r, true, k, lda);
    TTData pa = PackRealD(t, ap), pb = PackRealD(t, b_r);
    ap_bytes = pa.bytes;
    b_bytes = pb.bytes;
  }
  DevBuf apb, xpb, xob;
  if (!apb.Put(ap_bytes.data(), ap_bytes.size()) || !xpb.Put(b_bytes.data(), b_bytes.size()) ||
      !xob.Put(b_bytes.data(), b_bytes.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 设备缓冲建败\n", tag, TypeName(t));
    return 0;
  }
  const std::string sname = TbsvSymbolName(t, use64);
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
      CallTbsv(t, prod_fn, h, uplo, trans, diag, n, k, DPc(apb.ptr), lda, DPw(xpb.ptr), 1, use64);
  SyncDefault();
  std::vector<char> xback((size_t)n * es, 0);
  if (!xpb.Get(xback.data(), xback.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 产物读回失败\n", tag, TypeName(t));
    return 1;
  }
  const cublasStatus_t rc_o =
      CallTbsv(t, off_fn, h, uplo, trans, diag, n, k, DPc(apb.ptr), lda, DPw(xob.ptr), 1, use64);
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
      std::fprintf(stderr, "    [%s %s u%d t%d d%d k%d vs ref] rc=%d e=%.3e rtol=%.0e\n", tag,
                   TypeName(t), uplo, trans, diag, k, (int)rc_p, e_ref, rtol);
    }
    if (rc_o != CUBLAS_STATUS_SUCCESS || !(e_off <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s vs off] rc_o=%d e=%.3e\n", tag, TypeName(t), (int)rc_o,
                   e_off);
    }
    xpb.Upload(b_bytes.data(), b_bytes.size());
    CallTbsv(t, prod_fn, h, uplo, trans, diag, n, k, DPc(apb.ptr), lda, DPw(xpb.ptr), 1, use64);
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
      std::fprintf(stderr, "    [%s %s u%d t%d d%d k%d vs ref] rc=%d e=%.3e rtol=%.0e\n", tag,
                   TypeName(t), uplo, trans, diag, k, (int)rc_p, e_ref, rtol);
    }
    if (rc_o != CUBLAS_STATUS_SUCCESS || !(e_off <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s vs off] rc_o=%d e=%.3e\n", tag, TypeName(t), (int)rc_o,
                   e_off);
    }
    xpb.Upload(b_bytes.data(), b_bytes.size());
    CallTbsv(t, prod_fn, h, uplo, trans, diag, n, k, DPc(apb.ptr), lda, DPw(xpb.ptr), 1, use64);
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
  return 2;
}

// ── 退化路由小工具：产物/官方同输入 → rc 一致 + 指定原因计数 +1 + 两 local 不动 ────
void RunRouteTT(const TpsvTbsvHooks& hooks, const char* name, int reason,
                const std::function<cublasStatus_t()>& prod_call,
                const std::function<cublasStatus_t()>& off_call, int* failures) {
  const TpsvTbsvSnapshot before = SnapshotHooks(hooks);
  const cublasStatus_t rc_p = prod_call();
  const cublasStatus_t rc_o = off_call();
  const TpsvTbsvSnapshot after = SnapshotHooks(hooks);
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
  if (after.tpsv_local != before.tpsv_local || after.tbsv_local != before.tbsv_local) {
    ++*failures;
    std::fprintf(stderr, "    [route %s] local 动了（tpsv %llu→%llu / tbsv %llu→%llu）\n", name,
                 before.tpsv_local, after.tpsv_local, before.tbsv_local, after.tbsv_local);
  }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 用例 1：容差（4 类型 × uplo×trans×diag 代表组合 × _v2 + S _v2_64 + 边界）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTpsvTbsvFamily, Tolerance) {
  TpsvTbsvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.tpsv_reset();
  hooks.tbsv_reset();
  int failures = 0;

  const int n = 6, kk = 2, lda = kk + 1;
  uint64_t seed = 100;
  // ── tpsv ──
  // S：L/N/NON_UNIT + U/T/UNIT + L/T/NON_UNIT + U/N/UNIT + L/C/NON_UNIT（实数 C≡T）。
  RunTpsvCase(h, kST, 0, 0, 0, n, seed++, false, &failures);
  RunTpsvCase(h, kST, 1, 1, 1, n, seed++, false, &failures);
  RunTpsvCase(h, kST, 0, 1, 0, n, seed++, false, &failures);
  RunTpsvCase(h, kST, 1, 0, 1, n, seed++, false, &failures);
  RunTpsvCase(h, kST, 0, 2, 0, n, seed++, false, &failures);
  // D：L/N/NON_UNIT + U/T/UNIT。
  RunTpsvCase(h, kDT, 0, 0, 0, n, seed++, false, &failures);
  RunTpsvCase(h, kDT, 1, 1, 1, n, seed++, false, &failures);
  // C：L/N/NON_UNIT + U/T/UNIT + L/C/NON_UNIT（共轭转置）。
  RunTpsvCase(h, kCT, 0, 0, 0, n, seed++, false, &failures);
  RunTpsvCase(h, kCT, 1, 1, 1, n, seed++, false, &failures);
  RunTpsvCase(h, kCT, 0, 2, 0, n, seed++, false, &failures);
  // Z：L/N/NON_UNIT + U/C/UNIT。
  RunTpsvCase(h, kZT, 0, 0, 0, n, seed++, false, &failures);
  RunTpsvCase(h, kZT, 1, 2, 1, n, seed++, false, &failures);
  // S _v2_64：L/N/NON_UNIT。
  RunTpsvCase(h, kST, 0, 0, 0, n, seed++, true, &failures);
  // S n=1 边界。
  RunTpsvCase(h, kST, 0, 0, 0, 1, seed++, false, &failures);
  // ── tbsv（k=2, lda=3；带外 padding NaN 毒化由 Pack 内置）──
  RunTbsvCase(h, kST, 0, 0, 0, n, kk, lda, seed++, false, &failures);
  RunTbsvCase(h, kST, 1, 1, 1, n, kk, lda, seed++, false, &failures);
  RunTbsvCase(h, kST, 0, 1, 0, n, kk, lda, seed++, false, &failures);
  RunTbsvCase(h, kST, 1, 0, 1, n, kk, lda, seed++, false, &failures);
  RunTbsvCase(h, kST, 0, 2, 0, n, kk, lda, seed++, false, &failures);
  RunTbsvCase(h, kDT, 0, 0, 0, n, kk, lda, seed++, false, &failures);
  RunTbsvCase(h, kDT, 1, 1, 1, n, kk, lda, seed++, false, &failures);
  RunTbsvCase(h, kCT, 0, 0, 0, n, kk, lda, seed++, false, &failures);
  RunTbsvCase(h, kCT, 1, 1, 1, n, kk, lda, seed++, false, &failures);
  RunTbsvCase(h, kCT, 0, 2, 0, n, kk, lda, seed++, false, &failures);
  RunTbsvCase(h, kZT, 0, 0, 0, n, kk, lda, seed++, false, &failures);
  RunTbsvCase(h, kZT, 1, 2, 1, n, kk, lda, seed++, false, &failures);
  RunTbsvCase(h, kST, 0, 0, 0, n, kk, lda, seed++, true, &failures);
  // S k=0（纯对角）+ n=1 边界。
  RunTbsvCase(h, kST, 0, 0, 0, n, 0, 1, seed++, false, &failures);
  RunTbsvCase(h, kST, 0, 0, 0, 1, 0, 1, seed++, false, &failures);

  // 钩子 Δ：tpsv 14 case × 2 = 28（S 7 = 5 v2 + v2_64 + n1）；tbsv 15 case × 2 = 30
  // （S 8 = 5 v2 + v2_64 + k0 + n1）。分类型：S tpsv 14 / tbsv 16；D 4；C 6；Z 4。
  const TpsvTbsvSnapshot snap = SnapshotHooks(hooks);
  if (snap.tpsv_local != 28 || snap.tpsv_s != 14 || snap.tpsv_d != 4 || snap.tpsv_c != 6 ||
      snap.tpsv_z != 4) {
    ++failures;
    std::fprintf(stderr, "    [hooks tpsv] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 28/14/4/6/4）\n",
                 snap.tpsv_local, snap.tpsv_s, snap.tpsv_d, snap.tpsv_c, snap.tpsv_z);
  }
  if (snap.tbsv_local != 30 || snap.tbsv_s != 16 || snap.tbsv_d != 4 || snap.tbsv_c != 6 ||
      snap.tbsv_z != 4) {
    ++failures;
    std::fprintf(stderr, "    [hooks tbsv] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 30/16/4/6/4）\n",
                 snap.tbsv_local, snap.tbsv_s, snap.tbsv_d, snap.tbsv_c, snap.tbsv_z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 2：复数 trans=C = 共轭转置 A^H（双解释对照：产物 vs 官方 + vs conj/noconj）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTpsvTbsvFamily, TransCComplexIsConjugateTranspose) {
  TpsvTbsvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.tpsv_reset();
  hooks.tbsv_reset();
  int failures = 0;

  const int n = 6, kk = 2, lda = kk + 1;
  for (int t = 0; t < 2; ++t) {  // 0=C, 1=Z
    const TpsvTbsvTestType tt = (t == 0) ? kCT : kZT;
    for (int uplo = 0; uplo < 2; ++uplo) {
      for (int op = 0; op < 2; ++op) {  // 0=tpsv 1=tbsv
        const uint64_t seed = 500 + (uint64_t)t * 50 + (uint64_t)uplo * 10 + (uint64_t)op;
        std::vector<std::complex<double>> A, b;
        GenTriCplxD(n, uplo, seed, &A);
        GenRhsCplxD(n, seed + 3, &b);
        // 双解释参考：conj（共轭转置 A^H）vs noconj（仅转置）。
        std::vector<std::complex<double>> ref_conj, ref_noconj;
        std::vector<char> ap_bytes, b_bytes;
        if (op == 0) {
          const auto apv = PackTpsvCplx(A, n, uplo, 0);
          ref_conj = SolveRefCplx(n, uplo, 2, 0, apv, b, false, 0, 0, 1);
          ref_noconj = SolveRefCplx(n, uplo, 2, 0, apv, b, false, 0, 0, 0);
          TTData pa = PackCplxD(tt, apv), pb = PackCplxD(tt, b);
          ap_bytes = pa.bytes;
          b_bytes = pb.bytes;
        } else {
          const auto apv = PackTbsvCplx(A, n, kk, uplo, lda, 0);
          ref_conj = SolveRefCplx(n, uplo, 2, 0, apv, b, true, kk, lda, 1);
          ref_noconj = SolveRefCplx(n, uplo, 2, 0, apv, b, true, kk, lda, 0);
          TTData pa = PackCplxD(tt, apv), pb = PackCplxD(tt, b);
          ap_bytes = pa.bytes;
          b_bytes = pb.bytes;
        }
        DevBuf apb, xpb, xob;
        if (!apb.Put(ap_bytes.data(), ap_bytes.size()) ||
            !xpb.Put(b_bytes.data(), b_bytes.size()) ||
            !xob.Put(b_bytes.data(), b_bytes.size())) {
          ++failures;
          continue;
        }
        const std::string sname =
            (op == 0) ? TpsvSymbolName(tt, false) : TbsvSymbolName(tt, false);
        void* prod_fn = ProdSym(sname.c_str());
        void* off_fn = OffSym(sname.c_str());
        if (prod_fn == nullptr || off_fn == nullptr) { ++failures; continue; }
        if (op == 0) {
          CallTpsv(tt, prod_fn, h, uplo, 2, 0, n, DPc(apb.ptr), DPw(xpb.ptr), 1, false);
          SyncDefault();
          CallTpsv(tt, off_fn, h, uplo, 2, 0, n, DPc(apb.ptr), DPw(xob.ptr), 1, false);
          SyncDefault();
        } else {
          CallTbsv(tt, prod_fn, h, uplo, 2, 0, n, kk, DPc(apb.ptr), lda, DPw(xpb.ptr), 1, false);
          SyncDefault();
          CallTbsv(tt, off_fn, h, uplo, 2, 0, n, kk, DPc(apb.ptr), lda, DPw(xob.ptr), 1, false);
          SyncDefault();
        }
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
          std::fprintf(stderr, "    [transC %s op%d u%d] vs conj e=%.3e（rtol=%.0e）\n", TypeName(tt),
                       op, uplo, e_conj, rtol);
        }
        if (!(e_conj < e_noconj * 0.5)) {
          ++failures;
          std::fprintf(stderr, "    [transC %s op%d u%d] conj/noconj 未分离 e_conj=%.3e e_noconj=%.3e\n",
                       TypeName(tt), op, uplo, e_conj, e_noconj);
        }
        if (!(e_off <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [transC %s op%d u%d] vs off e=%.3e\n", TypeName(tt), op, uplo,
                       e_off);
        }
      }
    }
  }
  // 钩子 Δ：8 combo × 1 产物调用 = 8（tpsv C2+Z2=4；tbsv C2+Z2=4）。
  const TpsvTbsvSnapshot snap = SnapshotHooks(hooks);
  if (snap.tpsv_local != 4 || snap.tbsv_local != 4 || snap.tpsv_c != 2 || snap.tpsv_z != 2 ||
      snap.tbsv_c != 2 || snap.tbsv_z != 2) {
    ++failures;
    std::fprintf(stderr, "    [hooks] tpsv=%llu tbsv=%llu（期望 4/4）\n", snap.tpsv_local,
                 snap.tbsv_local);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 3：退化路由（探针实证官方健康 → 转发 + 计数 + rc 一致 + local 不动）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTpsvTbsvFamily, ForwardDegenerateRouting) {
  TpsvTbsvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  if (OffSym("cublasStpsv_v2") == nullptr || OffSym("cublasStbsv_v2") == nullptr)
    SKIP_TEST("官方 Stpsv_v2/Stbsv_v2 缺失");
  hooks.tpsv_reset();
  hooks.tbsv_reset();
  int failures = 0;

  const int n = 4, kk = 1, lda = kk + 1;
  // tpsv：packed 长 n(n+1)/2 = 10 元素；tbsv：n*lda = 8 元素。缓冲按最大维分配。
  std::vector<float> hA(16, 1.0f), hx(n + 8, 1.0f);
  DevBuf ab, xpb, xob;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(xpb.Put(hx.data(), hx.size() * 4));
  ASSERT_TRUE(xob.Put(hx.data(), hx.size() * 4));
  void* Sv = ProdSym("cublasStpsv_v2");
  void* Sv_off = OffSym("cublasStpsv_v2");
  void* Tv = ProdSym("cublasStbsv_v2");
  void* Tv_off = OffSym("cublasStbsv_v2");
  ASSERT_TRUE(Sv && Sv_off && Tv && Tv_off);
  const float* AP = (const float*)DPc(ab.ptr);
  float* XP = (float*)DPw(xpb.ptr);
  float* XO = (float*)DPw(xob.ptr);

  // ── tpsv 路由 ──
  // ① n=0（shape_nonpositive；官方 rc=0 no-op）。
  RunRouteTT(hooks, "tpsv_n0", kTpsvTbsvRejectShapeNonPositive,
             [&] { return ((StrpsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 0, AP, XP, 1); },
             [&] { return ((StrpsvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 0, AP, XO, 1); },
             &failures);
  // ② n=-1（shape_nonpositive；官方 rc=7 XERBLA p4）。
  RunRouteTT(hooks, "tpsv_nNeg", kTpsvTbsvRejectShapeNonPositive,
             [&] { return ((StrpsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, -1, AP, XP, 1); },
             [&] { return ((StrpsvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, -1, AP, XO, 1); },
             &failures);
  // ③ uplo=7（uplo_invalid；官方 rc=7 p1）。
  RunRouteTT(hooks, "tpsv_uplo7", kTpsvTbsvRejectUploInvalid,
             [&] { return ((StrpsvV2Fn)Sv)(h, (cublasFillMode_t)7, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, AP, XP, 1); },
             [&] { return ((StrpsvV2Fn)Sv_off)(h, (cublasFillMode_t)7, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, AP, XO, 1); },
             &failures);
  // ④ uplo=FULL=2（uplo_invalid；官方 rc=7 p1）。
  RunRouteTT(hooks, "tpsv_uploFull", kTpsvTbsvRejectUploInvalid,
             [&] { return ((StrpsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_FULL, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, AP, XP, 1); },
             [&] { return ((StrpsvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_FULL, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, AP, XO, 1); },
             &failures);
  // ⑤ trans=7（trans_invalid；官方 rc=7 p2）。
  RunRouteTT(hooks, "tpsv_trans7", kTpsvTbsvRejectTransInvalid,
             [&] { return ((StrpsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, (cublasOperation_t)7, CUBLAS_DIAG_NON_UNIT, n, AP, XP, 1); },
             [&] { return ((StrpsvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, (cublasOperation_t)7, CUBLAS_DIAG_NON_UNIT, n, AP, XO, 1); },
             &failures);
  // ⑥ diag=7（diag_invalid；官方 rc=7 p3；cuBLAS 无 'D'）。
  RunRouteTT(hooks, "tpsv_diag7", kTpsvTbsvRejectDiagInvalid,
             [&] { return ((StrpsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, (cublasDiagType_t)7, n, AP, XP, 1); },
             [&] { return ((StrpsvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, (cublasDiagType_t)7, n, AP, XO, 1); },
             &failures);
  // ⑦ incx=0（inc_not_one；官方 rc=7 p7）。
  RunRouteTT(hooks, "tpsv_incx0", kTpsvTbsvRejectIncNotOne,
             [&] { return ((StrpsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, AP, XP, 0); },
             [&] { return ((StrpsvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, AP, XO, 0); },
             &failures);
  // ⑧ incx=2（inc_not_one；官方 rc=0 真 stride —— 本地拒绝转发；只断言 rc + 计数）。
  RunRouteTT(hooks, "tpsv_incx2", kTpsvTbsvRejectIncNotOne,
             [&] { return ((StrpsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, AP, XP, 2); },
             [&] { return ((StrpsvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, AP, XO, 2); },
             &failures);
  // ⑨ overlap（AP 与 x **同指针**；官方不校验 rc=0 输出垃圾 —— 本地拒绝转发精确
  //    保持。两侧都写同一缓冲 → 只断言 rc 一致 + 计数，不断言值）。
  RunRouteTT(hooks, "tpsv_overlap", kTpsvTbsvRejectOverlap,
             [&] { return ((StrpsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, AP, (float*)DPc(ab.ptr), 1); },
             [&] { return ((StrpsvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, AP, (float*)DPc(ab.ptr), 1); },
             &failures);

  // ── tbsv 路由 ──
  // ⑩ n=0（shape_nonpositive）。
  RunRouteTT(hooks, "tbsv_n0", kTpsvTbsvRejectShapeNonPositive,
             [&] { return ((StbsvV2Fn)Tv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 0, kk, AP, lda, XP, 1); },
             [&] { return ((StbsvV2Fn)Tv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 0, kk, AP, lda, XO, 1); },
             &failures);
  // ⑪ n=-1（shape_nonpositive；官方 rc=7 p4）。
  RunRouteTT(hooks, "tbsv_nNeg", kTpsvTbsvRejectShapeNonPositive,
             [&] { return ((StbsvV2Fn)Tv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, -1, kk, AP, lda, XP, 1); },
             [&] { return ((StbsvV2Fn)Tv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, -1, kk, AP, lda, XO, 1); },
             &failures);
  // ⑫ uplo=7（uplo_invalid）。
  RunRouteTT(hooks, "tbsv_uplo7", kTpsvTbsvRejectUploInvalid,
             [&] { return ((StbsvV2Fn)Tv)(h, (cublasFillMode_t)7, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, kk, AP, lda, XP, 1); },
             [&] { return ((StbsvV2Fn)Tv_off)(h, (cublasFillMode_t)7, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, kk, AP, lda, XO, 1); },
             &failures);
  // ⑬ trans=7（trans_invalid）。
  RunRouteTT(hooks, "tbsv_trans7", kTpsvTbsvRejectTransInvalid,
             [&] { return ((StbsvV2Fn)Tv)(h, CUBLAS_FILL_MODE_LOWER, (cublasOperation_t)7, CUBLAS_DIAG_NON_UNIT, n, kk, AP, lda, XP, 1); },
             [&] { return ((StbsvV2Fn)Tv_off)(h, CUBLAS_FILL_MODE_LOWER, (cublasOperation_t)7, CUBLAS_DIAG_NON_UNIT, n, kk, AP, lda, XO, 1); },
             &failures);
  // ⑭ diag=7（diag_invalid）。
  RunRouteTT(hooks, "tbsv_diag7", kTpsvTbsvRejectDiagInvalid,
             [&] { return ((StbsvV2Fn)Tv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, (cublasDiagType_t)7, n, kk, AP, lda, XP, 1); },
             [&] { return ((StbsvV2Fn)Tv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, (cublasDiagType_t)7, n, kk, AP, lda, XO, 1); },
             &failures);
  // ⑮ k=-1（k_negative；官方 rc=7 p5）。
  RunRouteTT(hooks, "tbsv_kNeg", kTpsvTbsvRejectKNegative,
             [&] { return ((StbsvV2Fn)Tv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, -1, AP, lda, XP, 1); },
             [&] { return ((StbsvV2Fn)Tv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, -1, AP, lda, XO, 1); },
             &failures);
  // ⑯ lda=1 < k+1=2（leading_dim；官方 rc=7 p7）。
  RunRouteTT(hooks, "tbsv_ldaSmall", kTpsvTbsvRejectLeadingDim,
             [&] { return ((StbsvV2Fn)Tv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, kk, AP, 1, XP, 1); },
             [&] { return ((StbsvV2Fn)Tv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, kk, AP, 1, XO, 1); },
             &failures);
  // ⑰ incx=0（inc_not_one；官方 rc=7 p9 —— tbsv 的 incx 是 p9，转发后官方打印）。
  RunRouteTT(hooks, "tbsv_incx0", kTpsvTbsvRejectIncNotOne,
             [&] { return ((StbsvV2Fn)Tv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, kk, AP, lda, XP, 0); },
             [&] { return ((StbsvV2Fn)Tv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, kk, AP, lda, XO, 0); },
             &failures);
  // ⑱ incx=2（inc_not_one；官方 rc=0 真 stride）。
  RunRouteTT(hooks, "tbsv_incx2", kTpsvTbsvRejectIncNotOne,
             [&] { return ((StbsvV2Fn)Tv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, kk, AP, lda, XP, 2); },
             [&] { return ((StbsvV2Fn)Tv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, kk, AP, lda, XO, 2); },
             &failures);
  // ⑲ overlap（A 与 x **同指针**；官方不校验 —— 本地拒绝转发）。
  RunRouteTT(hooks, "tbsv_overlap", kTpsvTbsvRejectOverlap,
             [&] { return ((StbsvV2Fn)Tv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, kk, AP, lda, (float*)DPc(ab.ptr), 1); },
             [&] { return ((StbsvV2Fn)Tv_off)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, kk, AP, lda, (float*)DPc(ab.ptr), 1); },
             &failures);

  // ⚠ NULL 数据指针（官方 rc=0 no-op）**不进共享套件的值断言**（沿 SA-0117/0120
  //   纪律）；null_pointer 准入路由由探针 + 计数枚举契约承担（诚实标注报告 §8）。
  // 钩子 Δ：local 全不动；uplo×3 + trans×2 + diag×2 + shape×4 + k×1 + lda×1 +
  // inc×4 + overlap×2 = 19。
  const TpsvTbsvSnapshot snap = SnapshotHooks(hooks);
  if (snap.tpsv_local != 0 || snap.tbsv_local != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local tpsv=%llu tbsv=%llu（期望 0/0 —— 全部转发）\n",
                 snap.tpsv_local, snap.tbsv_local);
  }
  const unsigned long long expect_reject[kTTReasonCount] = {
      0,  // null_handle（用例 4 单独）
      0,  // null_pointer（探针承担）
      3,  // uplo_invalid（tpsv×2 + tbsv×1）
      2,  // trans_invalid
      2,  // diag_invalid
      4,  // shape_nonpositive（tpsv×2 + tbsv×2）
      1,  // k_negative
      1,  // leading_dim
      4,  // inc_not_one（tpsv×2 + tbsv×2）
      0,  // dim_too_large（_64 超位面由探针承担）
      2,  // overlap（tpsv×1 + tbsv×1）
      0,  // stream
      0,  // driver_launch
  };
  for (int i = 0; i < kTTReasonCount; ++i) {
    if (snap.reject[static_cast<size_t>(i)] != expect_reject[i]) {
      ++failures;
      std::fprintf(stderr, "    [hooks] reject[%s]=%llu（期望 %llu）\n",
                   opencuda::cublas::TpsvTbsvRejectReasonName(i),
                   snap.reject[static_cast<size_t>(i)], expect_reject[i]);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 4：NULL handle（rc=1 不崩 —— 探针；与 trsv/trmv 同）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTpsvTbsvFamily, NullHandleForward) {
  TpsvTbsvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.tpsv_reset();
  hooks.tbsv_reset();
  int failures = 0;

  const int n = 3, kk = 1, lda = 2;
  std::vector<float> hA(16, 1.0f), hx(n + 4, 1.0f);
  DevBuf ab, xpb, xob;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(xpb.Put(hx.data(), hx.size() * 4));
  ASSERT_TRUE(xob.Put(hx.data(), hx.size() * 4));
  void* Sv = ProdSym("cublasStpsv_v2");
  void* Sv_off = OffSym("cublasStpsv_v2");
  void* Tv = ProdSym("cublasStbsv_v2");
  void* Tv_off = OffSym("cublasStbsv_v2");
  ASSERT_TRUE(Sv && Sv_off && Tv && Tv_off);

  RunRouteTT(hooks, "tpsv_nullhandle", kTpsvTbsvRejectNullHandle,
             [&] { return ((StrpsvV2Fn)Sv)(nullptr, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, (const float*)DPc(ab.ptr), (float*)DPw(xpb.ptr), 1); },
             [&] { return ((StrpsvV2Fn)Sv_off)(nullptr, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, (const float*)DPc(ab.ptr), (float*)DPw(xob.ptr), 1); },
             &failures);
  RunRouteTT(hooks, "tbsv_nullhandle", kTpsvTbsvRejectNullHandle,
             [&] { return ((StbsvV2Fn)Tv)(nullptr, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, kk, (const float*)DPc(ab.ptr), lda, (float*)DPw(xpb.ptr), 1); },
             [&] { return ((StbsvV2Fn)Tv_off)(nullptr, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, kk, (const float*)DPc(ab.ptr), lda, (float*)DPw(xob.ptr), 1); },
             &failures);
  const TpsvTbsvSnapshot snap = SnapshotHooks(hooks);
  if (snap.tpsv_local != 0 || snap.tbsv_local != 0 ||
      snap.reject[kTpsvTbsvRejectNullHandle] != 2) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu/%llu null_handle=%llu（期望 0/0/2）\n",
                 snap.tpsv_local, snap.tbsv_local, snap.reject[kTpsvTbsvRejectNullHandle]);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 5：v1 legacy vs CPU 参考（不调官方 v1 —— 沿 SA-0120 纪律；8 符号）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTpsvTbsvFamily, V1CpuRef) {
  TpsvTbsvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  hooks.tpsv_reset();
  hooks.tbsv_reset();
  int failures = 0;

  const int n = 5, kk = 2, lda = kk + 1;
  // S tpsv('l','n','n') 下三角前代。
  {
    std::vector<double> A, b;
    GenTriRealD(n, 0, 7000, &A);
    GenRhsD(n, 7001, &b);
    const auto ap = PackTpsvReal(A, n, 0, 0);
    auto ref = SolveRefReal(n, 0, 0, 0, ap, b, false, 0, 0);
    TTData pa = PackRealD(kST, ap), pb = PackRealD(kST, b);
    DevBuf ab, xb;
    ASSERT_TRUE(ab.Put(pa.bytes.data(), pa.bytes.size()));
    ASSERT_TRUE(xb.Put(pb.bytes.data(), pb.bytes.size()));
    void* fn = ProdSym("cublasStpsv");
    ASSERT_TRUE(fn != nullptr);
    ((StrpsvV1Fn)fn)('l', 'n', 'n', n, (const float*)DPc(ab.ptr), (float*)DPw(xb.ptr), 1);
    SyncDefault();
    std::vector<char> xback((size_t)n * 4, 0);
    ASSERT_TRUE(xb.Get(xback.data(), xback.size()));
    std::vector<double> got;
    DecodeRealD(kST, xback, n, &got);
    const double e = RelErrReal(got, ref);
    if (!(e <= 1e-5)) { ++failures; std::fprintf(stderr, "    [v1 S tpsv] e=%.3e\n", e); }
  }
  // D tbsv('u','t','n') 上三角回代 k=2。
  {
    std::vector<double> A, b;
    GenTriRealD(n, 1, 7100, &A);
    GenRhsD(n, 7101, &b);
    const auto ap = PackTbsvReal(A, n, kk, 1, lda, 0);
    auto ref = SolveRefReal(n, 1, 1, 0, ap, b, true, kk, lda);
    TTData pa = PackRealD(kDT, ap), pb = PackRealD(kDT, b);
    DevBuf ab, xb;
    ASSERT_TRUE(ab.Put(pa.bytes.data(), pa.bytes.size()));
    ASSERT_TRUE(xb.Put(pb.bytes.data(), pb.bytes.size()));
    void* fn = ProdSym("cublasDtbsv");
    ASSERT_TRUE(fn != nullptr);
    ((DtbsvV1Fn)fn)('u', 't', 'n', n, kk, (const double*)DPc(ab.ptr), lda, (double*)DPw(xb.ptr), 1);
    SyncDefault();
    std::vector<char> xback((size_t)n * 8, 0);
    ASSERT_TRUE(xb.Get(xback.data(), xback.size()));
    std::vector<double> got;
    DecodeRealD(kDT, xback, n, &got);
    const double e = RelErrReal(got, ref);
    if (!(e <= 1e-10)) { ++failures; std::fprintf(stderr, "    [v1 D tbsv] e=%.3e\n", e); }
  }
  // C tpsv('l','n','n') 下三角前代（复数）。
  {
    std::vector<std::complex<double>> A, b;
    GenTriCplxD(n, 0, 7200, &A);
    GenRhsCplxD(n, 7201, &b);
    const auto ap = PackTpsvCplx(A, n, 0, 0);
    auto ref = SolveRefCplx(n, 0, 0, 0, ap, b, false, 0, 0, 1);
    TTData pa = PackCplxD(kCT, ap), pb = PackCplxD(kCT, b);
    DevBuf ab, xb;
    ASSERT_TRUE(ab.Put(pa.bytes.data(), pa.bytes.size()));
    ASSERT_TRUE(xb.Put(pb.bytes.data(), pb.bytes.size()));
    void* fn = ProdSym("cublasCtpsv");
    ASSERT_TRUE(fn != nullptr);
    ((CtrpsvV1Fn)fn)('l', 'n', 'n', n, (const cuComplex*)DPc(ab.ptr), (cuComplex*)DPw(xb.ptr), 1);
    SyncDefault();
    std::vector<char> xback((size_t)n * 8, 0);
    ASSERT_TRUE(xb.Get(xback.data(), xback.size()));
    std::vector<std::complex<double>> got;
    DecodeCplxD(kCT, xback, n, &got);
    const double e = RelErrCplx(got, ref);
    if (!(e <= 1e-5)) { ++failures; std::fprintf(stderr, "    [v1 C tpsv] e=%.3e\n", e); }
  }
  // Z tbsv('u','c','n') 上三角共轭转置 k=2（复数 trans=C）。
  {
    std::vector<std::complex<double>> A, b;
    GenTriCplxD(n, 1, 7300, &A);
    GenRhsCplxD(n, 7301, &b);
    const auto ap = PackTbsvCplx(A, n, kk, 1, lda, 0);
    auto ref = SolveRefCplx(n, 1, 2, 0, ap, b, true, kk, lda, 1);
    TTData pa = PackCplxD(kZT, ap), pb = PackCplxD(kZT, b);
    DevBuf ab, xb;
    ASSERT_TRUE(ab.Put(pa.bytes.data(), pa.bytes.size()));
    ASSERT_TRUE(xb.Put(pb.bytes.data(), pb.bytes.size()));
    void* fn = ProdSym("cublasZtbsv");
    ASSERT_TRUE(fn != nullptr);
    ((ZtbsvV1Fn)fn)('u', 'c', 'n', n, kk, (const cuDoubleComplex*)DPc(ab.ptr), lda,
                    (cuDoubleComplex*)DPw(xb.ptr), 1);
    SyncDefault();
    std::vector<char> xback((size_t)n * 16, 0);
    ASSERT_TRUE(xb.Get(xback.data(), xback.size()));
    std::vector<std::complex<double>> got;
    DecodeCplxD(kZT, xback, n, &got);
    const double e = RelErrCplx(got, ref);
    if (!(e <= 1e-10)) { ++failures; std::fprintf(stderr, "    [v1 Z tbsv] e=%.3e\n", e); }
  }
  // 钩子 Δ：4 次 local（tpsv s/c + tbsv d/z 各 1）。
  const TpsvTbsvSnapshot snap = SnapshotHooks(hooks);
  if (snap.tpsv_local != 2 || snap.tbsv_local != 2 || snap.tpsv_s != 1 || snap.tpsv_c != 1 ||
      snap.tbsv_d != 1 || snap.tbsv_z != 1) {
    ++failures;
    std::fprintf(stderr, "    [hooks] tpsv=%llu tbsv=%llu（期望 2/2）\n", snap.tpsv_local,
                 snap.tbsv_local);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 6：binding（24 符号在产物 .dynsym 全部 STB_GLOBAL + defined —— W→T 证明）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTpsvTbsvFamily, BindingAll24AreGlobal) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  const std::string path = ProductPath();
  static const char* const kNames[24] = {
      "cublasStpsv", "cublasStpsv_v2", "cublasStpsv_v2_64",
      "cublasDtpsv", "cublasDtpsv_v2", "cublasDtpsv_v2_64",
      "cublasCtpsv", "cublasCtpsv_v2", "cublasCtpsv_v2_64",
      "cublasZtpsv", "cublasZtpsv_v2", "cublasZtpsv_v2_64",
      "cublasStbsv", "cublasStbsv_v2", "cublasStbsv_v2_64",
      "cublasDtbsv", "cublasDtbsv_v2", "cublasDtbsv_v2_64",
      "cublasCtbsv", "cublasCtbsv_v2", "cublasCtbsv_v2_64",
      "cublasZtbsv", "cublasZtbsv_v2", "cublasZtbsv_v2_64",
  };
  int global_defined = 0;
  for (const char* name : kNames) {
    const auto info = QueryDynamicSymbol(path, name);
    if (info.binding == SymbolBinding::kGlobal && info.defined) ++global_defined;
  }
  EXPECT_EQ(global_defined, 24);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 7：reset 全清零（两套钩子一次清 —— 共享计数体惯例）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTpsvTbsvFamily, ResetZeroesAllCounters) {
  TpsvTbsvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.tpsv_reset();
  hooks.tbsv_reset();
  int failures = 0;

  // 制造计数：1 次 tpsv local（S 合法）+ 1 次 tbsv 拒绝（n=0）。
  const int n = 3;
  std::vector<float> hA(16, 1.0f), hx(n + 4, 1.0f);
  DevBuf ab, xb;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(xb.Put(hx.data(), hx.size() * 4));
  void* Sv = ProdSym("cublasStpsv_v2");
  void* Tv = ProdSym("cublasStbsv_v2");
  ASSERT_TRUE(Sv && Tv);
  ((StrpsvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n,
                   (const float*)DPc(ab.ptr), (float*)DPw(xb.ptr), 1);
  SyncDefault();
  ((StbsvV2Fn)Tv)(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 0, 1,
                  (const float*)DPc(ab.ptr), 2, (float*)DPw(xb.ptr), 1);
  SyncDefault();
  TpsvTbsvSnapshot snap = SnapshotHooks(hooks);
  if (snap.tpsv_local != 1 || snap.tpsv_s != 1 ||
      snap.reject[kTpsvTbsvRejectShapeNonPositive] != 1) {
    ++failures;
    std::fprintf(stderr, "    [reset 前] tpsv_local=%llu s=%llu shape=%llu（期望 1/1/1）\n",
                 snap.tpsv_local, snap.tpsv_s, snap.reject[kTpsvTbsvRejectShapeNonPositive]);
  }

  hooks.tpsv_reset();
  snap = SnapshotHooks(hooks);
  bool all_zero = (snap.tpsv_local == 0 && snap.tpsv_s == 0 && snap.tpsv_d == 0 &&
                   snap.tpsv_c == 0 && snap.tpsv_z == 0 && snap.tbsv_local == 0);
  for (int i = 0; i < kTTReasonCount; ++i) {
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
// 用例 8：枚举契约（13 条名字 + 顺序钉死；越界防御）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTpsvTbsvFamily, ReasonEnumLayoutIsStable) {
  TpsvTbsvHooks hooks;
  std::string err;
  if (!ResolveTpsvTbsvHooks(&hooks, &err)) SKIP_TEST(err);
  static const char* const kExpect[kTTReasonCount] = {
      "null_handle",
      "null_pointer",
      "uplo_invalid",
      "trans_invalid",
      "diag_invalid",
      "shape_nonpositive",
      "k_negative",
      "leading_dim",
      "inc_not_one",
      "dim_too_large",
      "overlap",
      "stream",
      "driver_launch",
  };
  int failures = 0;
  for (int i = 0; i < kTTReasonCount; ++i) {
    if (std::strcmp(opencuda::cublas::TpsvTbsvRejectReasonName(i), kExpect[i]) != 0) {
      ++failures;
      std::fprintf(stderr, "    [enum] #%d = %s（期望 %s）\n", i,
                   opencuda::cublas::TpsvTbsvRejectReasonName(i), kExpect[i]);
    }
  }
  if (hooks.tpsv_reject(-1) != 0 || hooks.tpsv_reject(kTTReasonCount) != 0 ||
      hooks.tbsv_reject(-1) != 0 || hooks.tbsv_reject(kTTReasonCount) != 0) {
    ++failures;
    std::fprintf(stderr, "    [enum] 越界计数非 0\n");
  }
  EXPECT_EQ(failures, 0);
}
