// OpenCuda · 单元测试 · syrk/syr2k/syrkx/Ex 对称 rank-k/rank-2k update 族（SA-0129）
//
// 任务：T-cublas-v1-l3-syrksyr2k · SA-0129（阶段 3 批 5：(S|D|C|Z)syrk{,_v2,_v2_64} 12 +
// (S|D|C|Z)syrkx{,_64} 8 + CsyrkEx{,_64}/Csyrk3mEx{,_64} 4 + (S|D|C|Z)syr2k{,_v2,_v2_64} 12
// = 36 符号 W→T）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   SA-0129 给 36 个 W 符号加强定义（本地 = 新内核 syrk_kernel.cu；一输出元素一线程
//   grid-stride；**只写 uplo 三角**；固定序 → 跨运行逐位自洽）：
//   → 数值容差：syrk/syr2k/syrkx（4 类型 × trans{N,T,C} × uplo{L,U} × {v2, _v2_64 逐位}）：
//     产物 vs CPU 高精度参考（容差）+ 产物 vs 官方（容差）+ 跨运行逐位自洽 + 钩子 Δ。
//     容差（探针实测裕量 tol_* S ≤9.0e-8 / C ≤1.15e-7 / D ≤3.0e-16 / Z ≤3.4e-16）：
//     fp32 输出（S/C）rtol=1e-5（≥87×）；fp64 输出（D/Z）rtol=1e-10（»1e5×）。
//   → **三角写入判别（本族核心语义之一）**：C 另一三角 = 777 哨兵（非对称输入）→
//     产物 vs 官方 vs CPU「另一三角不动」参考必须命中，mirror/zero 参考必须不命中
//     （判别力断言 —— 把「只写 uplo 三角、另一三角不读不写不动」钉进共享套件；
//     sem/tri 探针值级钉死的套件内复核 —— **双独立互证纪律**）。
//   → **无共轭判别（trans=C ≡ trans=T）**：产物 trans=C vs trans=T 逐位一致 +
//     复数 trans=C vs Hermitian 参考（conjT=1）必须不命中（判别力 —— cuBLAS ≠
//     BLAS 教科书；tc 探针 + sem 假设网格钉死的套件内复核 —— **双独立互证**）。
//   → **alpha/beta 状态机（ab 探针 17 子案例 ×4 类型钉死 —— ⚠ 实数/复数不同）**：
//     α0β0 → 更新三角 := 0（写零不读 C —— C=NaN → 0）；β=0（α≠0）→ 不读 C
//     （C=NaN → 有限 = α·prod）；**实数 β=NaN → β 项=0**（C=7 → α·prod）；
//     **复数 β=NaN → 朴素 NaN 传播**（C=7 → NaN）；α=0∧β=2 → β·C（读 C）；
//     α=inf/β=inf 角点朴素 IEEE。**显式结构体 + 输出特征直接判定（禁名字解析 ——
//     SA-0128 坑#1 纪律；本用例 = 状态机结论的「单测侧」独立实现 —— 双独立互证）**。
//   → **DEVICE 指针模式 → 转发（hybrid 正常面）**：pointer_mode 计数 +1 + local
//     不动 + rc 一致；恢复 HOST 后本地上 again。（ptrmode 探针官方 DEVICE 与 HOST
//     逐位一致 ×12 —— 转发语义安全。）
//   → 退化路由（探针实证官方健康 → 转发 + 计数 + rc 一致 + local 不动）：
//     n0/k0/nneg/kneg/uplofull/uplo7/trans7/ldaNsma/ldaTsma/ldaRok/ldcsma/ldbsma/
//     nullhandle/nullalpha/nullbeta/nullC/nullCb0 + 混叠 C==B / C==A（官方静默损坏
//     → 转发忠实，产物输出 == 官方输出逐位〔都是官方算的〕）。
//     **排除**：nullA/nullB（官方 rc=0 + 异步 fault 700 污染上下文 —— §9.2.1#3 +
//     LU/QR 坑#4；隔离探针 deg_* 覆盖）。
//   → **Ex 路由**：(C_32F,C_32F) → 本地（≡ Csyrk_v2 逐位 + 钩子 Δ + 容差）；
//     (C_8I,C_32F) → 转发 + ex_type 计数（hybrid —— 布局已钉死但 observed=0 不
//     本地化，SA-0116 先例）；(R_32F,C_32F)/(C_32F,R_32F) → 转发（官方 rc=15
//     NOT_SUPPORTED —— rc 一致）；3mEx (C_32F,C_32F) → 本地 vs 官方 3m 容差
//     （rtol=1e-5 —— 探针实测 Karatsuba 差 ~1e-7）；Ex_64 ≡ Ex 逐位。
//   → v1 legacy（仅 syrk/syr2k 8 个）：char 语义 vs CPU 参考（**值不调官方 v1** ——
//     沿 SA-0120 纪律；探针实证 v1 不毒化 poison_clean=1 ×24）；大小写（'L'/'N'）
//     同语义；非法 char → 转发官方 XERBLA no-op（探针实证健康 C 不变）→ 断言
//     C 不变 + 计数。
//   → binding：36 符号在产物 .dynsym 全部 STB_GLOBAL + defined（W→T 证明）+ 12 钩子。
//   → 计数行为：reset 全清零（含分操作计数）；12 条枚举名字 + 顺序钉死（含越界防御）。
//
// ── 排除出共享套件的路径（§9.2.1#3 + 红线 D；探针证据在 ~/sa0129/out/）────────
//   * NULL A/B：官方 rc=0 + **异步 fault(700)**（deg_*_nullA/nullB sync=700）——
//     污染上下文 → 后续测试假败。隔离探针覆盖 + 代码评审（null_pointer 准入路径）。
//   * α/β 特殊值的 **inf/nan 组成断言**（只断言 NaN-ness + rc，不比 payload 字节 ——
//     trsm alphaspec 先例；ab 探针另证 NaN payload 字节可不同）。
//   * 混叠的 **值断言**（官方静默损坏 relscale 0.24~2.1 —— 转发后产物 == 官方，
//     只断言 rc + 计数 + 逐位一致〔都是官方算的〕）。
//   * Ex (C_8I, C_32F) 的**值断言**（转发路径 —— 产物 == 官方逐位；布局钉死证据
//     在探针 ex_c8i，不进共享套件）。
//
// ── 硬规矩对照（§9.2.1 + SA-0118~0128 坑）──────────────────────────────────────
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁；
//   * BLAS 向量永远设备缓冲（坑#9/SA-0117 坑#4）；alpha/beta HOST 模式 → host 标量
//     （传值语义）；DEVICE 用例 alpha/beta 设备缓冲（禁 host-stack 标量 —— 任务书红线）；
//   * 读回缓冲 ≤ 分配宽度（DevBuf::Get 拒绝超量 —— 坑#3）；
//   * **测试用本批符号**（坑#4：trsm/gemm/symmhemm 是别人家的 T）；
//   * 参考缓冲拷贝在 Gen 之后（坑#8）；dlsym name = 真符号名（坑#9）；
//   * 函数指针 typedef 宏 `(*)args` 不带外层括号（SA-0119 坑#5）；
//   * **良态输入**（值域收紧 + 小 n —— 病态阵 κ·eps 放大会假红；syrk 的 A 是矩形
//     非对称阵 —— 「对角占优」不适用，良态性由值域 + 小 k 保证，报告如实标注）；
//   * **参照 C 按 n*ldc 分配**（前导维 ldc —— SA-0125 坑#3 同款）；
//   * **异步 API 测试模板：launch → sync → 读回/析构**（LU/QR 坑#5）；
//   * **枚举直传不钳制**（SA-0126 坑#2：UploOf/TransOf 直接 cast —— 钳制会让非法值
//     变合法 → 路由断言假败）；
//   * **NaN 比较用字节/值级 ==**（SA-0128 坑#3：浮点 != 对 NaN 恒真 → 哨兵判定
//     必须字节级 memcmp 或值级 ==）；
//   * **子案例值显式结构体**（SA-0128 坑#1：名字解析 bug → 结论证伪；本文件 ab
//     用例全部显式 Set + 输出特征判定）；
//   * **alpha/beta 标量按存储类型打包**（SA-0129 探针首跑教训：HostT double/
//     complex<double> 指针直传会被按存储类型误读 —— 测试侧同样经 PackScalar）。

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
#include "libcudart/cublas/cublas_syrk_stats.h"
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

constexpr int kSyrkReasonCount = opencuda::cublas::kSyrkRejectReasonCount;
using opencuda::cublas::kSyrkRejectNullHandle;
using opencuda::cublas::kSyrkRejectNullPointer;
using opencuda::cublas::kSyrkRejectUploInvalid;
using opencuda::cublas::kSyrkRejectTransInvalid;
using opencuda::cublas::kSyrkRejectShapeNonPositive;
using opencuda::cublas::kSyrkRejectLeadingDim;
using opencuda::cublas::kSyrkRejectDimTooLarge;
using opencuda::cublas::kSyrkRejectPointerMode;
using opencuda::cublas::kSyrkRejectStream;
using opencuda::cublas::kSyrkRejectAliasing;
using opencuda::cublas::kSyrkRejectExType;
using opencuda::cublas::kSyrkRejectDriverLaunch;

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

// ── 钩子 + 快照（14 个：local + s/d/c/z + syrk/syr2k/syrkx/ex + reject + summary + reset）──
using CountFn = unsigned long long (*)(int);
using TotalFn = unsigned long long (*)(void);
using ResetFn = void (*)(void);
using SummaryFn = const char* (*)(void);

struct SyrkHooks {
  CountFn reject = nullptr;
  SummaryFn summary = nullptr;
  TotalFn local = nullptr;
  TotalFn s = nullptr, d = nullptr, c = nullptr, z = nullptr;
  TotalFn syrk = nullptr, syr2k = nullptr, syrkx = nullptr, ex = nullptr;
  ResetFn reset = nullptr;
};
struct SyrkSnapshot {
  unsigned long long local = 0;
  unsigned long long s = 0, d = 0, c = 0, z = 0;
  unsigned long long syrk = 0, syr2k = 0, syrkx = 0, ex = 0;
  std::vector<unsigned long long> reject;
};

bool ResolveSyrkHooks(SyrkHooks* h, std::string* err) {
  h->reject = (CountFn)ProdSym("opencuda_cublas_syrk_reject_count");
  h->summary = (SummaryFn)ProdSym("opencuda_cublas_syrk_reject_summary");
  h->local = (TotalFn)ProdSym("opencuda_cublas_syrk_local_count");
  h->s = (TotalFn)ProdSym("opencuda_cublas_syrk_s_local_count");
  h->d = (TotalFn)ProdSym("opencuda_cublas_syrk_d_local_count");
  h->c = (TotalFn)ProdSym("opencuda_cublas_syrk_c_local_count");
  h->z = (TotalFn)ProdSym("opencuda_cublas_syrk_z_local_count");
  h->syrk = (TotalFn)ProdSym("opencuda_cublas_syrk_syrk_local_count");
  h->syr2k = (TotalFn)ProdSym("opencuda_cublas_syrk_syr2k_local_count");
  h->syrkx = (TotalFn)ProdSym("opencuda_cublas_syrk_syrkx_local_count");
  h->ex = (TotalFn)ProdSym("opencuda_cublas_syrk_ex_local_count");
  h->reset = (ResetFn)ProdSym("opencuda_cublas_syrk_admit_reset_stats");
  if (!h->reject || !h->summary || !h->local || !h->s || !h->d || !h->c || !h->z ||
      !h->syrk || !h->syr2k || !h->syrkx || !h->ex || !h->reset) {
    *err = "产物里缺少 syrk 族强定义或钩子";
    return false;
  }
  return true;
}

SyrkSnapshot SnapshotHooks(const SyrkHooks& h) {
  SyrkSnapshot snap;
  snap.local = h.local();
  snap.s = h.s();
  snap.d = h.d();
  snap.c = h.c();
  snap.z = h.z();
  snap.syrk = h.syrk();
  snap.syr2k = h.syr2k();
  snap.syrkx = h.syrkx();
  snap.ex = h.ex();
  snap.reject.resize(static_cast<size_t>(kSyrkReasonCount), 0);
  for (int i = 0; i < kSyrkReasonCount; ++i) {
    snap.reject[static_cast<size_t>(i)] = h.reject(i);
  }
  return snap;
}

// 场景 A/B 双验的 guard：产物 / 改名副本 / 上下文 / 钩子任一缺失 → SKIP（不 FAIL）。
bool GpuPrerequisites(SyrkHooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveSyrkHooks(h, err);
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
enum SyrkTestType { kST = 0, kDT = 1, kCT = 2, kZT = 3 };
inline int TypeElemSize(SyrkTestType t) {
  return (t == kST) ? 4 : (t == kDT) ? 8 : (t == kCT) ? 8 : 16;
}
inline bool TypeIsCplx(SyrkTestType t) { return t == kCT || t == kZT; }
// 容差（探针实测裕量 tol_* S ≤9.0e-8 / C ≤1.15e-7 / D ≤3.0e-16 / Z ≤3.4e-16 →
// fp32 族 1e-5 ≥87×；fp64 族 1e-10 »1e5×；3mEx 路径 Karatsuba 差 ~1e-7 同档覆盖）。
inline double TypeRtol(SyrkTestType t) { return (t == kDT || t == kZT) ? 1e-10 : 1e-5; }
inline const char* TypeName(SyrkTestType t) {
  return (t == kST) ? "S" : (t == kDT) ? "D" : (t == kCT) ? "C" : "Z";
}
inline int TypeFam(SyrkTestType t) {
  return t == kST ? opencuda::cublas::kSyrkTS
       : t == kDT ? opencuda::cublas::kSyrkTD
       : t == kCT ? opencuda::cublas::kSyrkTC
                  : opencuda::cublas::kSyrkTZ;
}

// ── 输入生成（syrk 族 A/B 是矩形 n×k / k×n —— 非对称阵；良态值域 + 小 n）──────────
// trans=N：A 逻辑 n×k 存 lda×k（slot = i + l*lda）；trans=T/C：A 逻辑 op n×k = Aᵀ
// 存 lda×n（slot = l + i*lda）。other_fill：C 另一三角判别值。
inline void GenOpReal(SyrkTestType t, int trans, int n, int k, int lda, uint64_t seed,
                      double lo, double hi, std::vector<double>* X) {
  const int rows = (trans == 0) ? n : k;
  const int cols = (trans == 0) ? k : n;
  X->assign((size_t)lda * cols, 0.0);
  Rng rng(seed);
  for (int c = 0; c < cols; ++c)
    for (int r = 0; r < rows; ++r)
      (*X)[(size_t)r + (size_t)c * lda] = rng.Uniform(lo, hi);
}
inline void GenOpCplx(SyrkTestType t, int trans, int n, int k, int lda, uint64_t seed,
                      std::vector<std::complex<double>>* X) {
  const int rows = (trans == 0) ? n : k;
  const int cols = (trans == 0) ? k : n;
  X->assign((size_t)lda * cols, std::complex<double>(0.0, 0.0));
  Rng rng(seed);
  for (int c = 0; c < cols; ++c)
    for (int r = 0; r < rows; ++r)
      (*X)[(size_t)r + (size_t)c * lda] = std::complex<double>(rng.Uniform(-1.0, 1.0),
                                                               rng.Uniform(-1.0, 1.0));
}
inline bool SkInTri(int uplo, int i, int j) { return (uplo == 0) ? (i >= j) : (i <= j); }
inline void GenCReal(int n, int ldc, int uplo, double other_fill, uint64_t seed,
                     std::vector<double>* C) {
  C->assign((size_t)n * ldc, other_fill);
  Rng rng(seed);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      if (SkInTri(uplo, i, j)) (*C)[(size_t)i + (size_t)j * ldc] = rng.Uniform(-1.0, 1.0);
}
inline void GenCCplx(int n, int ldc, int uplo, std::complex<double> other_fill, uint64_t seed,
                     std::vector<std::complex<double>>* C) {
  C->assign((size_t)n * ldc, other_fill);
  Rng rng(seed);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      if (SkInTri(uplo, i, j))
        (*C)[(size_t)i + (size_t)j * ldc] =
            std::complex<double>(rng.Uniform(-1.0, 1.0), rng.Uniform(-1.0, 1.0));
}

// ── 存储打包/解码（host double/complex<double> ↔ 设备字节）───────────────────────
inline std::vector<char> PackReal(SyrkTestType t, const std::vector<double>& v) {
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
inline std::vector<double> DecodeReal(SyrkTestType t, const std::vector<char>& b, size_t count) {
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
inline std::vector<char> PackCplx(SyrkTestType t, const std::vector<std::complex<double>>& v) {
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
inline std::vector<std::complex<double>> DecodeCplx(SyrkTestType t, const std::vector<char>& b,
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

// 标量打包（⚠ 存储类型 —— SA-0129 探针首跑教训：HostT 指针直传会被误读）。
inline std::vector<char> PackScalarReal(SyrkTestType t, double v) {
  return PackReal(t, std::vector<double>{v});
}
inline std::vector<char> PackScalarCplx(SyrkTestType t, std::complex<double> v) {
  return PackCplx(t, std::vector<std::complex<double>>{v});
}

// ── CPU 参考（语义已钉死 —— 无假设参数；fp64 累加；**无共轭**）────────────────────
// op：0=syrk 1=syr2k（双项）2=syrkx（单项 AB）。trans：0=N 1=T（C 已归一）。
// 只计算 uplo 三角有意义（另一三角不动 —— 参考给全矩阵但比较方只取三角）。
inline std::vector<double> SkRefReal(int op, int trans, int n, int k, int lda, int ldb, int ldc,
                                     double alpha, double beta, bool beta_present,
                                     const std::vector<double>& A,
                                     const std::vector<double>& B, const std::vector<double>& C) {
  std::vector<double> out((size_t)n * ldc, 0.0);
  auto opx = [&](const std::vector<double>& X, int ld, int i, int l) -> double {
    if (trans == 0) return X[(size_t)i + (size_t)l * ld];
    return X[(size_t)l + (size_t)i * ld];
  };
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      double sum = 0.0;
      if (op == 0) {
        for (int l = 0; l < k; ++l) sum += opx(A, lda, i, l) * opx(A, lda, j, l);
      } else if (op == 1) {
        for (int l = 0; l < k; ++l) {
          sum += opx(A, lda, i, l) * opx(B, ldb, j, l);
          sum += opx(B, ldb, i, l) * opx(A, lda, j, l);
        }
      } else {
        for (int l = 0; l < k; ++l) sum += opx(A, lda, i, l) * opx(B, ldb, j, l);
      }
      out[(size_t)i + (size_t)j * ldc] =
          alpha * sum + (beta_present ? beta * C[(size_t)i + (size_t)j * ldc] : 0.0);
    }
  return out;
}
inline std::vector<std::complex<double>> SkRefCplx(
    int op, int trans, int n, int k, int lda, int ldb, int ldc,
    const std::complex<double>& alpha, const std::complex<double>& beta, bool beta_present,
    const std::vector<std::complex<double>>& A, const std::vector<std::complex<double>>& B,
    const std::vector<std::complex<double>>& C) {
  std::vector<std::complex<double>> out((size_t)n * ldc);
  auto opx = [&](const std::vector<std::complex<double>>& X, int ld, int i, int l)
      -> std::complex<double> {
    if (trans == 0) return X[(size_t)i + (size_t)l * ld];
    return X[(size_t)l + (size_t)i * ld];  // ⚠ 无共轭（trans=C ≡ T 钉死）
  };
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      std::complex<double> sum(0.0, 0.0);
      if (op == 0) {
        for (int l = 0; l < k; ++l) sum += opx(A, lda, i, l) * opx(A, lda, j, l);
      } else if (op == 1) {
        for (int l = 0; l < k; ++l) {
          sum += opx(A, lda, i, l) * opx(B, ldb, j, l);
          sum += opx(B, ldb, i, l) * opx(A, lda, j, l);
        }
      } else {
        for (int l = 0; l < k; ++l) sum += opx(A, lda, i, l) * opx(B, ldb, j, l);
      }
      out[(size_t)i + (size_t)j * ldc] =
          alpha * sum +
          (beta_present ? beta * C[(size_t)i + (size_t)j * ldc] : std::complex<double>(0.0, 0.0));
    }
  return out;
}

// Hermitian 参考（conjT=1 竞争解释 —— trans=C 判别力断言用：cuBLAS 实为无共轭，
// 本参考必须**不**命中）。
inline std::vector<std::complex<double>> SkRefCplxHermitian(
    int op, int n, int k, int lda, int ldb, int ldc, const std::complex<double>& alpha,
    const std::complex<double>& beta, const std::vector<std::complex<double>>& A,
    const std::vector<std::complex<double>>& B, const std::vector<std::complex<double>>& C) {
  // op(A)(i,l) = conj(A_stored(l,i))（A 存 lda×n —— trans=C 存储形态）。
  auto opx = [&](const std::vector<std::complex<double>>& X, int ld, int i, int l)
      -> std::complex<double> { return std::conj(X[(size_t)l + (size_t)i * ld]); };
  std::vector<std::complex<double>> out((size_t)n * ldc);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      std::complex<double> sum(0.0, 0.0);
      if (op == 0) {
        for (int l = 0; l < k; ++l) sum += opx(A, lda, i, l) * std::conj(opx(A, lda, j, l));
      } else if (op == 1) {
        for (int l = 0; l < k; ++l) {
          sum += opx(A, lda, i, l) * std::conj(opx(B, ldb, j, l));
          sum += opx(B, ldb, i, l) * std::conj(opx(A, lda, j, l));
        }
      } else {
        for (int l = 0; l < k; ++l) sum += opx(A, lda, i, l) * std::conj(opx(B, ldb, j, l));
      }
      out[(size_t)i + (size_t)j * ldc] = alpha * sum + beta * C[(size_t)i + (size_t)j * ldc];
    }
  return out;
}

inline double RelErrReal(const std::vector<double>& got, const std::vector<double>& ref) {
  double num = 0, den = 0;
  for (size_t i = 0; i < got.size() && i < ref.size(); ++i) {
    num += (got[i] - ref[i]) * (got[i] - ref[i]);
    den += ref[i] * ref[i];
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}
inline double RelErrCplx(const std::vector<std::complex<double>>& got,
                         const std::vector<std::complex<double>>& ref) {
  double num = 0, den = 0;
  for (size_t i = 0; i < got.size() && i < ref.size(); ++i) {
    num += std::abs(got[i] - ref[i]) * std::abs(got[i] - ref[i]);
    den += std::abs(ref[i]) * std::abs(ref[i]);
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

// 取 uplo 三角有效元素（比较用 —— 另一三角不参与）。
inline std::vector<double> ValidReal(const std::vector<double>& v, int n, int ldc, int uplo) {
  std::vector<double> out;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      if (SkInTri(uplo, i, j)) out.push_back(v[(size_t)i + (size_t)j * ldc]);
  return out;
}
inline std::vector<std::complex<double>> ValidCplx(
    const std::vector<std::complex<double>>& v, int n, int ldc, int uplo) {
  std::vector<std::complex<double>> out;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      if (SkInTri(uplo, i, j)) out.push_back(v[(size_t)i + (size_t)j * ldc]);
  return out;
}

// inf/nan/finite 计数（状态机特征判定）。
struct SpecCount { int finite = 0, inf = 0, nan = 0; };
inline SpecCount CountRealVec(const std::vector<double>& v) {
  SpecCount c;
  for (double x : v) {
    if (std::isnan(x)) ++c.nan;
    else if (std::isinf(x)) ++c.inf;
    else ++c.finite;
  }
  return c;
}
inline SpecCount CountCplxVec(const std::vector<std::complex<double>>& v) {
  SpecCount c;
  for (const auto& x : v) {
    if (std::isnan(x.real()) || std::isnan(x.imag())) ++c.nan;
    else if (std::isinf(x.real()) || std::isinf(x.imag())) ++c.inf;
    else ++c.finite;
  }
  return c;
}

// 值级相等（NaN == NaN 视为相等；±0 相等 —— 禁 != 纪律）。
inline bool EqReal(double a, double b) {
  return (std::isnan(a) && std::isnan(b)) || a == b;
}
inline bool EqCplx(std::complex<double> a, std::complex<double> b) {
  return (EqReal(a.real(), b.real())) && (EqReal(a.imag(), b.imag()));
}

// ── 调用分派（fn = ProdSym/OffSym dlsym 裸指针；按类型 cast）──────────────────────
// ⚠ 统一指针签名 cast 的 ABI 依据：x86-64 SysV 下所有指针类型同宽同寄存器传递，
// enum/int 同 32-bit —— 与 symmhemm 测试 CallV2 同款约定。**v1 传值标量例外**
// （float/cuComplex 传值 ABI 不同 → 逐类型 switch，见 CallSyrkV1/Syr2kV1）。

// syrk/syr2k/syrkx v2（int 维度；syrk 无 B/ldb —— 传 nullptr/0 不用）。
using FnL3V2 = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int,
                                  const void*, const void*, int, const void*, void*, int);
using FnL3V2B = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int,
                                   const void*, const void*, int, const void*, int, const void*,
                                   void*, int);
cublasStatus_t CallL3V2(SyrkTestType t, void* fn, cublasHandle_t h, int uplo, int trans, int n,
                        int k, const void* alpha, const void* A, int lda, const void* beta,
                        void* C, int ldc) {
  (void)t;
  auto f = reinterpret_cast<FnL3V2>(fn);
  return f(h, (cublasFillMode_t)uplo, (cublasOperation_t)trans, n, k, alpha, A, lda, beta, C, ldc);
}
cublasStatus_t CallL3V2B(SyrkTestType t, void* fn, cublasHandle_t h, int uplo, int trans, int n,
                         int k, const void* alpha, const void* A, int lda, const void* B, int ldb,
                         const void* beta, void* C, int ldc) {
  (void)t;
  auto f = reinterpret_cast<FnL3V2B>(fn);
  return f(h, (cublasFillMode_t)uplo, (cublasOperation_t)trans, n, k, alpha, A, lda, B, ldb, beta,
           C, ldc);
}

// _v2_64 / _64（int64 维度）。
using FnL364 = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t,
                                  int64_t, const void*, const void*, int64_t, const void*, void*,
                                  int64_t);
using FnL364B = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t,
                                   int64_t, const void*, const void*, int64_t, const void*, int64_t,
                                   const void*, void*, int64_t);
cublasStatus_t CallL364(SyrkTestType t, void* fn, cublasHandle_t h, int uplo, int trans, int n,
                        int k, const void* alpha, const void* A, int lda, const void* beta,
                        void* C, int ldc) {
  (void)t;
  auto f = reinterpret_cast<FnL364>(fn);
  return f(h, (cublasFillMode_t)uplo, (cublasOperation_t)trans, n, k, alpha, A, lda, beta, C, ldc);
}
cublasStatus_t CallL364B(SyrkTestType t, void* fn, cublasHandle_t h, int uplo, int trans, int n,
                         int k, const void* alpha, const void* A, int lda, const void* B, int ldb,
                         const void* beta, void* C, int ldc) {
  (void)t;
  auto f = reinterpret_cast<FnL364B>(fn);
  return f(h, (cublasFillMode_t)uplo, (cublasOperation_t)trans, n, k, alpha, A, lda, B, ldb, beta,
           C, ldc);
}

// v1 base（void 返回；char uplo/trans；alpha/beta **传值** —— 逐类型 switch；
// alpha_store/beta_store = 存储类型字节（PackScalar））。
void CallSyrkV1(SyrkTestType t, void* fn, char uplo, char trans, int n, int k,
                const void* alpha_store, const void* A, int lda, const void* beta_store, void* C,
                int ldc) {
  switch (t) {
    case kST: {
      auto f = (void (*)(char, char, int, int, float, const float*, int, float, float*, int))fn;
      f(uplo, trans, n, k, *reinterpret_cast<const float*>(alpha_store),
        reinterpret_cast<const float*>(A), lda, *reinterpret_cast<const float*>(beta_store),
        reinterpret_cast<float*>(C), ldc);
      break;
    }
    case kDT: {
      auto f = (void (*)(char, char, int, int, double, const double*, int, double, double*, int))fn;
      f(uplo, trans, n, k, *reinterpret_cast<const double*>(alpha_store),
        reinterpret_cast<const double*>(A), lda, *reinterpret_cast<const double*>(beta_store),
        reinterpret_cast<double*>(C), ldc);
      break;
    }
    case kCT: {
      auto f = (void (*)(char, char, int, int, cuComplex, const cuComplex*, int, cuComplex,
                         cuComplex*, int))fn;
      f(uplo, trans, n, k, *reinterpret_cast<const cuComplex*>(alpha_store),
        reinterpret_cast<const cuComplex*>(A), lda, *reinterpret_cast<const cuComplex*>(beta_store),
        reinterpret_cast<cuComplex*>(C), ldc);
      break;
    }
    default: {
      auto f = (void (*)(char, char, int, int, cuDoubleComplex, const cuDoubleComplex*, int,
                         cuDoubleComplex, cuDoubleComplex*, int))fn;
      f(uplo, trans, n, k, *reinterpret_cast<const cuDoubleComplex*>(alpha_store),
        reinterpret_cast<const cuDoubleComplex*>(A), lda,
        *reinterpret_cast<const cuDoubleComplex*>(beta_store),
        reinterpret_cast<cuDoubleComplex*>(C), ldc);
      break;
    }
  }
}
void CallSyr2kV1(SyrkTestType t, void* fn, char uplo, char trans, int n, int k,
                 const void* alpha_store, const void* A, int lda, const void* B, int ldb,
                 const void* beta_store, void* C, int ldc) {
  switch (t) {
    case kST: {
      auto f = (void (*)(char, char, int, int, float, const float*, int, const float*, int, float,
                         float*, int))fn;
      f(uplo, trans, n, k, *reinterpret_cast<const float*>(alpha_store),
        reinterpret_cast<const float*>(A), lda, reinterpret_cast<const float*>(B), ldb,
        *reinterpret_cast<const float*>(beta_store), reinterpret_cast<float*>(C), ldc);
      break;
    }
    case kDT: {
      auto f = (void (*)(char, char, int, int, double, const double*, int, const double*, int,
                         double, double*, int))fn;
      f(uplo, trans, n, k, *reinterpret_cast<const double*>(alpha_store),
        reinterpret_cast<const double*>(A), lda, reinterpret_cast<const double*>(B), ldb,
        *reinterpret_cast<const double*>(beta_store), reinterpret_cast<double*>(C), ldc);
      break;
    }
    case kCT: {
      auto f = (void (*)(char, char, int, int, cuComplex, const cuComplex*, int, const cuComplex*,
                         int, cuComplex, cuComplex*, int))fn;
      f(uplo, trans, n, k, *reinterpret_cast<const cuComplex*>(alpha_store),
        reinterpret_cast<const cuComplex*>(A), lda, reinterpret_cast<const cuComplex*>(B), ldb,
        *reinterpret_cast<const cuComplex*>(beta_store), reinterpret_cast<cuComplex*>(C), ldc);
      break;
    }
    default: {
      auto f = (void (*)(char, char, int, int, cuDoubleComplex, const cuDoubleComplex*, int,
                         const cuDoubleComplex*, int, cuDoubleComplex, cuDoubleComplex*, int))fn;
      f(uplo, trans, n, k, *reinterpret_cast<const cuDoubleComplex*>(alpha_store),
        reinterpret_cast<const cuDoubleComplex*>(A), lda,
        reinterpret_cast<const cuDoubleComplex*>(B), ldb,
        *reinterpret_cast<const cuDoubleComplex*>(beta_store),
        reinterpret_cast<cuDoubleComplex*>(C), ldc);
      break;
    }
  }
}

// Ex / 3mEx（仅 C 型；alpha/beta cuComplex* 固定；A/C void* + cudaDataType ——
// 统一指针签名 ABI 安全）。
using FnEx = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int, int,
                                const cuComplex*, const void*, cudaDataType, int, const cuComplex*,
                                void*, cudaDataType, int);
using FnEx64 = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, cublasOperation_t, int64_t,
                                  int64_t, const cuComplex*, const void*, cudaDataType, int64_t,
                                  const cuComplex*, void*, cudaDataType, int64_t);
cublasStatus_t CallEx(void* fn, cublasHandle_t h, int uplo, int trans, int n, int k,
                      const cuComplex* alpha, const void* A, cudaDataType Atype, int lda,
                      const cuComplex* beta, void* C, cudaDataType Ctype, int ldc) {
  auto f = reinterpret_cast<FnEx>(fn);
  return f(h, (cublasFillMode_t)uplo, (cublasOperation_t)trans, n, k, alpha, A, Atype, lda, beta,
           C, Ctype, ldc);
}
cublasStatus_t CallEx64(void* fn, cublasHandle_t h, int uplo, int trans, int n, int k,
                        const cuComplex* alpha, const void* A, cudaDataType Atype, int lda,
                        const cuComplex* beta, void* C, cudaDataType Ctype, int ldc) {
  auto f = reinterpret_cast<FnEx64>(fn);
  return f(h, (cublasFillMode_t)uplo, (cublasOperation_t)trans, n, k, alpha, A, Atype, lda, beta,
           C, Ctype, ldc);
}

// ── 标量存储（host 存储类型字节；⚠ 禁 HostT 指针直传 —— SA-0129 探针首跑教训）───
struct ScalarStore {
  std::vector<char> bytes;
  const void* Ptr() const { return bytes.data(); }
  void Set(SyrkTestType t, double re, double im = 0.0) {
    if (TypeIsCplx(t)) {
      bytes = PackScalarCplx(t, std::complex<double>(re, im));
    } else {
      bytes = PackScalarReal(t, re);
    }
  }
};

// ── 测试装置（A/B/C 设备缓冲 + host 源拷贝）──────────────────────────────────────
struct SyrkRig {
  SyrkTestType t = kST;
  int op = 0;
  int trans = 0;
  int uplo = 0;
  int n = 0, k = 0, lda = 0, ldb = 0, ldc = 0;
  DevBuf aBuf, bBuf, cBuf;
  std::vector<char> aSrc, bSrc, cSrc;  // host 源（坑#8：Gen 之后拷贝）
  size_t a_elems = 0, b_elems = 0, c_elems = 0;

  // 良态生成：A/B ~U(-0.5,0.5)（值域收紧 + 小 n → 良态；syrk 的 A 矩形非对称 ——
  // 「对角占优」不适用，报告如实标注）；C uplo 三角 ~U(-1,1)、另一三角 = other_fill。
  bool Setup(SyrkTestType tt, int op_, int trans_, int uplo_, int n_, int k_, int lda_, int ldb_,
             int ldc_, uint64_t seed_a, uint64_t seed_b, uint64_t seed_c, double other_fill) {
    t = tt;
    op = op_;
    trans = trans_;
    uplo = uplo_;
    n = n_;
    k = k_;
    lda = lda_;
    ldb = ldb_;
    ldc = ldc_;
    const int a_cols = (trans == 0) ? k : n;
    const int b_cols = (trans == 0) ? k : n;
    a_elems = (size_t)lda * a_cols;
    b_elems = (op != 0) ? (size_t)ldb * b_cols : 0;
    c_elems = (size_t)n * ldc;
    if (TypeIsCplx(t)) {
      std::vector<std::complex<double>> Ac, Bc, Cc;
      GenOpCplx(t, trans, n, k, lda, seed_a, &Ac);
      if (op != 0) GenOpCplx(t, trans, n, k, ldb, seed_b, &Bc);
      GenCCplx(n, ldc, uplo, std::complex<double>(other_fill, other_fill), seed_c, &Cc);
      aSrc = PackCplx(t, Ac);
      bSrc = (op != 0) ? PackCplx(t, Bc) : std::vector<char>();
      cSrc = PackCplx(t, Cc);
    } else {
      std::vector<double> Ar, Br, Cr;
      GenOpReal(t, trans, n, k, lda, seed_a, -0.5, 0.5, &Ar);
      if (op != 0) GenOpReal(t, trans, n, k, ldb, seed_b, -0.5, 0.5, &Br);
      GenCReal(n, ldc, uplo, other_fill, seed_c, &Cr);
      aSrc = PackReal(t, Ar);
      bSrc = (op != 0) ? PackReal(t, Br) : std::vector<char>();
      cSrc = PackReal(t, Cr);
    }
    if (!aBuf.Put(aSrc.data(), aSrc.size())) return false;
    if (op != 0 && !bBuf.Put(bSrc.data(), bSrc.size())) return false;
    if (!cBuf.Put(cSrc.data(), cSrc.size())) return false;
    return true;
  }
  void ResetC() { cBuf.Put(cSrc.data(), cSrc.size()); }
};

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. syrk v2/_v2_64 数值容差（4 类型 × trans{N,T,C} × uplo{L,U}）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSyrkFamily, SyrkV2Tolerance) {
  SyrkHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  const int n = 4, k = 3;
  for (int t = 0; t < 4; ++t) {
    const SyrkTestType tt = static_cast<SyrkTestType>(t);
    for (int trans = 0; trans < 3; ++trans) {
      for (int uplo = 0; uplo < 2; ++uplo) {
        // trans=T/C 存储 lda×n（lda≥k）；trans=N 存储 lda×k（lda≥n）。
        const int lda = (trans == 0) ? n + 1 : k + 1;
        const int ldc = n + 1;
        SyrkRig rig;
        if (!rig.Setup(tt, 0, trans, uplo, n, k, lda, 0, ldc,
                       100u + (uint64_t)t * 40u + (uint64_t)trans * 6u + (uint64_t)uplo * 2u,
                       0, 900u + (uint64_t)t * 40u + (uint64_t)trans * 6u + (uint64_t)uplo * 2u,
                       0.0)) {
          ++failures;
          continue;
        }
        ScalarStore al, be;
        if (TypeIsCplx(tt)) {
          al.Set(tt, 0.8, 0.5);
          be.Set(tt, -0.6, 0.9);
        } else {
          al.Set(tt, 1.3);
          be.Set(tt, 0.7);
        }
        const std::string sname = std::string("cublas") + TypeName(tt) + "syrk_v2";
        void* prod = ProdSym(sname.c_str());
        void* off = OffSym(sname.c_str());
        if (!prod || !off) { ++failures; continue; }

        // 产物 v2。
        const cublasStatus_t rc_p =
            CallL3V2(tt, prod, h, uplo, trans, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda,
                     be.Ptr(), DPw(rig.cBuf.ptr), rig.ldc);
        SyncDefault();  // launch → sync → 读回（LU/QR 坑#5 模板）
        std::vector<char> rawP(rig.c_elems * TypeElemSize(tt), 0);
        rig.cBuf.Get(rawP.data(), rawP.size());
        ++prod_calls;
        // 官方 v2（独立缓冲：重传 C）。
        rig.ResetC();
        const cublasStatus_t rc_o =
            CallL3V2(tt, off, h, uplo, trans, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda,
                     be.Ptr(), DPw(rig.cBuf.ptr), rig.ldc);
        SyncDefault();
        std::vector<char> rawO(rig.c_elems * TypeElemSize(tt), 0);
        rig.cBuf.Get(rawO.data(), rawO.size());

        if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
          ++failures;
          std::fprintf(stderr, "    [syrk %s trans%d uplo%d] rc 产物=%d 官方=%d\n", TypeName(tt),
                       trans, uplo, (int)rc_p, (int)rc_o);
          continue;
        }
        // A 只读（产物调用后不变）。
        {
          std::vector<char> aAfter(rig.a_elems * TypeElemSize(tt), 0);
          rig.aBuf.Get(aAfter.data(), aAfter.size());
          if (aAfter != rig.aSrc) {
            ++failures;
            std::fprintf(stderr, "    [syrk %s] A 被写（应只读）\n", TypeName(tt));
          }
        }

        // vs CPU 参照 + vs 官方（uplo 三角；语义钉死 —— 无共轭、双项/单项按 op）。
        const double rtol = TypeRtol(tt);
        if (TypeIsCplx(tt)) {
          const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
          const std::vector<std::complex<double>> srcC = DecodeCplx(tt, rig.cSrc, rig.c_elems);
          const std::complex<double> alg(0.8, 0.5), bel(-0.6, 0.9);
          // trans=C 归一 T（无共轭）—— 参照用 trans=1 取法。
          const int ref_trans = (trans == 2) ? 1 : trans;
          const std::vector<std::complex<double>> ref = SkRefCplx(
              0, ref_trans, n, k, rig.lda, 0, rig.ldc, alg, bel, true, srcA, srcA, srcC);
          const std::vector<std::complex<double>> gotP =
              ValidCplx(DecodeCplx(tt, rawP, rig.c_elems), n, rig.ldc, uplo);
          const std::vector<std::complex<double>> gotO =
              ValidCplx(DecodeCplx(tt, rawO, rig.c_elems), n, rig.ldc, uplo);
          const std::vector<std::complex<double>> refV = ValidCplx(ref, n, rig.ldc, uplo);
          const double eRef = RelErrCplx(gotP, refV);
          const double eOff = RelErrCplx(gotP, gotO);
          if (!(eRef <= rtol)) {
            ++failures;
            std::fprintf(stderr, "    [syrk %s trans%d uplo%d vs ref] e=%.3e\n", TypeName(tt),
                         trans, uplo, eRef);
          }
          if (!(eOff <= rtol)) {
            ++failures;
            std::fprintf(stderr, "    [syrk %s trans%d uplo%d vs off] e=%.3e\n", TypeName(tt),
                         trans, uplo, eOff);
          }
        } else {
          const std::vector<double> srcA = DecodeReal(tt, rig.aSrc, rig.a_elems);
          const std::vector<double> srcC = DecodeReal(tt, rig.cSrc, rig.c_elems);
          const int ref_trans = (trans == 2) ? 1 : trans;
          const std::vector<double> ref =
              SkRefReal(0, ref_trans, n, k, rig.lda, 0, rig.ldc, 1.3, 0.7, true, srcA, srcA, srcC);
          const std::vector<double> gotP = ValidReal(DecodeReal(tt, rawP, rig.c_elems), n, rig.ldc, uplo);
          const std::vector<double> gotO = ValidReal(DecodeReal(tt, rawO, rig.c_elems), n, rig.ldc, uplo);
          const std::vector<double> refV = ValidReal(ref, n, rig.ldc, uplo);
          const double eRef = RelErrReal(gotP, refV);
          const double eOff = RelErrReal(gotP, gotO);
          if (!(eRef <= rtol)) {
            ++failures;
            std::fprintf(stderr, "    [syrk %s trans%d uplo%d vs ref] e=%.3e\n", TypeName(tt),
                         trans, uplo, eRef);
          }
          if (!(eOff <= rtol)) {
            ++failures;
            std::fprintf(stderr, "    [syrk %s trans%d uplo%d vs off] e=%.3e\n", TypeName(tt),
                         trans, uplo, eOff);
          }
        }

        // _v2_64 与 v2 逐位一致（var264 探针钉死的套件内复核）。
        rig.ResetC();
        const std::string s64 = std::string("cublas") + TypeName(tt) + "syrk_v2_64";
        void* prod64 = ProdSym(s64.c_str());
        if (!prod64) { ++failures; continue; }
        const cublasStatus_t rc_64 =
            CallL364(tt, prod64, h, uplo, trans, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda,
                     be.Ptr(), DPw(rig.cBuf.ptr), rig.ldc);
        SyncDefault();
        std::vector<char> raw64(rig.c_elems * TypeElemSize(tt), 0);
        rig.cBuf.Get(raw64.data(), raw64.size());
        ++prod_calls;
        if (rc_64 != CUBLAS_STATUS_SUCCESS || raw64 != rawP) {
          ++failures;
          std::fprintf(stderr, "    [syrk %s trans%d uplo%d] _v2_64 与 v2 不逐位\n", TypeName(tt),
                       trans, uplo);
        }

        // 跨运行逐位自洽（同输入重跑 → 逐位一致 —— 固定序设计）。
        rig.ResetC();
        const cublasStatus_t rc_r =
            CallL3V2(tt, prod, h, uplo, trans, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda,
                     be.Ptr(), DPw(rig.cBuf.ptr), rig.ldc);
        SyncDefault();
        std::vector<char> rawR(rig.c_elems * TypeElemSize(tt), 0);
        rig.cBuf.Get(rawR.data(), rawR.size());
        ++prod_calls;
        if (rc_r != CUBLAS_STATUS_SUCCESS || rawR != rawP) {
          ++failures;
          std::fprintf(stderr, "    [syrk %s trans%d uplo%d] 跨运行不自洽\n", TypeName(tt), trans,
                       uplo);
        }
      }
    }
  }

  // 钩子 Δ：每次本地调用 local +1、syrk 操作 +1、对应类型 +1（3 次/组合 × 24 组合）。
  const SyrkSnapshot snap = SnapshotHooks(hooks);
  const unsigned long long expect = (unsigned long long)prod_calls;
  if (snap.local != expect || snap.syrk != expect) {
    ++failures;
    std::fprintf(stderr, "    [syrk hooks] local=%llu syrk=%llu 期望 %llu\n", snap.local,
                 snap.syrk, expect);
  }
  // 类型计数和 = local（Ex 未参与本用例 → ex=0）。
  if (snap.s + snap.d + snap.c + snap.z != snap.local || snap.ex != 0) {
    ++failures;
    std::fprintf(stderr, "    [syrk hooks] 类型和 %llu+%llu+%llu+%llu != local %llu 或 ex=%llu\n",
                 snap.s, snap.d, snap.c, snap.z, snap.local, snap.ex);
  }
  OffDestroy()(h);
  if (failures != 0) {
    std::fprintf(stderr, "    SyrkV2Tolerance: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 三角写入判别（本族核心语义 —— C 另一三角 = 777 哨兵；sem/tri 探针钉死的
//    套件内复核 —— **双独立互证纪律**：探针侧 + 本单测侧独立实现）
//    断言：产物另一三角 == 输入哨兵（不动）；mirror/zero 参考必须不命中（判别力）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSyrkFamily, TriangleWriteSemantics) {
  SyrkHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 4, k = 3;
  const double sentinel = 777.0;
  for (int op = 0; op <= 2; ++op) {
    for (int t = 0; t < 4; ++t) {
      const SyrkTestType tt = static_cast<SyrkTestType>(t);
      for (int uplo = 0; uplo < 2; ++uplo) {
        const int lda = n + 1, ldb = n + 1, ldc = n + 1;
        SyrkRig rig;
        // C 另一三角 = 哨兵（real 777 / cplx (777,777)）；β=0（C 输入不参与 uplo 三角）。
        if (!rig.Setup(tt, op, 0, uplo, n, k, lda, ldb, ldc,
                       500u + (uint64_t)op * 100u + (uint64_t)t * 10u + (uint64_t)uplo,
                       501u + (uint64_t)op * 100u + (uint64_t)t * 10u + (uint64_t)uplo,
                       502u + (uint64_t)op * 100u + (uint64_t)t * 10u + (uint64_t)uplo,
                       sentinel)) {
          ++failures;
          continue;
        }
        ScalarStore al, be;
        if (TypeIsCplx(tt)) {
          al.Set(tt, 1.0, 0.0);
          be.Set(tt, 0.0, 0.0);  // β=0 → 不读 C
        } else {
          al.Set(tt, 1.0);
          be.Set(tt, 0.0);
        }
        const char* base = (op == 0) ? "syrk_v2" : (op == 1) ? "syr2k_v2" : "syrkx";
        const std::string sname = std::string("cublas") + TypeName(tt) + base;
        void* prod = ProdSym(sname.c_str());
        if (!prod) { ++failures; continue; }
        const cublasStatus_t rc_p = (op == 0)
            ? CallL3V2(tt, prod, h, uplo, 0, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda, be.Ptr(),
                       DPw(rig.cBuf.ptr), rig.ldc)
            : CallL3V2B(tt, prod, h, uplo, 0, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda,
                        DPc(rig.bBuf.ptr), rig.ldb, be.Ptr(), DPw(rig.cBuf.ptr), rig.ldc);
        SyncDefault();
        std::vector<char> rawP(rig.c_elems * TypeElemSize(tt), 0);
        rig.cBuf.Get(rawP.data(), rawP.size());
        if (rc_p != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }

        // 另一三角：产物 == 哨兵（不动）；mirror（== 产物 uplo 三角镜像）必须不成立；
        // zero 必须不成立。
        int cnt_opp = 0, cnt_unchanged = 0, cnt_mirror = 0, cnt_zero = 0;
        if (TypeIsCplx(tt)) {
          const std::complex<double> sent(sentinel, sentinel);
          const std::complex<double> zero(0.0, 0.0);
          const std::vector<std::complex<double>> got =
              DecodeCplx(tt, rawP, rig.c_elems);
          for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
              if (!SkInTri(uplo, i, j)) {
                ++cnt_opp;
                const std::complex<double> g = got[(size_t)i + (size_t)j * rig.ldc];
                const std::complex<double> m = got[(size_t)j + (size_t)i * rig.ldc];
                if (EqCplx(g, sent)) ++cnt_unchanged;
                if (EqCplx(g, m)) ++cnt_mirror;
                if (EqCplx(g, zero)) ++cnt_zero;
              }
        } else {
          const std::vector<double> got = DecodeReal(tt, rawP, rig.c_elems);
          for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
              if (!SkInTri(uplo, i, j)) {
                ++cnt_opp;
                const double g = got[(size_t)i + (size_t)j * rig.ldc];
                const double m = got[(size_t)j + (size_t)i * rig.ldc];
                if (EqReal(g, sentinel)) ++cnt_unchanged;
                if (EqReal(g, m)) ++cnt_mirror;
                if (EqReal(g, 0.0)) ++cnt_zero;
              }
        }
        // 判别断言：全部不动；mirror/zero 全不命中（β=0 + 随机 A → uplo 三角非零 →
        // mirror≠哨兵、zero≠哨兵 —— 判别力成立）。
        if (cnt_unchanged != cnt_opp || cnt_mirror != 0 || cnt_zero != 0) {
          ++failures;
          std::fprintf(stderr,
                       "    [tri op%d %s uplo%d] 另一三角 %d/%d 不动 mirror=%d zero=%d（期望全不动）\n",
                       op, TypeName(tt), uplo, cnt_unchanged, cnt_opp, cnt_mirror, cnt_zero);
        }
      }
    }
  }
  OffDestroy()(h);
  if (failures != 0) {
    std::fprintf(stderr, "    TriangleWriteSemantics: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 3. alpha/beta 状态机（ab 探针 17 子案例 ×4 类型钉死的**单测侧独立实现** ——
//    **双独立互证纪律**（SA-0128 坑#1 产物）：显式结构体 + 输出特征直接判定，
//    禁名字解析。⚠ 实数/复数 β=NaN 行为不同（族间差异实证）：
//    实数 β=NaN → β 项=0（不读 C）；复数 β=NaN → 朴素 NaN 传播。
//    设计：A=B=全 1（n=3,k=2 → syrk prod = k = 2/元素）→ 期望值可预测。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSyrkFamily, AlphaBetaSemantics) {
  SyrkHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 3, k = 2;
  const int lda = 4, ldc = 4;
  const double prod_val = (double)k;  // syrk 全 1 A → op(A)op(A)ᵀ = k·J

  // 子案例显式结构体（⚠ 名字仅装饰 —— 判定看输出特征与期望值；SA-0128 坑#1）。
  struct AbCase {
    double ar, ai, br, bi;  // α = ar+i·ai；β = br+i·bi（实数类型虚部须 0）
    int cfill;              // 0=zero 1=nan 2=sentinel(7)
    const char* tag;
  };
  static const AbCase kCases[] = {
      {0.0, 0.0, 0.0, 0.0, 1, "a0b0_cnan"},     // → 更新三角全 0（写零不读 C）
      {0.0, 0.0, 0.0, 0.0, 2, "a0b0_csent"},    // → 全 0（写零）
      {1.0, 0.0, 0.0, 0.0, 1, "a1b0_cnan"},     // → 有限 = α·prod（β=0 不读 C）
      {1.0, 0.0, 0.0, 0.0, 2, "a1b0_csent"},    // → α·prod（一致性）
      {0.0, 0.0, 1.0, 0.0, 2, "a0b1_csent"},    // → 7（β·C 读 C）
      {0.0, 0.0, 2.0, 0.0, 2, "a0b2_csent"},    // → 14 = 2·7（β·C 非 copy）
      {NanD(), 0.0, 0.0, 0.0, 0, "anan_b0"},    // → NaN（α·prod）
      {0.0, 0.0, NanD(), 0.0, 2, "a_bnan_csent"},  // 实数 → 0（β 项=0）；复数 → NaN（朴素）
      {1.0, 0.0, NanD(), 0.0, 2, "a1_bnan_csent"}, // 实数 → α·prod=2；复数 → NaN
      {InfD(), 0.0, 1.0, 0.0, 0, "ainf_b1"},    // → ±inf
      {1.0, 0.0, InfD(), 0.0, 0, "a1_binf"},    // → NaN（inf·0）
      {InfD(), 0.0, 0.0, 0.0, 1, "ainf_b0_cnan"}, // → inf（β=0 不读 C）
      {0.0, 0.0, InfD(), 0.0, 2, "a0binf_csent"}, // 实数/复数 → inf（β 读）
  };

  // A=B=全 1（存储类型字节）。
  for (int t = 0; t < 4; ++t) {
    const SyrkTestType tt = static_cast<SyrkTestType>(t);
    const bool cplx = TypeIsCplx(tt);
    std::vector<double> ones_r((size_t)lda * k, 1.0);
    std::vector<std::complex<double>> ones_c((size_t)lda * k, std::complex<double>(1.0, 0.0));
    DevBuf aBuf, cBuf;
    if (cplx) {
      if (!aBuf.Put(PackCplx(tt, ones_c).data(), ones_c.size() * TypeElemSize(tt))) {
        ++failures;
        continue;
      }
    } else {
      if (!aBuf.Put(PackReal(tt, ones_r).data(), ones_r.size() * TypeElemSize(tt))) {
        ++failures;
        continue;
      }
    }
    const std::string sname = std::string("cublas") + TypeName(tt) + "syrk_v2";
    void* prod = ProdSym(sname.c_str());
    if (!prod) { ++failures; continue; }

    for (const AbCase& cs : kCases) {
      if (!cplx && (cs.ai != 0.0 || cs.bi != 0.0)) continue;  // 实数跳复数专属（本表无）
      ScalarStore al, be;
      al.Set(tt, cs.ar, cs.ai);
      be.Set(tt, cs.br, cs.bi);
      // C 填充。
      std::vector<char> cRaw((size_t)n * ldc * TypeElemSize(tt));
      if (cplx) {
        std::vector<std::complex<double>> Cv((size_t)n * ldc);
        for (auto& x : Cv) {
          if (cs.cfill == 1) x = std::complex<double>(NanD(), NanD());
          else if (cs.cfill == 2) x = std::complex<double>(7.0, 7.0);
          else x = std::complex<double>(0.0, 0.0);
        }
        cRaw = PackCplx(tt, Cv);
      } else {
        std::vector<double> Cv((size_t)n * ldc);
        for (auto& x : Cv) {
          if (cs.cfill == 1) x = NanD();
          else if (cs.cfill == 2) x = 7.0;
          else x = 0.0;
        }
        cRaw = PackReal(tt, Cv);
      }
      if (!cBuf.Put(cRaw.data(), cRaw.size())) { ++failures; continue; }
      const cublasStatus_t rc =
          CallL3V2(tt, prod, h, 0, 0, n, k, al.Ptr(), DPc(aBuf.ptr), lda, be.Ptr(), DPw(cBuf.ptr),
                   ldc);
      SyncDefault();
      std::vector<char> rawOut((size_t)n * ldc * TypeElemSize(tt), 0);
      cBuf.Get(rawOut.data(), rawOut.size());
      if (rc != CUBLAS_STATUS_SUCCESS) {
        ++failures;
        std::fprintf(stderr, "    [ab %s %s] rc=%d\n", TypeName(tt), cs.tag, (int)rc);
        continue;
      }

      // 期望特征（uplo 三角；⚠ 实数/复数 β=NaN 分支不同 —— 显式写死）。
      // 判定函数：检查 uplo 三角全元素满足谓词。
      bool ok = false;
      if (cplx) {
        const std::vector<std::complex<double>> got = DecodeCplx(tt, rawOut, (size_t)n * ldc);
        auto pred_all_zero = [&](std::complex<double> x) { return EqCplx(x, {0.0, 0.0}); };
        auto pred_all_nan = [&](std::complex<double> x) {
          return std::isnan(x.real()) || std::isnan(x.imag());
        };
        auto pred_val = [&](std::complex<double> x, std::complex<double> v) {
          return EqCplx(x, v);
        };
        auto pred_inf = [&](std::complex<double> x) {
          return std::isinf(x.real()) || std::isinf(x.imag());
        };
        const std::string& tag = cs.tag;
        if (tag == std::string("a0b0_cnan") || tag == std::string("a0b0_csent")) {
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_all_zero(got[(size_t)i + (size_t)j * ldc]);
        } else if (tag == std::string("a1b0_cnan") || tag == std::string("a1b0_csent")) {
          ok = true;
          const std::complex<double> exp(prod_val * cs.ar, prod_val * cs.ai);
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_val(got[(size_t)i + (size_t)j * ldc], exp);
        } else if (tag == std::string("a0b1_csent")) {
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_val(got[(size_t)i + (size_t)j * ldc], {7.0, 7.0});
        } else if (tag == std::string("a0b2_csent")) {
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_val(got[(size_t)i + (size_t)j * ldc], {14.0, 14.0});
        } else if (tag == std::string("anan_b0")) {
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_all_nan(got[(size_t)i + (size_t)j * ldc]);
        } else if (tag == std::string("a_bnan_csent")) {
          // 复数：朴素 NaN（β=(NaN,0) 存在 → β·C = NaN）。
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_all_nan(got[(size_t)i + (size_t)j * ldc]);
        } else if (tag == std::string("a1_bnan_csent")) {
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_all_nan(got[(size_t)i + (size_t)j * ldc]);
        } else if (tag == std::string("ainf_b1")) {
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_inf(got[(size_t)i + (size_t)j * ldc]);
        } else if (tag == std::string("a1_binf")) {
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_all_nan(got[(size_t)i + (size_t)j * ldc]);
        } else if (tag == std::string("ainf_b0_cnan")) {
          // β=0 不读 C → α·prod = (inf,0)·(2,0) = (inf, NaN)（inf·0 分量）——
          // 实部 inf / 虚部 NaN 皆非有限 → pred_inf 命中（任一分量 inf/NaN 即算）。
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) {
                const std::complex<double> x = got[(size_t)i + (size_t)j * ldc];
                ok = pred_inf(x) || pred_all_nan(x);
              }
        } else if (tag == std::string("a0binf_csent")) {
          // β=(inf,0) 存在 → β·C = (inf,0)·(7,7) = (inf, inf)（0·7=0 无 NaN）。
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_val(got[(size_t)i + (size_t)j * ldc], {InfD(), InfD()});
        }
      } else {
        const std::vector<double> got = DecodeReal(tt, rawOut, (size_t)n * ldc);
        auto pred_all_zero = [&](double x) { return EqReal(x, 0.0); };
        auto pred_all_nan = [&](double x) { return std::isnan(x); };
        auto pred_val = [&](double x, double v) { return EqReal(x, v); };
        auto pred_inf = [&](double x) { return std::isinf(x); };
        auto pred_finite = [&](double x) { return std::isfinite(x); };
        const std::string& tag = cs.tag;
        if (tag == std::string("a0b0_cnan") || tag == std::string("a0b0_csent")) {
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_all_zero(got[(size_t)i + (size_t)j * ldc]);
        } else if (tag == std::string("a1b0_cnan") || tag == std::string("a1b0_csent")) {
          ok = true;
          const double exp = prod_val * cs.ar;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_val(got[(size_t)i + (size_t)j * ldc], exp);
        } else if (tag == std::string("a0b1_csent")) {
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_val(got[(size_t)i + (size_t)j * ldc], 7.0);
        } else if (tag == std::string("a0b2_csent")) {
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_val(got[(size_t)i + (size_t)j * ldc], 14.0);
        } else if (tag == std::string("anan_b0")) {
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_all_nan(got[(size_t)i + (size_t)j * ldc]);
        } else if (tag == std::string("a_bnan_csent")) {
          // ⚠ 实数特有：β=NaN → β 项=0 → 输出 = α·prod = 0（ab 探针钉死）。
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_all_zero(got[(size_t)i + (size_t)j * ldc]);
        } else if (tag == std::string("a1_bnan_csent")) {
          // ⚠ 实数特有：β=NaN → β 项=0 → 输出 = α·prod = 2（非 NaN —— 判别力）。
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_val(got[(size_t)i + (size_t)j * ldc], prod_val);
        } else if (tag == std::string("ainf_b1")) {
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_inf(got[(size_t)i + (size_t)j * ldc]);
        } else if (tag == std::string("a1_binf")) {
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_all_nan(got[(size_t)i + (size_t)j * ldc]);
        } else if (tag == std::string("ainf_b0_cnan")) {
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_inf(got[(size_t)i + (size_t)j * ldc]);
        } else if (tag == std::string("a0binf_csent")) {
          ok = true;
          for (int j = 0; j < n && ok; ++j)
            for (int i = 0; i < n && ok; ++i)
              if (SkInTri(0, i, j)) ok = pred_inf(got[(size_t)i + (size_t)j * ldc]);
        }
        (void)pred_finite;
      }
      if (!ok) {
        ++failures;
        std::fprintf(stderr, "    [ab %s %s] 输出特征不符期望\n", TypeName(tt), cs.tag);
      }
    }
  }
  OffDestroy()(h);
  if (failures != 0) {
    std::fprintf(stderr, "    AlphaBetaSemantics: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 4. 无共轭判别（trans=C ≡ trans=T —— tc 探针 bitwise_same=1 ×12 的套件内复核；
//    + 复数 trans=C vs Hermitian 参考（conjT=1）必须**不**命中 —— cuBLAS ≠
//    BLAS 教科书的判别力断言）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSyrkFamily, NoConjugationSemantics) {
  SyrkHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 4, k = 3;
  for (int op = 0; op <= 2; ++op) {
    for (int t = 2; t < 4; ++t) {  // 复数专属（C/Z）
      const SyrkTestType tt = static_cast<SyrkTestType>(t);
      for (int uplo = 0; uplo < 2; ++uplo) {
        const int lda = k + 1, ldb = k + 1, ldc = n + 1;  // trans=T/C 存储 lda×n
        SyrkRig rig;
        if (!rig.Setup(tt, op, 1, uplo, n, k, lda, ldb, ldc,
                       600u + (uint64_t)op * 100u + (uint64_t)t * 10u + (uint64_t)uplo,
                       601u + (uint64_t)op * 100u + (uint64_t)t * 10u + (uint64_t)uplo,
                       602u + (uint64_t)op * 100u + (uint64_t)t * 10u + (uint64_t)uplo, 0.0)) {
          ++failures;
          continue;
        }
        // 复数 α 带非零虚部 → Hermitian vs symmetric 解释结构性不同（判别力）。
        ScalarStore al, be;
        al.Set(tt, 0.8, 0.5);
        be.Set(tt, -0.6, 0.9);
        const char* base = (op == 0) ? "syrk_v2" : (op == 1) ? "syr2k_v2" : "syrkx";
        const std::string sname = std::string("cublas") + TypeName(tt) + base;
        void* prod = ProdSym(sname.c_str());
        if (!prod) { ++failures; continue; }

        // trans=T 跑（缓冲 1）。
        const cublasStatus_t rcT = (op == 0)
            ? CallL3V2(tt, prod, h, uplo, 1, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda, be.Ptr(),
                       DPw(rig.cBuf.ptr), rig.ldc)
            : CallL3V2B(tt, prod, h, uplo, 1, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda,
                        DPc(rig.bBuf.ptr), rig.ldb, be.Ptr(), DPw(rig.cBuf.ptr), rig.ldc);
        SyncDefault();
        std::vector<char> rawT(rig.c_elems * TypeElemSize(tt), 0);
        rig.cBuf.Get(rawT.data(), rawT.size());
        // trans=C 跑（同输入独立 C）。
        rig.ResetC();
        const cublasStatus_t rcC = (op == 0)
            ? CallL3V2(tt, prod, h, uplo, 2, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda, be.Ptr(),
                       DPw(rig.cBuf.ptr), rig.ldc)
            : CallL3V2B(tt, prod, h, uplo, 2, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda,
                        DPc(rig.bBuf.ptr), rig.ldb, be.Ptr(), DPw(rig.cBuf.ptr), rig.ldc);
        SyncDefault();
        std::vector<char> rawC(rig.c_elems * TypeElemSize(tt), 0);
        rig.cBuf.Get(rawC.data(), rawC.size());
        if (rcT != CUBLAS_STATUS_SUCCESS || rcC != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }

        // 断言 1：trans=C 与 trans=T **逐位一致**（无共轭 —— cuBLAS 实证）。
        if (rawC != rawT) {
          ++failures;
          std::fprintf(stderr, "    [noconj op%d %s uplo%d] trans=C 与 T 不逐位\n", op,
                       TypeName(tt), uplo);
        }
        // 断言 2：trans=C 产物 vs **无共轭参考**（trans=T 取法）命中（容差）。
        // 断言 3：trans=C 产物 vs **Hermitian 参考**（conjT=1 竞争解释）必须不命中
        //         （判别力 —— 若 cuBLAS 实为 Hermitian，本断言会假败 → 提醒复核）。
        const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
        const std::vector<std::complex<double>> srcB =
            (op != 0) ? DecodeCplx(tt, rig.bSrc, rig.b_elems)
                      : std::vector<std::complex<double>>();
        const std::vector<std::complex<double>> srcC = DecodeCplx(tt, rig.cSrc, rig.c_elems);
        const std::complex<double> alg(0.8, 0.5), bel(-0.6, 0.9);
        const std::vector<std::complex<double>> refNoConj =
            SkRefCplx(op, 1, n, k, rig.lda, rig.ldb, rig.ldc, alg, bel, true, srcA,
                      (op != 0) ? srcB : srcA, srcC);
        const std::vector<std::complex<double>> refHerm =
            SkRefCplxHermitian(op, n, k, rig.lda, rig.ldb, rig.ldc, alg, bel, srcA,
                               (op != 0) ? srcB : srcA, srcC);
        const std::vector<std::complex<double>> gotC =
            ValidCplx(DecodeCplx(tt, rawC, rig.c_elems), n, rig.ldc, uplo);
        const std::vector<std::complex<double>> refNoConjV =
            ValidCplx(refNoConj, n, rig.ldc, uplo);
        const std::vector<std::complex<double>> refHermV = ValidCplx(refHerm, n, rig.ldc, uplo);
        const double eNoConj = RelErrCplx(gotC, refNoConjV);
        const double eHerm = RelErrCplx(gotC, refHermV);
        const double rtol = TypeRtol(tt);
        if (!(eNoConj <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [noconj op%d %s uplo%d] vs 无共轭参考 e=%.3e（应命中）\n", op,
                       TypeName(tt), uplo, eNoConj);
        }
        if (eHerm <= rtol) {
          ++failures;
          std::fprintf(stderr,
                       "    [noconj op%d %s uplo%d] vs Hermitian 参考 e=%.3e（应不命中 —— 判别力失效？）\n",
                       op, TypeName(tt), uplo, eHerm);
        }
      }
    }
  }
  OffDestroy()(h);
  if (failures != 0) {
    std::fprintf(stderr, "    NoConjugationSemantics: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 5. syr2k/syrkx v2/_64 数值容差（双项/单项公式 + trans + uplo 全组合）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSyrkFamily, Syr2kSyrkxTolerance) {
  SyrkHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  const int n = 4, k = 3;
  for (int op = 1; op <= 2; ++op) {  // 1=syr2k 2=syrkx
    for (int t = 0; t < 4; ++t) {
      const SyrkTestType tt = static_cast<SyrkTestType>(t);
      for (int trans = 0; trans < 3; ++trans) {
        for (int uplo = 0; uplo < 2; ++uplo) {
          const int lda = (trans == 0) ? n + 1 : k + 1;
          const int ldb = lda;
          const int ldc = n + 1;
          SyrkRig rig;
          if (!rig.Setup(tt, op, trans, uplo, n, k, lda, ldb, ldc,
                         200u + (uint64_t)op * 1000u + (uint64_t)t * 40u +
                             (uint64_t)trans * 6u + (uint64_t)uplo * 2u,
                         300u + (uint64_t)op * 1000u + (uint64_t)t * 40u +
                             (uint64_t)trans * 6u + (uint64_t)uplo * 2u,
                         400u + (uint64_t)op * 1000u + (uint64_t)t * 40u +
                             (uint64_t)trans * 6u + (uint64_t)uplo * 2u,
                         0.0)) {
            ++failures;
            continue;
          }
          ScalarStore al, be;
          if (TypeIsCplx(tt)) {
            al.Set(tt, 0.8, 0.5);
            be.Set(tt, -0.6, 0.9);
          } else {
            al.Set(tt, 1.3);
            be.Set(tt, 0.7);
          }
          const char* base = (op == 1) ? "syr2k_v2" : "syrkx";
          const char* base64 = (op == 1) ? "syr2k_v2_64" : "syrkx_64";
          const std::string sname = std::string("cublas") + TypeName(tt) + base;
          void* prod = ProdSym(sname.c_str());
          void* off = OffSym(sname.c_str());
          if (!prod || !off) { ++failures; continue; }

          const cublasStatus_t rc_p =
              CallL3V2B(tt, prod, h, uplo, trans, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda,
                        DPc(rig.bBuf.ptr), rig.ldb, be.Ptr(), DPw(rig.cBuf.ptr), rig.ldc);
          SyncDefault();
          std::vector<char> rawP(rig.c_elems * TypeElemSize(tt), 0);
          rig.cBuf.Get(rawP.data(), rawP.size());
          ++prod_calls;
          rig.ResetC();
          const cublasStatus_t rc_o =
              CallL3V2B(tt, off, h, uplo, trans, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda,
                        DPc(rig.bBuf.ptr), rig.ldb, be.Ptr(), DPw(rig.cBuf.ptr), rig.ldc);
          SyncDefault();
          std::vector<char> rawO(rig.c_elems * TypeElemSize(tt), 0);
          rig.cBuf.Get(rawO.data(), rawO.size());

          if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS) {
            ++failures;
            std::fprintf(stderr, "    [op%d %s trans%d uplo%d] rc 产物=%d 官方=%d\n", op,
                         TypeName(tt), trans, uplo, (int)rc_p, (int)rc_o);
            continue;
          }
          // A/B 只读。
          {
            std::vector<char> aAfter(rig.a_elems * TypeElemSize(tt), 0);
            std::vector<char> bAfter(rig.b_elems * TypeElemSize(tt), 0);
            rig.aBuf.Get(aAfter.data(), aAfter.size());
            rig.bBuf.Get(bAfter.data(), bAfter.size());
            if (aAfter != rig.aSrc || bAfter != rig.bSrc) {
              ++failures;
              std::fprintf(stderr, "    [op%d %s] A/B 被写（应只读）\n", op, TypeName(tt));
            }
          }

          const double rtol = TypeRtol(tt);
          const int ref_trans = (trans == 2) ? 1 : trans;
          if (TypeIsCplx(tt)) {
            const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
            const std::vector<std::complex<double>> srcB = DecodeCplx(tt, rig.bSrc, rig.b_elems);
            const std::vector<std::complex<double>> srcC = DecodeCplx(tt, rig.cSrc, rig.c_elems);
            const std::complex<double> alg(0.8, 0.5), bel(-0.6, 0.9);
            const std::vector<std::complex<double>> ref = SkRefCplx(
                op, ref_trans, n, k, rig.lda, rig.ldb, rig.ldc, alg, bel, true, srcA, srcB, srcC);
            const std::vector<std::complex<double>> gotP =
                ValidCplx(DecodeCplx(tt, rawP, rig.c_elems), n, rig.ldc, uplo);
            const std::vector<std::complex<double>> gotO =
                ValidCplx(DecodeCplx(tt, rawO, rig.c_elems), n, rig.ldc, uplo);
            const std::vector<std::complex<double>> refV = ValidCplx(ref, n, rig.ldc, uplo);
            const double eRef = RelErrCplx(gotP, refV);
            const double eOff = RelErrCplx(gotP, gotO);
            if (!(eRef <= rtol)) {
              ++failures;
              std::fprintf(stderr, "    [op%d %s trans%d uplo%d vs ref] e=%.3e\n", op, TypeName(tt),
                           trans, uplo, eRef);
            }
            if (!(eOff <= rtol)) {
              ++failures;
              std::fprintf(stderr, "    [op%d %s trans%d uplo%d vs off] e=%.3e\n", op, TypeName(tt),
                           trans, uplo, eOff);
            }
          } else {
            const std::vector<double> srcA = DecodeReal(tt, rig.aSrc, rig.a_elems);
            const std::vector<double> srcB = DecodeReal(tt, rig.bSrc, rig.b_elems);
            const std::vector<double> srcC = DecodeReal(tt, rig.cSrc, rig.c_elems);
            const std::vector<double> ref =
                SkRefReal(op, ref_trans, n, k, rig.lda, rig.ldb, rig.ldc, 1.3, 0.7, true, srcA,
                          srcB, srcC);
            const std::vector<double> gotP = ValidReal(DecodeReal(tt, rawP, rig.c_elems), n, rig.ldc, uplo);
            const std::vector<double> gotO = ValidReal(DecodeReal(tt, rawO, rig.c_elems), n, rig.ldc, uplo);
            const std::vector<double> refV = ValidReal(ref, n, rig.ldc, uplo);
            const double eRef = RelErrReal(gotP, refV);
            const double eOff = RelErrReal(gotP, gotO);
            if (!(eRef <= rtol)) {
              ++failures;
              std::fprintf(stderr, "    [op%d %s trans%d uplo%d vs ref] e=%.3e\n", op, TypeName(tt),
                           trans, uplo, eRef);
            }
            if (!(eOff <= rtol)) {
              ++failures;
              std::fprintf(stderr, "    [op%d %s trans%d uplo%d vs off] e=%.3e\n", op, TypeName(tt),
                           trans, uplo, eOff);
            }
          }

          // _64 与 v2 逐位 + 跨运行自洽。
          rig.ResetC();
          const std::string s64 = std::string("cublas") + TypeName(tt) + base64;
          void* prod64 = ProdSym(s64.c_str());
          if (!prod64) { ++failures; continue; }
          const cublasStatus_t rc_64 =
              CallL364B(tt, prod64, h, uplo, trans, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda,
                        DPc(rig.bBuf.ptr), rig.ldb, be.Ptr(), DPw(rig.cBuf.ptr), rig.ldc);
          SyncDefault();
          std::vector<char> raw64(rig.c_elems * TypeElemSize(tt), 0);
          rig.cBuf.Get(raw64.data(), raw64.size());
          ++prod_calls;
          if (rc_64 != CUBLAS_STATUS_SUCCESS || raw64 != rawP) {
            ++failures;
            std::fprintf(stderr, "    [op%d %s trans%d uplo%d] _64 与 v2 不逐位\n", op,
                         TypeName(tt), trans, uplo);
          }
          rig.ResetC();
          const cublasStatus_t rc_r =
              CallL3V2B(tt, prod, h, uplo, trans, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda,
                        DPc(rig.bBuf.ptr), rig.ldb, be.Ptr(), DPw(rig.cBuf.ptr), rig.ldc);
          SyncDefault();
          std::vector<char> rawR(rig.c_elems * TypeElemSize(tt), 0);
          rig.cBuf.Get(rawR.data(), rawR.size());
          ++prod_calls;
          if (rc_r != CUBLAS_STATUS_SUCCESS || rawR != rawP) {
            ++failures;
            std::fprintf(stderr, "    [op%d %s trans%d uplo%d] 跨运行不自洽\n", op, TypeName(tt),
                         trans, uplo);
          }
        }
      }
    }
  }

  const SyrkSnapshot snap = SnapshotHooks(hooks);
  const unsigned long long expect = (unsigned long long)prod_calls;
  if (snap.local != expect || snap.syr2k + snap.syrkx != expect || snap.ex != 0) {
    ++failures;
    std::fprintf(stderr, "    [op12 hooks] local=%llu syrk2k=%llu syrkx=%llu ex=%llu 期望 %llu\n",
                 snap.local, snap.syr2k, snap.syrkx, snap.ex, expect);
  }
  OffDestroy()(h);
  if (failures != 0) {
    std::fprintf(stderr, "    Syr2kSyrkxTolerance: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 6. DEVICE 指针模式 → 转发（hybrid 正常面 —— 非 EP）。ptrmode 探针官方 DEVICE
//    与 HOST 逐位一致 ×12 的套件内复核。断言：pointer_mode 拒绝计数 +1 + local
//    不动 + 产物输出 == 官方 DEVICE 输出逐位〔都是官方算的〕+ 官方 DEVICE ≡
//    官方 HOST 逐位（探针背书）+ 恢复 HOST 后本地上 again。
//    ⚠ DEVICE 用例 alpha/beta 设备缓冲（禁 host-stack 标量 —— 任务书红线）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSyrkFamily, PointerModeDeviceForward) {
  SyrkHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 4, k = 3;
  const int lda = n + 1, ldb = n + 1, ldc = n + 1;
  // 代表组合：S syrk / C syr2k / Z syrkx（类型×操作覆盖）。
  const int combos[3][2] = {{0, 0}, {2, 1}, {3, 2}};  // {type, op}
  for (int ci = 0; ci < 3; ++ci) {
    const SyrkTestType tt = static_cast<SyrkTestType>(combos[ci][0]);
    const int op = combos[ci][1];
    SyrkRig rig;
    if (!rig.Setup(tt, op, 0, 0, n, k, lda, ldb, ldc,
                   700u + (uint64_t)ci * 10u, 701u + (uint64_t)ci * 10u, 702u + (uint64_t)ci * 10u,
                   0.0)) {
      ++failures;
      continue;
    }
    ScalarStore al, be;
    if (TypeIsCplx(tt)) {
      al.Set(tt, 0.8, 0.5);
      be.Set(tt, -0.6, 0.9);
    } else {
      al.Set(tt, 1.3);
      be.Set(tt, 0.7);
    }
    const char* base = (op == 0) ? "syrk_v2" : (op == 1) ? "syr2k_v2" : "syrkx";
    const std::string sname = std::string("cublas") + TypeName(tt) + base;
    void* prod = ProdSym(sname.c_str());
    void* off = OffSym(sname.c_str());
    if (!prod || !off) { ++failures; continue; }

    // 标量设备缓冲（DEVICE 模式 —— ⚠ 禁 host-stack）。
    DevBuf alDev, beDev;
    const size_t scalar_bytes = TypeElemSize(tt);
    if (!alDev.Put(al.Ptr(), scalar_bytes) || !beDev.Put(be.Ptr(), scalar_bytes)) {
      ++failures;
      continue;
    }

    // HOST 跑（产物本地）。
    const SyrkSnapshot before = SnapshotHooks(hooks);
    std::vector<char> rawH(rig.c_elems * TypeElemSize(tt), 0);
    {
      const cublasStatus_t rc = (op == 0)
          ? CallL3V2(tt, prod, h, 0, 0, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda, be.Ptr(),
                     DPw(rig.cBuf.ptr), rig.ldc)
          : CallL3V2B(tt, prod, h, 0, 0, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda,
                      DPc(rig.bBuf.ptr), rig.ldb, be.Ptr(), DPw(rig.cBuf.ptr), rig.ldc);
      SyncDefault();
      rig.cBuf.Get(rawH.data(), rawH.size());
      if (rc != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    }
    const SyrkSnapshot afterHost = SnapshotHooks(hooks);
    if (afterHost.local != before.local + 1) {
      ++failures;
      std::fprintf(stderr, "    [ptrmode %s op%d] HOST 本地方钩子 Δ 异常\n", TypeName(tt), op);
    }

    // 设 handle = DEVICE 模式（⚠ 必须先设模式 —— 产物按 handle 模式准入；
    // alpha/beta 设备指针仅在 DEVICE 模式下传入 —— HOST 模式传设备指针 =
    // 宿主解引用设备地址 = UB，禁）。
    if (OffSetPointerMode()(h, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS) {
      ++failures;
      continue;
    }
    rig.ResetC();
    const cublasStatus_t rc_dev2 = (op == 0)
        ? CallL3V2(tt, prod, h, 0, 0, n, k, DPc(alDev.ptr), DPc(rig.aBuf.ptr), rig.lda,
                   DPc(beDev.ptr), DPw(rig.cBuf.ptr), rig.ldc)
        : CallL3V2B(tt, prod, h, 0, 0, n, k, DPc(alDev.ptr), DPc(rig.aBuf.ptr), rig.lda,
                    DPc(rig.bBuf.ptr), rig.ldb, DPc(beDev.ptr), DPw(rig.cBuf.ptr), rig.ldc);
    SyncDefault();
    std::vector<char> rawDev(rig.c_elems * TypeElemSize(tt), 0);
    rig.cBuf.Get(rawDev.data(), rawDev.size());

    // 官方 DEVICE 跑（独立缓冲）。
    rig.ResetC();
    const cublasStatus_t rc_offdev = (op == 0)
        ? CallL3V2(tt, off, h, 0, 0, n, k, DPc(alDev.ptr), DPc(rig.aBuf.ptr), rig.lda,
                   DPc(beDev.ptr), DPw(rig.cBuf.ptr), rig.ldc)
        : CallL3V2B(tt, off, h, 0, 0, n, k, DPc(alDev.ptr), DPc(rig.aBuf.ptr), rig.lda,
                    DPc(rig.bBuf.ptr), rig.ldb, DPc(beDev.ptr), DPw(rig.cBuf.ptr), rig.ldc);
    SyncDefault();
    std::vector<char> rawOffDev(rig.c_elems * TypeElemSize(tt), 0);
    rig.cBuf.Get(rawOffDev.data(), rawOffDev.size());

    // ⚠ 顺序硬约束：官方 HOST 跑必须在**恢复 HOST 模式之后** —— handle 仍是
    // DEVICE 时传 host 标量指针 = 官方按设备地址读 = 非法地址 → 上下文污染
    // （SA-0129 首跑实证：级联打挂后续所有 GPU 测试）。
    // 恢复 HOST。
    OffSetPointerMode()(h, CUBLAS_POINTER_MODE_HOST);

    // 官方 HOST 跑（独立缓冲 + host 标量）—— 「官方 DEVICE ≡ 官方 HOST 逐位」
    // （ptrmode 探针背书）的套件内复核。
    rig.ResetC();
    const cublasStatus_t rc_offhost = (op == 0)
        ? CallL3V2(tt, off, h, 0, 0, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda, be.Ptr(),
                   DPw(rig.cBuf.ptr), rig.ldc)
        : CallL3V2B(tt, off, h, 0, 0, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda,
                    DPc(rig.bBuf.ptr), rig.ldb, be.Ptr(), DPw(rig.cBuf.ptr), rig.ldc);
    SyncDefault();
    std::vector<char> rawOffHost(rig.c_elems * TypeElemSize(tt), 0);
    rig.cBuf.Get(rawOffHost.data(), rawOffHost.size());

    const SyrkSnapshot afterDev = SnapshotHooks(hooks);
    // 断言 1：DEVICE 跑 → 转发（pointer_mode +1、local 不动）。
    if (afterDev.local != afterHost.local ||
        afterDev.reject[kSyrkRejectPointerMode] !=
            afterHost.reject[kSyrkRejectPointerMode] + 1) {
      ++failures;
      std::fprintf(stderr,
                   "    [ptrmode %s op%d] DEVICE 转发计数异常 local %llu→%llu pointer_mode %llu→%llu\n",
                   TypeName(tt), op, afterHost.local, afterDev.local,
                   afterHost.reject[kSyrkRejectPointerMode],
                   afterDev.reject[kSyrkRejectPointerMode]);
    }
    // 断言 2：产物 DEVICE 输出 == 官方 DEVICE 输出逐位（都是官方算的）。
    if (rc_dev2 != rc_offdev || rawDev != rawOffDev) {
      ++failures;
      std::fprintf(stderr, "    [ptrmode %s op%d] 产物 DEVICE ≠ 官方 DEVICE（rc %d vs %d）\n",
                   TypeName(tt), op, (int)rc_dev2, (int)rc_offdev);
    }
    // 断言 3：官方 DEVICE ≡ 官方 HOST 逐位（ptrmode 探针背书的套件内复核 ——
    // ⚠ 对照两侧都是官方；产物本地内核 vs 官方只走容差，不逐位）。
    if (rc_offdev != rc_offhost || rawOffDev != rawOffHost) {
      ++failures;
      std::fprintf(stderr, "    [ptrmode %s op%d] 官方 DEVICE ≢ HOST（探针背书失效？）\n",
                   TypeName(tt), op);
    }
    // 断言 4：恢复 HOST 后本地上 again（local 再 +1）且输出 == HOST 输出。
    rig.ResetC();
    const cublasStatus_t rc_h2 = (op == 0)
        ? CallL3V2(tt, prod, h, 0, 0, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda, be.Ptr(),
                   DPw(rig.cBuf.ptr), rig.ldc)
        : CallL3V2B(tt, prod, h, 0, 0, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda,
                    DPc(rig.bBuf.ptr), rig.ldb, be.Ptr(), DPw(rig.cBuf.ptr), rig.ldc);
    SyncDefault();
    std::vector<char> rawH2(rig.c_elems * TypeElemSize(tt), 0);
    rig.cBuf.Get(rawH2.data(), rawH2.size());
    const SyrkSnapshot afterH2 = SnapshotHooks(hooks);
    if (afterH2.local != afterDev.local + 1 || rc_h2 != CUBLAS_STATUS_SUCCESS || rawH2 != rawH) {
      ++failures;
      std::fprintf(stderr, "    [ptrmode %s op%d] 恢复 HOST 后本地异常\n", TypeName(tt), op);
    }
  }
  OffDestroy()(h);
  if (failures != 0) {
    std::fprintf(stderr, "    PointerModeDeviceForward: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 7. 退化路由（探针实证官方健康 → 转发 + 计数 + rc 一致 + local 不动）。
//    **排除**：nullA/nullB（官方 rc=0 + 异步 fault 700 污染上下文 —— §9.2.1#3 +
//    LU/QR 坑#4；隔离探针 deg_* 覆盖）。混叠 ca/cb：官方静默损坏 → 转发忠实，
//    产物输出 == 官方输出逐位〔都是官方算的〕。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSyrkFamily, ForwardDegenerateRouting) {
  SyrkHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  // 退化参数描述（⚠ 枚举直传不钳制 —— SA-0126 坑#2：uplo/trans 直接 cast 原值）。
  struct DegCase {
    const char* what;
    int op;             // 0=syrk 1=syr2k
    SyrkTestType type;
    int n, k, uplo, trans, lda, ldb, ldc;
    int null_handle, null_alpha, null_beta, null_C, beta_zero;
    int c_equals_a, c_equals_b;
    int expected_reason;
  };
  const int NR = opencuda::cublas::kSyrkRejectReasonCount;
  (void)NR;
  std::vector<DegCase> cases = {
      // {what, op, type, n, k, uplo, trans, lda, ldb, ldc, nh, na, nb, nC, b0, cea, ceb, reason}
      {"n0", 0, kST, 0, 3, 0, 0, 5, 0, 5, 0, 0, 0, 0, 0, 0, 0, kSyrkRejectShapeNonPositive},
      {"k0", 0, kST, 4, 0, 0, 0, 5, 0, 5, 0, 0, 0, 0, 0, 0, 0, kSyrkRejectShapeNonPositive},
      {"nneg", 0, kST, -1, 3, 0, 0, 5, 0, 5, 0, 0, 0, 0, 0, 0, 0, kSyrkRejectShapeNonPositive},
      {"kneg", 0, kST, 4, -1, 0, 0, 5, 0, 5, 0, 0, 0, 0, 0, 0, 0, kSyrkRejectShapeNonPositive},
      {"uplofull", 0, kST, 4, 3, 2, 0, 5, 0, 5, 0, 0, 0, 0, 0, 0, 0, kSyrkRejectUploInvalid},
      {"uplo7", 0, kST, 4, 3, 7, 0, 5, 0, 5, 0, 0, 0, 0, 0, 0, 0, kSyrkRejectUploInvalid},
      {"trans7", 0, kST, 4, 3, 0, 7, 5, 0, 5, 0, 0, 0, 0, 0, 0, 0, kSyrkRejectTransInvalid},
      {"ldaNsma", 0, kST, 4, 3, 0, 0, 3, 0, 5, 0, 0, 0, 0, 0, 0, 0, kSyrkRejectLeadingDim},
      {"ldaTsma", 0, kST, 4, 3, 0, 1, 2, 0, 5, 0, 0, 0, 0, 0, 0, 0, kSyrkRejectLeadingDim},
      {"ldcsma", 0, kST, 4, 3, 0, 0, 5, 0, 3, 0, 0, 0, 0, 0, 0, 0, kSyrkRejectLeadingDim},
      {"ldbsma", 1, kST, 4, 3, 0, 0, 5, 3, 5, 0, 0, 0, 0, 0, 0, 0, kSyrkRejectLeadingDim},
      {"nullhandle", 0, kST, 4, 3, 0, 0, 5, 0, 5, 1, 0, 0, 0, 0, 0, 0, kSyrkRejectNullHandle},
      {"nullalpha", 0, kST, 4, 3, 0, 0, 5, 0, 5, 0, 1, 0, 0, 0, 0, 0, kSyrkRejectNullPointer},
      {"nullbeta", 0, kST, 4, 3, 0, 0, 5, 0, 5, 0, 0, 1, 0, 0, 0, 0, kSyrkRejectNullPointer},
      {"nullC", 0, kST, 4, 3, 0, 0, 5, 0, 5, 0, 0, 0, 1, 0, 0, 0, kSyrkRejectNullPointer},
      {"nullCb0", 0, kST, 4, 3, 0, 0, 5, 0, 5, 0, 0, 0, 1, 1, 0, 0, kSyrkRejectNullPointer},
      {"alias_ca", 0, kST, 4, 3, 0, 0, 5, 0, 5, 0, 0, 0, 0, 0, 1, 0, kSyrkRejectAliasing},
      {"alias_cb", 1, kST, 4, 3, 0, 0, 5, 5, 5, 0, 0, 0, 0, 0, 0, 1, kSyrkRejectAliasing},
      // 类型/操作抽查（准入链类型无关性）。
      {"uplo7_C", 0, kCT, 4, 3, 7, 0, 5, 0, 5, 0, 0, 0, 0, 0, 0, 0, kSyrkRejectUploInvalid},
      {"nullC_C", 0, kCT, 4, 3, 0, 0, 5, 0, 5, 0, 0, 0, 1, 0, 0, 0, kSyrkRejectNullPointer},
      {"uplo7_syr2k", 1, kST, 4, 3, 7, 0, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, kSyrkRejectUploInvalid},
  };

  for (const DegCase& dc : cases) {
    // 安全缓冲（64 元素/矩阵 —— n,k ≤ 4、lda ≥ 1 时最大索引 « 64；坑#4 守护）。
    const int cap = 64;
    std::vector<double> Aval((size_t)cap, 1.0), Bval((size_t)cap, 1.0), Cval((size_t)cap, 0.5);
    DevBuf aBuf, bBuf, cBuf;
    const bool cplx = TypeIsCplx(dc.type);
    std::vector<char> aRaw, bRaw, cRaw;
    if (cplx) {
      std::vector<std::complex<double>> Ac((size_t)cap, {1.0, 0.0}), Bc((size_t)cap, {1.0, 0.0}),
          Cc((size_t)cap, {0.5, 0.5});
      aRaw = PackCplx(dc.type, Ac);
      bRaw = PackCplx(dc.type, Bc);
      cRaw = PackCplx(dc.type, Cc);
    } else {
      aRaw = PackReal(dc.type, Aval);
      bRaw = PackReal(dc.type, Bval);
      cRaw = PackReal(dc.type, Cval);
    }
    if (!aBuf.Put(aRaw.data(), aRaw.size()) || !cBuf.Put(cRaw.data(), cRaw.size())) {
      ++failures;
      continue;
    }
    if (dc.op != 0 && !bBuf.Put(bRaw.data(), bRaw.size())) { ++failures; continue; }
    ScalarStore al, be;
    al.Set(dc.type, 1.0);
    be.Set(dc.type, dc.beta_zero ? 0.0 : 1.0);
    const char* base = (dc.op == 0) ? "syrk_v2" : "syr2k_v2";
    const std::string sname = std::string("cublas") + TypeName(dc.type) + base;
    void* prod = ProdSym(sname.c_str());
    void* off = OffSym(sname.c_str());
    if (!prod || !off) { ++failures; continue; }

    const cublasHandle_t ph = dc.null_handle ? nullptr : h;
    const void* pa = dc.null_alpha ? nullptr : al.Ptr();
    const void* pb = dc.null_beta ? nullptr : be.Ptr();
    void* pc = dc.null_C ? nullptr : DPw(cBuf.ptr);
    const void* pA = DPc(aBuf.ptr);
    const void* pB = (dc.op != 0) ? DPc(bBuf.ptr) : nullptr;
    if (dc.c_equals_a) pc = DPw(aBuf.ptr);              // C == A 混叠
    if (dc.c_equals_b && dc.op != 0) pc = DPw(bBuf.ptr);  // C == B 混叠

    // 产物调用。
    const SyrkSnapshot before = SnapshotHooks(hooks);
    const cublasStatus_t rc_prod = (dc.op == 0)
        ? CallL3V2(dc.type, prod, ph, dc.uplo, dc.trans, dc.n, dc.k, pa, pA, dc.lda, pb, pc,
                   dc.ldc)
        : CallL3V2B(dc.type, prod, ph, dc.uplo, dc.trans, dc.n, dc.k, pa, pA, dc.lda, pB, dc.ldb,
                    pb, pc, dc.ldc);
    SyncDefault();
    // 产物输出读回 —— ⚠ 混叠 case 输出落在 A/B 缓冲（C==A/B），不是 cBuf。
    std::vector<char> rawProd((size_t)cap * TypeElemSize(dc.type), 0);
    if (dc.c_equals_a) {
      aBuf.Get(rawProd.data(), rawProd.size());
    } else if (dc.c_equals_b && dc.op != 0) {
      bBuf.Get(rawProd.data(), rawProd.size());
    } else {
      cBuf.Get(rawProd.data(), rawProd.size());
    }

    // 官方调用（独立 C 缓冲；⚠ 混叠 case 需**重传新鲜输入** —— 产物转发的官方
    // 调用已损坏 aBuf/bBuf，对照必须同一起点）。
    DevBuf cBuf2;
    std::vector<char> rawOff((size_t)cap * TypeElemSize(dc.type), 0);
    cublasStatus_t rc_off = CUBLAS_STATUS_SUCCESS;
    if (dc.c_equals_a) {
      aBuf.Put(aRaw.data(), aRaw.size());  // 新鲜 A
    } else if (dc.c_equals_b && dc.op != 0) {
      bBuf.Put(bRaw.data(), bRaw.size());  // 新鲜 B
    }
    if (cBuf2.Put(cRaw.data(), cRaw.size())) {
      void* pc2 = dc.null_C ? nullptr : DPw(cBuf2.ptr);  // ⚠ 官方调用镜像 null_C
      if (dc.c_equals_a) pc2 = DPw(aBuf.ptr);
      if (dc.c_equals_b && dc.op != 0) pc2 = DPw(bBuf.ptr);
      rc_off = (dc.op == 0)
          ? CallL3V2(dc.type, off, ph, dc.uplo, dc.trans, dc.n, dc.k, pa, pA, dc.lda, pb, pc2,
                     dc.ldc)
          : CallL3V2B(dc.type, off, ph, dc.uplo, dc.trans, dc.n, dc.k, pa, pA, dc.lda, pB, dc.ldb,
                      pb, pc2, dc.ldc);
      SyncDefault();
      if (dc.c_equals_a) {
        aBuf.Get(rawOff.data(), rawOff.size());
      } else if (dc.c_equals_b && dc.op != 0) {
        bBuf.Get(rawOff.data(), rawOff.size());
      } else {
        cBuf2.Get(rawOff.data(), rawOff.size());
      }
    }

    // 断言 1：rc 一致（产物转发 == 官方）。
    if (rc_prod != rc_off) {
      ++failures;
      std::fprintf(stderr, "    [deg %s] rc 产物=%d 官方=%d（应一致）\n", dc.what, (int)rc_prod,
                   (int)rc_off);
    }
    // 断言 2：转发计数（期望 reason +1；local 不动）。
    const SyrkSnapshot after = SnapshotHooks(hooks);
    if (after.local != before.local) {
      ++failures;
      std::fprintf(stderr, "    [deg %s] local 动了（%llu→%llu —— 应转发）\n", dc.what,
                   before.local, after.local);
    }
    if (after.reject[dc.expected_reason] != before.reject[dc.expected_reason] + 1) {
      ++failures;
      std::fprintf(stderr, "    [deg %s] reason %d 计数 %llu→%llu（应 +1）\n", dc.what,
                   dc.expected_reason, before.reject[dc.expected_reason],
                   after.reject[dc.expected_reason]);
    }
    // 断言 3：产物输出 == 官方输出逐位（都是官方算的 —— 转发忠实；含混叠的官方
    // 静默损坏〔两边都损坏 → 逐位一致〕与 k0 的 βC 语义）。
    if (rawProd != rawOff) {
      ++failures;
      std::fprintf(stderr, "    [deg %s] 产物输出 ≠ 官方输出（应逐位 —— 都是官方算的）\n",
                   dc.what);
    }
  }
  OffDestroy()(h);
  if (failures != 0) {
    std::fprintf(stderr, "    ForwardDegenerateRouting: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 8. v1 legacy 语义（仅 syrk/syr2k 8 个 —— syrkx 无 v1）。char 语义 vs CPU 参考
//    （**值不调官方 v1** —— 沿 SA-0120 纪律；探针实证 v1 不毒化 poison_clean=1
//    ×24）；大小写（'L'/'N'/'U'/'T'）同语义（v1U 探针 ×8 命中）；非法 char →
//    转发官方 XERBLA no-op（探针实证健康 C 不变）→ C 不变 + 计数。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSyrkFamily, V1LegacySemantics) {
  SyrkHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  hooks.reset();
  int failures = 0;
  int prod_calls = 0;

  const int n = 4, k = 3;
  for (int op = 0; op <= 1; ++op) {  // 0=syrk 1=syr2k（syrkx 无 v1）
    for (int t = 0; t < 4; ++t) {
      const SyrkTestType tt = static_cast<SyrkTestType>(t);
      for (int uplo_i = 0; uplo_i < 2; ++uplo_i) {
        for (int trans_i = 0; trans_i < 2; ++trans_i) {
          const int lda = (trans_i == 0) ? n + 1 : k + 1;
          const int ldb = lda;
          const int ldc = n + 1;
          SyrkRig rig;
          if (!rig.Setup(tt, op, trans_i, uplo_i, n, k, lda, ldb, ldc,
                         800u + (uint64_t)op * 100u + (uint64_t)t * 10u + (uint64_t)uplo_i * 2u +
                             (uint64_t)trans_i,
                         801u + (uint64_t)op * 100u + (uint64_t)t * 10u + (uint64_t)uplo_i * 2u +
                             (uint64_t)trans_i,
                         802u + (uint64_t)op * 100u + (uint64_t)t * 10u + (uint64_t)uplo_i * 2u +
                             (uint64_t)trans_i,
                         0.0)) {
            ++failures;
            continue;
          }
          ScalarStore al, be;
          if (TypeIsCplx(tt)) {
            al.Set(tt, 0.8, 0.5);
            be.Set(tt, -0.6, 0.9);
          } else {
            al.Set(tt, 1.3);
            be.Set(tt, 0.7);
          }
          const char* base = (op == 0) ? "syrk" : "syr2k";
          const std::string sname = std::string("cublas") + TypeName(tt) + base;
          void* prod = ProdSym(sname.c_str());
          if (!prod) { ++failures; continue; }

          // 小写 char（'l'/'n' 或 'u'/'t'）。
          const char uc = (uplo_i == 0) ? 'l' : 'u';
          const char tc = (trans_i == 0) ? 'n' : 't';
          // 产物 v1。
          if (op == 0) {
            CallSyrkV1(tt, prod, uc, tc, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda, be.Ptr(),
                       DPw(rig.cBuf.ptr), rig.ldc);
          } else {
            CallSyr2kV1(tt, prod, uc, tc, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda,
                        DPc(rig.bBuf.ptr), rig.ldb, be.Ptr(), DPw(rig.cBuf.ptr), rig.ldc);
          }
          SyncDefault();
          std::vector<char> rawP(rig.c_elems * TypeElemSize(tt), 0);
          rig.cBuf.Get(rawP.data(), rawP.size());
          ++prod_calls;

          // vs CPU 参考（容差；语义钉死 —— 无共轭）。
          const double rtol = TypeRtol(tt);
          if (TypeIsCplx(tt)) {
            const std::vector<std::complex<double>> srcA = DecodeCplx(tt, rig.aSrc, rig.a_elems);
            const std::vector<std::complex<double>> srcB =
                (op != 0) ? DecodeCplx(tt, rig.bSrc, rig.b_elems) : srcA;
            const std::vector<std::complex<double>> srcC = DecodeCplx(tt, rig.cSrc, rig.c_elems);
            const std::complex<double> alg(0.8, 0.5), bel(-0.6, 0.9);
            const std::vector<std::complex<double>> ref =
                SkRefCplx(op, trans_i, n, k, rig.lda, rig.ldb, rig.ldc, alg, bel, true, srcA,
                          srcB, srcC);
            const double e = RelErrCplx(ValidCplx(DecodeCplx(tt, rawP, rig.c_elems), n, rig.ldc,
                                                  uplo_i),
                                        ValidCplx(ref, n, rig.ldc, uplo_i));
            if (!(e <= rtol)) {
              ++failures;
              std::fprintf(stderr, "    [v1 %s op%d uplo%d trans%d vs ref] e=%.3e\n", TypeName(tt),
                           op, uplo_i, trans_i, e);
            }
          } else {
            const std::vector<double> srcA = DecodeReal(tt, rig.aSrc, rig.a_elems);
            const std::vector<double> srcB =
                (op != 0) ? DecodeReal(tt, rig.bSrc, rig.b_elems) : srcA;
            const std::vector<double> srcC = DecodeReal(tt, rig.cSrc, rig.c_elems);
            const std::vector<double> ref =
                SkRefReal(op, trans_i, n, k, rig.lda, rig.ldb, rig.ldc, 1.3, 0.7, true, srcA,
                          srcB, srcC);
            const double e = RelErrReal(
                ValidReal(DecodeReal(tt, rawP, rig.c_elems), n, rig.ldc, uplo_i),
                ValidReal(ref, n, rig.ldc, uplo_i));
            if (!(e <= rtol)) {
              ++failures;
              std::fprintf(stderr, "    [v1 %s op%d uplo%d trans%d vs ref] e=%.3e\n", TypeName(tt),
                           op, uplo_i, trans_i, e);
            }
          }

          // 大写 char（'L'/'N' 等）→ 与小写**逐位一致**（大小写全接受 —— v1U 探针）。
          rig.ResetC();
          const char ucU = (uplo_i == 0) ? 'L' : 'U';
          const char tcU = (trans_i == 0) ? 'N' : 'T';
          if (op == 0) {
            CallSyrkV1(tt, prod, ucU, tcU, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda, be.Ptr(),
                       DPw(rig.cBuf.ptr), rig.ldc);
          } else {
            CallSyr2kV1(tt, prod, ucU, tcU, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda,
                        DPc(rig.bBuf.ptr), rig.ldb, be.Ptr(), DPw(rig.cBuf.ptr), rig.ldc);
          }
          SyncDefault();
          std::vector<char> rawU(rig.c_elems * TypeElemSize(tt), 0);
          rig.cBuf.Get(rawU.data(), rawU.size());
          ++prod_calls;
          if (rawU != rawP) {
            ++failures;
            std::fprintf(stderr, "    [v1 %s op%d] 大写 char 与小写不逐位\n", TypeName(tt), op);
          }
        }
      }
    }
  }

  // 非法 char（'x'）→ 转发官方 XERBLA no-op → C 不变 + reason 计数 + local 不动。
  {
    const int lda = 5, ldb = 5, ldc = 5;
    SyrkRig rig;
    if (!rig.Setup(kST, 0, 0, 0, 4, 3, lda, ldb, ldc, 850u, 851u, 852u, 0.0)) {
      ++failures;
    } else {
      ScalarStore al, be;
      al.Set(kST, 1.0);
      be.Set(kST, 1.0);
      void* prod = ProdSym("cublasSsyrk");
      const SyrkSnapshot before = SnapshotHooks(hooks);
      // uplo='x'（非法）→ uplo_invalid。
      CallSyrkV1(kST, prod, 'x', 'n', 4, 3, al.Ptr(), DPc(rig.aBuf.ptr), lda, be.Ptr(),
                 DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> rawX(rig.c_elems * TypeElemSize(kST), 0);
      rig.cBuf.Get(rawX.data(), rawX.size());
      const SyrkSnapshot afterX = SnapshotHooks(hooks);
      if (rawX != rig.cSrc) {
        ++failures;
        std::fprintf(stderr, "    [v1deg uplo_x] C 被写（应 XERBLA no-op 不变）\n");
      }
      if (afterX.local != before.local ||
          afterX.reject[kSyrkRejectUploInvalid] != before.reject[kSyrkRejectUploInvalid] + 1) {
        ++failures;
        std::fprintf(stderr, "    [v1deg uplo_x] 计数异常\n");
      }
      // trans='x'（非法）→ trans_invalid。
      rig.ResetC();
      const SyrkSnapshot before2 = SnapshotHooks(hooks);
      CallSyrkV1(kST, prod, 'l', 'x', 4, 3, al.Ptr(), DPc(rig.aBuf.ptr), lda, be.Ptr(),
                 DPw(rig.cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> rawX2(rig.c_elems * TypeElemSize(kST), 0);
      rig.cBuf.Get(rawX2.data(), rawX2.size());
      const SyrkSnapshot afterX2 = SnapshotHooks(hooks);
      if (rawX2 != rig.cSrc) {
        ++failures;
        std::fprintf(stderr, "    [v1deg trans_x] C 被写（应 XERBLA no-op 不变）\n");
      }
      if (afterX2.local != before2.local ||
          afterX2.reject[kSyrkRejectTransInvalid] != before2.reject[kSyrkRejectTransInvalid] + 1) {
        ++failures;
        std::fprintf(stderr, "    [v1deg trans_x] 计数异常\n");
      }
    }
  }

  // 钩子 Δ：valid 调用 local +1（syrk/syr2k 分操作计数）。
  const SyrkSnapshot snap = SnapshotHooks(hooks);
  // 每 (op, type, uplo, trans) 组合 2 次（小写 + 大写）× 2 op × 4 type × 2 × 2 = 64；
  // 另加 2 次非法（转发不计数）。
  const unsigned long long expect_valid = 64;
  if (snap.local != expect_valid || snap.syrk != 32 || snap.syr2k != 32) {
    ++failures;
    std::fprintf(stderr, "    [v1 hooks] local=%llu syrk=%llu syrk2k=%llu 期望 64/32/32\n",
                 snap.local, snap.syrk, snap.syr2k);
  }
  (void)prod_calls;
  if (failures != 0) {
    std::fprintf(stderr, "    V1LegacySemantics: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 9. Ex/3mEx 路由（(C_32F,C_32F) → 本地 ≡ Csyrk_v2 逐位〔同内核路径〕+ 容差；
//    (C_8I,C_32F)/(R_32F,C_32F)/(C_32F,R_32F) → 转发 + ex_type 计数 + rc 一致
//    〔官方不支持组合 rc=15 NOT_SUPPORTED〕；3mEx 本地 vs 官方 3m 容差
//    〔Karatsuba 差 ~1e-7 —— ex_3m_c32f 探针〕；Ex_64 ≡ Ex 逐位〔同内核〕）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSyrkFamily, ExTypeCombinationRouting) {
  SyrkHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 4, k = 3;
  const int lda = n + 1, ldc = n + 1;
  // C_32F 输入（cuComplex 缓冲）。
  SyrkRig rig;
  if (!rig.Setup(kCT, 0, 0, 0, n, k, lda, 0, ldc, 900u, 0, 901u, 0.0)) { ++failures; }
  ScalarStore al, be;
  al.Set(kCT, 0.8, 0.5);
  be.Set(kCT, -0.6, 0.9);
  const cuComplex* alpha_c = reinterpret_cast<const cuComplex*>(al.Ptr());
  const cuComplex* beta_c = reinterpret_cast<const cuComplex*>(be.Ptr());

  void* prodEx = ProdSym("cublasCsyrkEx");
  void* prodEx64 = ProdSym("cublasCsyrkEx_64");
  void* prod3m = ProdSym("cublasCsyrk3mEx");
  void* prodV2 = ProdSym("cublasCsyrk_v2");
  void* offEx = OffSym("cublasCsyrkEx");
  void* offEx64 = OffSym("cublasCsyrkEx_64");
  void* off3m = OffSym("cublasCsyrk3mEx");
  if (!prodEx || !prodEx64 || !prod3m || !prodV2 || !offEx || !offEx64 || !off3m) {
    ++failures;
  }

  if (!failures) {
    // ── 1. (C_32F, C_32F) → 本地：ex+1/c+1/local+1；vs 官方容差；vs 产物 v2 逐位。
    {
      const SyrkSnapshot before = SnapshotHooks(hooks);
      std::vector<char> rawEx(rig.c_elems * TypeElemSize(kCT), 0);
      const cublasStatus_t rc =
          CallEx(prodEx, h, 0, 0, n, k, alpha_c, DPc(rig.aBuf.ptr), CUDA_C_32F, lda, beta_c,
                 DPw(rig.cBuf.ptr), CUDA_C_32F, ldc);
      SyncDefault();
      rig.cBuf.Get(rawEx.data(), rawEx.size());
      const SyrkSnapshot after = SnapshotHooks(hooks);
      if (rc != CUBLAS_STATUS_SUCCESS) { ++failures; }
      // Ex → op 计数 = ex（非 syrk）+ 类型 c + local。
      if (after.local != before.local + 1 || after.ex != before.ex + 1 ||
          after.c != before.c + 1 || after.syrk != before.syrk) {
        ++failures;
        std::fprintf(stderr, "    [ex c32f] 本地计数异常\n");
      }
      // vs 官方 Ex 容差。
      rig.ResetC();
      std::vector<char> rawOff(rig.c_elems * TypeElemSize(kCT), 0);
      const cublasStatus_t rcOff =
          CallEx(offEx, h, 0, 0, n, k, alpha_c, DPc(rig.aBuf.ptr), CUDA_C_32F, lda, beta_c,
                 DPw(rig.cBuf.ptr), CUDA_C_32F, ldc);
      SyncDefault();
      rig.cBuf.Get(rawOff.data(), rawOff.size());
      if (rcOff != CUBLAS_STATUS_SUCCESS) { ++failures; }
      const std::vector<std::complex<double>> got = DecodeCplx(kCT, rawEx, rig.c_elems);
      const std::vector<std::complex<double>> gotO = DecodeCplx(kCT, rawOff, rig.c_elems);
      const double e = RelErrCplx(ValidCplx(got, n, rig.ldc, 0), ValidCplx(gotO, n, rig.ldc, 0));
      if (!(e <= TypeRtol(kCT))) {
        ++failures;
        std::fprintf(stderr, "    [ex c32f vs off] e=%.3e\n", e);
      }
      // vs 产物 Csyrk_v2 逐位（同内核路径 —— 自洽）。
      rig.ResetC();
      std::vector<char> rawV2(rig.c_elems * TypeElemSize(kCT), 0);
      const cublasStatus_t rcV2 =
          CallL3V2(kCT, prodV2, h, 0, 0, n, k, al.Ptr(), DPc(rig.aBuf.ptr), rig.lda, be.Ptr(),
                   DPw(rig.cBuf.ptr), rig.ldc);
      SyncDefault();
      rig.cBuf.Get(rawV2.data(), rawV2.size());
      if (rcV2 != CUBLAS_STATUS_SUCCESS || rawV2 != rawEx) {
        ++failures;
        std::fprintf(stderr, "    [ex c32f vs 产物 v2] 不逐位（同内核路径应一致）\n");
      }
      // Ex_64 ≡ Ex 逐位（同内核）。
      rig.ResetC();
      std::vector<char> rawE64(rig.c_elems * TypeElemSize(kCT), 0);
      const cublasStatus_t rcE64 =
          CallEx64(prodEx64, h, 0, 0, n, k, alpha_c, DPc(rig.aBuf.ptr), CUDA_C_32F, lda, beta_c,
                   DPw(rig.cBuf.ptr), CUDA_C_32F, ldc);
      SyncDefault();
      rig.cBuf.Get(rawE64.data(), rawE64.size());
      if (rcE64 != CUBLAS_STATUS_SUCCESS || rawE64 != rawEx) {
        ++failures;
        std::fprintf(stderr, "    [ex 64 vs ex] 不逐位（同内核路径应一致）\n");
      }
    }
    // ── 2. (C_8I, C_32F) → 转发 + ex_type 计数 + rc 一致 + 输出 == 官方逐位。
    {
      // int8 interleaved (re,im) 输入（布局已探针钉死 —— 转发忠实性检查用）。
      // ⚠ 产物/官方各用**独立新鲜 A 缓冲**（官方 C_8I 路径是否写 A 未探针 ——
      // 独立缓冲使两次调用同起点，比对与 A 写语义无关）。
      const size_t nelem_store = (size_t)lda * k;
      std::vector<int8_t> raw8(2 * nelem_store, 0);
      for (size_t e = 0; e < nelem_store; ++e) {
        raw8[2 * e] = (int8_t)((int)(e % 5) - 2);
        raw8[2 * e + 1] = (int8_t)((int)((e * 3) % 5) - 2);
      }
      DevBuf a8Prod, a8Off;
      if (!a8Prod.Put(raw8.data(), raw8.size()) || !a8Off.Put(raw8.data(), raw8.size())) {
        ++failures;
      }
      // ⚠ ResetC：cBuf 残留上一节输出 —— β≠0 会读 stale C 污染对照（首跑教训）。
      rig.ResetC();
      const SyrkSnapshot before = SnapshotHooks(hooks);
      std::vector<char> rawP(rig.c_elems * TypeElemSize(kCT), 0);
      const cublasStatus_t rcP =
          CallEx(prodEx, h, 0, 0, n, k, alpha_c, DPc(a8Prod.ptr), CUDA_C_8I, lda, beta_c,
                 DPw(rig.cBuf.ptr), CUDA_C_32F, ldc);
      SyncDefault();
      rig.cBuf.Get(rawP.data(), rawP.size());
      const SyrkSnapshot after = SnapshotHooks(hooks);
      // 官方（独立 C + 独立新鲜 A）。
      rig.ResetC();
      std::vector<char> rawO(rig.c_elems * TypeElemSize(kCT), 0);
      const cublasStatus_t rcO =
          CallEx(offEx, h, 0, 0, n, k, alpha_c, DPc(a8Off.ptr), CUDA_C_8I, lda, beta_c,
                 DPw(rig.cBuf.ptr), CUDA_C_32F, ldc);
      SyncDefault();
      rig.cBuf.Get(rawO.data(), rawO.size());
      if (rcP != rcO) {
        ++failures;
        std::fprintf(stderr, "    [ex c8i] rc 产物=%d 官方=%d\n", (int)rcP, (int)rcO);
      }
      if (after.local != before.local ||
          after.reject[kSyrkRejectExType] != before.reject[kSyrkRejectExType] + 1) {
        ++failures;
        std::fprintf(stderr, "    [ex c8i] 转发计数异常\n");
      }
      if (rawP != rawO) {
        ++failures;
        std::fprintf(stderr, "    [ex c8i] 产物输出 ≠ 官方输出（应逐位 —— 都是官方算的）\n");
      }
    }
    // ── 3. 不支持组合 → 转发 + ex_type + rc 一致（官方 rc=15 NOT_SUPPORTED）。
    {
      const struct { cudaDataType at, ct; const char* tag; } bad[] = {
          {CUDA_R_32F, CUDA_C_32F, "r32f_c32f"},
          {CUDA_C_32F, CUDA_R_32F, "c32f_r32f"},
          {CUDA_R_16F, CUDA_C_32F, "r16f_c32f"},
      };
      for (const auto& b : bad) {
        const SyrkSnapshot before = SnapshotHooks(hooks);
        const cublasStatus_t rcP =
            CallEx(prodEx, h, 0, 0, n, k, alpha_c, DPc(rig.aBuf.ptr), b.at, lda, beta_c,
                   DPw(rig.cBuf.ptr), b.ct, ldc);
        SyncDefault();
        const SyrkSnapshot after = SnapshotHooks(hooks);
        const cublasStatus_t rcO =
            CallEx(offEx, h, 0, 0, n, k, alpha_c, DPc(rig.aBuf.ptr), b.at, lda, beta_c,
                   DPw(rig.cBuf.ptr), b.ct, ldc);
        SyncDefault();
        if (rcP != rcO || rcP != CUBLAS_STATUS_NOT_SUPPORTED) {
          ++failures;
          std::fprintf(stderr, "    [ex %s] rc 产物=%d 官方=%d（期望 15）\n", b.tag, (int)rcP,
                       (int)rcO);
        }
        if (after.local != before.local ||
            after.reject[kSyrkRejectExType] != before.reject[kSyrkRejectExType] + 1) {
          ++failures;
          std::fprintf(stderr, "    [ex %s] 转发计数异常\n", b.tag);
        }
      }
    }
    // ── 4. 3mEx (C_32F, C_32F) → 本地 + vs 官方 3m 容差（Karatsuba 差 ~1e-7）。
    {
      // ⚠ ResetC：cBuf 残留上一节输出 —— β≠0 会读 stale C（首跑教训 e=7.5 假败）。
      rig.ResetC();
      const SyrkSnapshot before = SnapshotHooks(hooks);
      std::vector<char> rawP(rig.c_elems * TypeElemSize(kCT), 0);
      const cublasStatus_t rc =
          CallEx(prod3m, h, 0, 0, n, k, alpha_c, DPc(rig.aBuf.ptr), CUDA_C_32F, lda, beta_c,
                 DPw(rig.cBuf.ptr), CUDA_C_32F, ldc);
      SyncDefault();
      rig.cBuf.Get(rawP.data(), rawP.size());
      const SyrkSnapshot after = SnapshotHooks(hooks);
      if (rc != CUBLAS_STATUS_SUCCESS) { ++failures; }
      if (after.local != before.local + 1 || after.ex != before.ex + 1) {
        ++failures;
        std::fprintf(stderr, "    [ex 3m] 本地计数异常\n");
      }
      rig.ResetC();
      std::vector<char> rawO(rig.c_elems * TypeElemSize(kCT), 0);
      const cublasStatus_t rcO =
          CallEx(off3m, h, 0, 0, n, k, alpha_c, DPc(rig.aBuf.ptr), CUDA_C_32F, lda, beta_c,
                 DPw(rig.cBuf.ptr), CUDA_C_32F, ldc);
      SyncDefault();
      rig.cBuf.Get(rawO.data(), rawO.size());
      if (rcO != CUBLAS_STATUS_SUCCESS) { ++failures; }
      const std::vector<std::complex<double>> got = DecodeCplx(kCT, rawP, rig.c_elems);
      const std::vector<std::complex<double>> gotO = DecodeCplx(kCT, rawO, rig.c_elems);
      const double e = RelErrCplx(ValidCplx(got, n, rig.ldc, 0), ValidCplx(gotO, n, rig.ldc, 0));
      // Karatsuba（官方 3m）vs 标准复数（本地）—— 探针实测 ~1e-7（relscale 9.7e-8）；
      // rtol=1e-5 覆盖 ≥30×（申报口径）。
      if (!(e <= TypeRtol(kCT))) {
        ++failures;
        std::fprintf(stderr, "    [ex 3m vs off 3m] e=%.3e（Karatsuba 差超预期？）\n", e);
      }
      // 3mEx_64 ≡ 3mEx 逐位（同内核）。
      void* prod3m64 = ProdSym("cublasCsyrk3mEx_64");
      if (prod3m64) {
        rig.ResetC();
        std::vector<char> rawP64(rig.c_elems * TypeElemSize(kCT), 0);
        const cublasStatus_t rc64 = CallEx64(prod3m64, h, 0, 0, n, k, alpha_c, DPc(rig.aBuf.ptr),
                                             CUDA_C_32F, lda, beta_c, DPw(rig.cBuf.ptr),
                                             CUDA_C_32F, ldc);
        SyncDefault();
        rig.cBuf.Get(rawP64.data(), rawP64.size());
        if (rc64 != CUBLAS_STATUS_SUCCESS || rawP64 != rawP) {
          ++failures;
          std::fprintf(stderr, "    [ex 3m64 vs 3m] 不逐位\n");
        }
      }
    }
    // ── 5. Ex DEVICE 指针模式 → 转发（pointer_mode 计数；hybrid 抽查）。
    {
      DevBuf alDev, beDev;
      if (alDev.Put(al.Ptr(), TypeElemSize(kCT)) && beDev.Put(be.Ptr(), TypeElemSize(kCT))) {
        if (OffSetPointerMode()(h, CUBLAS_POINTER_MODE_DEVICE) == CUBLAS_STATUS_SUCCESS) {
          const SyrkSnapshot before = SnapshotHooks(hooks);
          const cublasStatus_t rc =
              CallEx(prodEx, h, 0, 0, n, k, reinterpret_cast<const cuComplex*>(DPc(alDev.ptr)),
                     DPc(rig.aBuf.ptr), CUDA_C_32F, lda,
                     reinterpret_cast<const cuComplex*>(DPc(beDev.ptr)), DPw(rig.cBuf.ptr),
                     CUDA_C_32F, ldc);
          SyncDefault();
          OffSetPointerMode()(h, CUBLAS_POINTER_MODE_HOST);
          const SyrkSnapshot after = SnapshotHooks(hooks);
          if (rc != CUBLAS_STATUS_SUCCESS) { ++failures; }
          if (after.local != before.local ||
              after.reject[kSyrkRejectPointerMode] != before.reject[kSyrkRejectPointerMode] + 1) {
            ++failures;
            std::fprintf(stderr, "    [ex ptrmode] 转发计数异常 rc=%d\n", (int)rc);
          }
        }
      }
    }
  }
  OffDestroy()(h);
  if (failures != 0) {
    std::fprintf(stderr, "    ExTypeCombinationRouting: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 10. binding 申报（36 符号 STB_GLOBAL + defined；12 钩子存在）—— 仅需产物
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSyrkFamily, BindingAll36AreGlobal) {
  const std::string product = ProductPath();
  if (product.empty() || !opencuda::common::FileExists(product)) SKIP_TEST("找不到产物");
  int failures = 0;
  // syrk 12：4 类型 × {"", "_v2", "_v2_64"}；syr2k 12：同。
  static const char* const kSuffixes[3] = {"", "_v2", "_v2_64"};
  for (int t = 0; t < 4; ++t) {
    const std::string pre = std::string("cublas") + "SDCZ"[t];
    for (int s = 0; s < 3; ++s) {
      const std::string n1 = pre + "syrk" + kSuffixes[s];
      const std::string n2 = pre + "syr2k" + kSuffixes[s];
      for (const std::string& name : {n1, n2}) {
        const opencuda::cublas_test::DynamicSymbolInfo info = QueryDynamicSymbol(product, name);
        if (info.binding != SymbolBinding::kGlobal || !info.defined || !info.is_function) {
          ++failures;
          std::fprintf(stderr, "    [binding] %s binding=%d defined=%d func=%d\n", name.c_str(),
                       (int)info.binding, (int)info.defined, (int)info.is_function);
        }
      }
    }
  }
  // syrkx 8：4 类型 × {"syrkx", "syrkx_64"}。
  for (int t = 0; t < 4; ++t) {
    const std::string pre = std::string("cublas") + "SDCZ"[t];
    for (const std::string& suf : {std::string("syrkx"), std::string("syrkx_64")}) {
      const std::string name = pre + suf;
      const opencuda::cublas_test::DynamicSymbolInfo info = QueryDynamicSymbol(product, name);
      if (info.binding != SymbolBinding::kGlobal || !info.defined || !info.is_function) {
        ++failures;
        std::fprintf(stderr, "    [binding] %s binding=%d defined=%d func=%d\n", name.c_str(),
                     (int)info.binding, (int)info.defined, (int)info.is_function);
      }
    }
  }
  // Ex/3mEx 4（仅 C 型）。
  for (const char* name : {"cublasCsyrkEx", "cublasCsyrkEx_64", "cublasCsyrk3mEx",
                           "cublasCsyrk3mEx_64"}) {
    const opencuda::cublas_test::DynamicSymbolInfo info = QueryDynamicSymbol(product, name);
    if (info.binding != SymbolBinding::kGlobal || !info.defined || !info.is_function) {
      ++failures;
      std::fprintf(stderr, "    [binding] %s binding=%d defined=%d func=%d\n", name,
                   (int)info.binding, (int)info.defined, (int)info.is_function);
    }
  }
  // 12 钩子存在。
  static const char* const kHooks[12] = {
      "opencuda_cublas_syrk_local_count",
      "opencuda_cublas_syrk_s_local_count",
      "opencuda_cublas_syrk_d_local_count",
      "opencuda_cublas_syrk_c_local_count",
      "opencuda_cublas_syrk_z_local_count",
      "opencuda_cublas_syrk_syrk_local_count",
      "opencuda_cublas_syrk_syr2k_local_count",
      "opencuda_cublas_syrk_syrkx_local_count",
      "opencuda_cublas_syrk_ex_local_count",
      "opencuda_cublas_syrk_reject_count",
      "opencuda_cublas_syrk_reject_summary",
      "opencuda_cublas_syrk_admit_reset_stats",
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
// 11. reset 全清零（含分操作计数；仅需产物钩子 + 上下文）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSyrkFamily, ResetZeroesAllCounters) {
  SyrkHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  // 制造一些计数（本地 1 + 拒绝 1）。
  const int n = 4, k = 3, lda = 5, ldc = 5;
  SyrkRig rig;
  if (!rig.Setup(kST, 0, 0, 0, n, k, lda, 0, ldc, 880u, 0, 881u, 0.0)) {
    OffDestroy()(h);
    SKIP_TEST("setup");
    return;
  }
  ScalarStore al, be;
  al.Set(kST, 1.0);
  be.Set(kST, 0.0);
  void* prod = ProdSym("cublasSsyrk_v2");
  CallL3V2(kST, prod, h, 0, 0, n, k, al.Ptr(), DPc(rig.aBuf.ptr), lda, be.Ptr(), DPw(rig.cBuf.ptr),
           ldc);
  SyncDefault();
  CallL3V2(kST, prod, h, 7, 0, n, k, al.Ptr(), DPc(rig.aBuf.ptr), lda, be.Ptr(), DPw(rig.cBuf.ptr),
           ldc);  // uplo=7 → 拒绝
  SyncDefault();
  hooks.reset();
  const SyrkSnapshot snap = SnapshotHooks(hooks);
  int failures = 0;
  if (snap.local != 0 || snap.s != 0 || snap.d != 0 || snap.c != 0 || snap.z != 0) {
    ++failures;
    std::fprintf(stderr, "    [reset] local/s/d/c/z 未清零\n");
  }
  if (snap.syrk != 0 || snap.syr2k != 0 || snap.syrkx != 0 || snap.ex != 0) {
    ++failures;
    std::fprintf(stderr, "    [reset] 分操作计数未清零\n");
  }
  for (int i = 0; i < kSyrkReasonCount; ++i) {
    if (snap.reject[static_cast<size_t>(i)] != 0) {
      ++failures;
      std::fprintf(stderr, "    [reset] reject[%d] 未清零\n", i);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 12. 枚举契约（12 条名字 + 顺序钉死 + 越界防御）—— 仅需产物钩子
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSyrkFamily, ReasonEnumLayoutIsStable) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  CountFn reject = (CountFn)ProdSym("opencuda_cublas_syrk_reject_count");
  ASSERT_TRUE(reject != nullptr);
  static const char* const kNames[kSyrkReasonCount] = {
      "null_handle",
      "null_pointer",
      "uplo_invalid",
      "trans_invalid",
      "shape_nonpositive",
      "leading_dim",
      "dim_too_large",
      "pointer_mode",
      "stream",
      "aliasing",
      "ex_type",
      "driver_launch",
  };
  // 名字直接核 stats 头（测试二进制与产物链接同一头 —— SA-0125 同款）。
  for (int i = 0; i < kSyrkReasonCount; ++i) {
    EXPECT_STR_EQ(opencuda::cublas::SyrkRejectReasonName(i), kNames[i]);
  }
  if (kSyrkReasonCount != 12) {
    EXPECT_EQ(kSyrkReasonCount, 12);
  }
  // 越界防御：reject_count(-1) / reject_count(kCount) 返回 0（不崩）。
  EXPECT_EQ(reject(-1), 0ull);
  EXPECT_EQ(reject(kSyrkReasonCount), 0ull);
  // summary 契约：reset 后为空串（clear 不重建；下次 Note* 重建）。
  ResetFn reset = (ResetFn)ProdSym("opencuda_cublas_syrk_admit_reset_stats");
  ASSERT_TRUE(reset != nullptr);
  reset();
  const char* const summaryPtr =
      ((const char* (*)(void))ProdSym("opencuda_cublas_syrk_reject_summary"))();
  ASSERT_TRUE(summaryPtr != nullptr);
  EXPECT_STR_EQ(std::string(summaryPtr), std::string(""));
}





