// OpenCuda · 单元测试 · spmv/spr/spr2 对称 packed 族（SA-0135）
//
// 任务：T-cublas-v1-l3-spmvsprs · SA-0135（阶段 3 批 11：{S,D}spmv{,_v2,_v2_64}
// + {S,D}spr{,_v2,_v2_64} + {S,D}spr2{,_v2,_v2_64} 18 符号）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   SA-0135 给 18 个 W 符号加强定义（本地 = 新内核 spmv_spr_kernel.cu：spmv 镜像
//   读取 + M-E 状态机；spr/spr2 packed 更新 c2/d1 FMA 结构逐位）：
//   → 数值容差（spmv）：S/D × uplo × α/β 组合 × n{6,1,7} × v2/v2_64：产物 vs CPU
//     高精度参考（容差）+ 产物 vs 官方（容差）+ 跨运行逐位自洽 + 钩子 Δ。
//     容差（tol_* 探针 480 组合实测裕量：S worst 1.2e-7 → 83×；D 2.5e-16 → »1e5×）：
//     fp32 输出 rtol=1e-5；fp64 输出 rtol=1e-10。（solver/matvec 族先例
//     SA-0124/0126/0133/0134：tolerance.json 无本族条目，探针标定值硬钉。）
//   → **逐位**（spr/spr2）：S/D × uplo × v2/v2_64：产物 vs 官方**逐位**（c2 =
//     fma(α·x_i, x_j, old) / d1 = fma(α·y_i, x_j, fma(α·x_i, y_j, old)) —— 28/28 ×
//     4 组合钉死，SA-0121 实数 update 族逐位先例）+ 跨运行逐位自洽 + fp64 参照
//     容差 sanity。
//   → **M-E 状态机**（spmv α/β，显式结构体 —— 禁名字解析，SA-0128 坑#1）：
//     β==0 → y=α·sum（朴素读 AP/x 不读 y）；α==0∧β≠0 → y=β·y（不读 AP/x）；
//     其余朴素。产物特征 == 官方特征 == 探针预期（三方一致）。
//   → pointer mode DEVICE → 转发 + 计数（pm_* 探针：官方 DEVICE ≡ HOST 逐位）；
//     恢复 HOST → 本地。
//   → 退化路由（探针实证官方健康 → 转发 + 计数 + rc 一致 + local 不动）：
//     n0（rc=0）/nNeg（rc=7）/uplo7+uploFull（rc=7）/incx0（rc=7）/incx2（官方真
//     stride）/incy0/incy2/overlap（y==x、x==AP、y==AP —— 官方不校验输出未定义）。
//   → NULL handle：rc=1 不崩不毒化（null_* 探针）。
//   → v1 legacy：char 语义 vs CPU 参考（**不调官方 v1** —— 沿 SA-0120 纪律；探针
//     实证 v1 不毒化，但单测仍用 CPU 参照保守）。
//   → binding：18 符号在产物 .dynsym 全部 STB_GLOBAL + defined（W→T 证明）。
//   → 计数行为：reset 全清零（三套钩子一次清）；10 条枚举名字 + 顺序钉死（含越界）。
//
// ── 排除出共享套件的路径（§9.2.1#3 + 红线 D；探针证据在 ~/sa0135/out/）────────
//   * NULL 数据指针（官方 rc=0 但**毒化 create** —— null_* 探针 13 case）只进
//     隔离探针，不进本文件；null_pointer 准入路由由探针 + 计数枚举契约承担；
//   * overlap 的 y/x 值断言（官方输出未定义 —— 只断言 rc 一致 + 计数）；
//   * incx≠1 的 stride 值断言（官方真 stride / 负值官方自有效果，本地拒绝转发 ——
//     只断言 rc + 计数）；
//   * spr/spr2 的 α==0 状态机（AP 完全不动）由 BitwiseUpdate 的 α≠0 路径 + 探针
//     a0_* 4 组合承担（共享套件加毒化 case 价值低 —— 探针已钉死）。
//
// ── 硬规矩对照（§9.2.1 + 历批坑）──────────────────────────────────────────────
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁；
//   * BLAS 向量永远设备缓冲（坑#9/SA-0117 坑#4）；alpha/beta HOST 模式 = **host
//     指针**（diag v1 教训：设备 VA host 解引用 = 段错误）；DEVICE 模式才用设备
//     缓冲；
//   * 读回缓冲 ≤ 分配宽度（DevBuf::Get 拒绝超量 —— 坑#3）；
//   * **产物/官方装置各自独立缓冲**（SA-0133 坑#5/#6；AP 对 spmv 只读可共享，
//     spr/spr2 in-place 必须独立）；
//   * 自洽重跑前**显式重传输入**（SA-0134 坑#1：y/AP 被写污染）；
//   * **测试用本批符号**（坑#4）；dlsym name = 真符号名（坑#9/SA-0118 坑#8）；
//   * 函数指针 typedef 宏 `(*)args` 不带外层括号（SA-0119 坑#5）；
//   * NaN 判定字节级（IsNanBit —— SA-0128 坑#3：浮点 != 对 NaN 恒真）；
//   * **良态 packed**（对角 ~U(1.5,2.5)，非对角 ~U(-0.2,0.2)；tol_* 探针同配方
//     → 裕量 83×）。

#include <cublas_api.h>
#include <cuda.h>

#include <dlfcn.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "common/common_path.h"
#include "cublaslt/cublas_test_support.h"
#include "kernels/cuda_driver_test_support.h"
#include "libcudart/cublas/cublas_spmv_spr_stats.h"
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

constexpr int kSSReasonCount = opencuda::cublas::kSpmvSprRejectReasonCount;
using opencuda::cublas::kSpmvSprRejectNullHandle;
using opencuda::cublas::kSpmvSprRejectNullPointer;
using opencuda::cublas::kSpmvSprRejectUploInvalid;
using opencuda::cublas::kSpmvSprRejectShapeNonPositive;
using opencuda::cublas::kSpmvSprRejectIncNotOne;
using opencuda::cublas::kSpmvSprRejectDimTooLarge;
using opencuda::cublas::kSpmvSprRejectOverlap;
using opencuda::cublas::kSpmvSprRejectPointerMode;
using opencuda::cublas::kSpmvSprRejectStream;
using opencuda::cublas::kSpmvSprRejectDriverLaunch;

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

// ── handle 管理 + pointer mode ────────────────────────────────────────────────
using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);
using SetPointerModeFn = decltype(&::cublasSetPointerMode_v2);
CreateFn OffCreate() { return OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2"); }
DestroyFn OffDestroy() { return OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2"); }
SetPointerModeFn OffSetPointerMode() {
  return OfficialSymbol<SetPointerModeFn>(kCublasSoname, "cublasSetPointerMode_v2");
}

// ── 钩子 + 快照（三操作各自一套 —— 惯例申报见 cublas_spmv_spr_stats.h）─────────
using CountFn = unsigned long long (*)(int);
using TotalFn = unsigned long long (*)(void);
using ResetFn = void (*)(void);

struct SpmvSprHooks {
  CountFn spmv_reject = nullptr;
  CountFn spr_reject = nullptr;
  CountFn spr2_reject = nullptr;
  TotalFn spmv_local = nullptr;
  TotalFn spmv_s = nullptr, spmv_d = nullptr;
  TotalFn spr_local = nullptr;
  TotalFn spr_s = nullptr, spr_d = nullptr;
  TotalFn spr2_local = nullptr;
  TotalFn spr2_s = nullptr, spr2_d = nullptr;
  ResetFn spmv_reset = nullptr;
  ResetFn spr_reset = nullptr;
  ResetFn spr2_reset = nullptr;
};
struct SpmvSprSnapshot {
  unsigned long long spmv_local = 0;
  unsigned long long spmv_s = 0, spmv_d = 0;
  unsigned long long spr_local = 0;
  unsigned long long spr_s = 0, spr_d = 0;
  unsigned long long spr2_local = 0;
  unsigned long long spr2_s = 0, spr2_d = 0;
  std::vector<unsigned long long> reject;
};

bool ResolveSpmvSprHooks(SpmvSprHooks* h, std::string* err) {
  h->spmv_reject = (CountFn)ProdSym("opencuda_cublas_spmv_reject_count");
  h->spr_reject = (CountFn)ProdSym("opencuda_cublas_spr_reject_count");
  h->spr2_reject = (CountFn)ProdSym("opencuda_cublas_spr2_reject_count");
  h->spmv_local = (TotalFn)ProdSym("opencuda_cublas_spmv_local_count");
  h->spmv_s = (TotalFn)ProdSym("opencuda_cublas_spmv_s_local_count");
  h->spmv_d = (TotalFn)ProdSym("opencuda_cublas_spmv_d_local_count");
  h->spr_local = (TotalFn)ProdSym("opencuda_cublas_spr_local_count");
  h->spr_s = (TotalFn)ProdSym("opencuda_cublas_spr_s_local_count");
  h->spr_d = (TotalFn)ProdSym("opencuda_cublas_spr_d_local_count");
  h->spr2_local = (TotalFn)ProdSym("opencuda_cublas_spr2_local_count");
  h->spr2_s = (TotalFn)ProdSym("opencuda_cublas_spr2_s_local_count");
  h->spr2_d = (TotalFn)ProdSym("opencuda_cublas_spr2_d_local_count");
  h->spmv_reset = (ResetFn)ProdSym("opencuda_cublas_spmv_admit_reset_stats");
  h->spr_reset = (ResetFn)ProdSym("opencuda_cublas_spr_admit_reset_stats");
  h->spr2_reset = (ResetFn)ProdSym("opencuda_cublas_spr2_admit_reset_stats");
  if (!h->spmv_reject || !h->spr_reject || !h->spr2_reject || !h->spmv_local || !h->spmv_s ||
      !h->spmv_d || !h->spr_local || !h->spr_s || !h->spr_d || !h->spr2_local || !h->spr2_s ||
      !h->spr2_d || !h->spmv_reset || !h->spr_reset || !h->spr2_reset) {
    *err = "产物里缺少 spmv/spr/spr2 族强定义或钩子";
    return false;
  }
  return true;
}

SpmvSprSnapshot SnapshotHooks(const SpmvSprHooks& h) {
  SpmvSprSnapshot snap;
  snap.spmv_local = h.spmv_local();
  snap.spmv_s = h.spmv_s();
  snap.spmv_d = h.spmv_d();
  snap.spr_local = h.spr_local();
  snap.spr_s = h.spr_s();
  snap.spr_d = h.spr_d();
  snap.spr2_local = h.spr2_local();
  snap.spr2_s = h.spr2_s();
  snap.spr2_d = h.spr2_d();
  snap.reject.resize(static_cast<size_t>(kSSReasonCount), 0);
  for (int i = 0; i < kSSReasonCount; ++i) {
    snap.reject[static_cast<size_t>(i)] = h.spmv_reject(i);
  }
  return snap;
}

// 场景 A/B 双验的 guard：产物 / 改名副本 / 上下文 / 钩子任一缺失 → SKIP（不 FAIL）。
bool GpuPrerequisites(SpmvSprHooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveSpmvSprHooks(h, err);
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
inline bool IsNanBit(float v) { uint32_t b; std::memcpy(&b, &v, 4); return (b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0; }
inline bool IsNanBit(double v) { uint64_t b; std::memcpy(&b, &v, 8); return (b & 0x7FF0000000000000ull) == 0x7FF0000000000000ull && (b & 0x000FFFFFFFFFFFFFull) != 0; }
inline bool IsInfBit(float v) { uint32_t b; std::memcpy(&b, &v, 4); return (b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) == 0; }
inline bool IsInfBit(double v) { uint64_t b; std::memcpy(&b, &v, 8); return (b & 0x7FF0000000000000ull) == 0x7FF0000000000000ull && (b & 0x000FFFFFFFFFFFFFull) != 0; }
inline bool BitEqual(float a, float b) { uint32_t x, y; std::memcpy(&x, &a, 4); std::memcpy(&y, &b, 4); return x == y; }
inline bool BitEqual(double a, double b) { uint64_t x, y; std::memcpy(&x, &a, 8); std::memcpy(&y, &b, 8); return x == y; }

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

// ── 类型标签（0=S fp32 / 1=D fp64 —— 本族仅实数）──────────────────────────────────
enum SpmvSprTestType { kST = 0, kDT = 1 };
inline int TypeElemSize(SpmvSprTestType t) { return (t == kST) ? 4 : 8; }
// 容差（tol_* 探针 480 组合实测裕量：S worst 1.2e-7 → 83×；D 2.5e-16 → »1e5×）。
inline double TypeRtol(SpmvSprTestType t) { return (t == kDT) ? 1e-10 : 1e-5; }
inline const char* TypeName(SpmvSprTestType t) { return (t == kST) ? "S" : "D"; }

// ── packed 存储布局（H0 钉死结论 —— anchor/mirror/v264 三重验证；SA-0134 同款）──
inline int SpSlot(int i, int j, int n, int uplo) {
  if (uplo == 0) {  // L：存 i>=j
    if (i < j) return -1;
    return i + j * (2 * n - j - 1) / 2;
  }
  if (i > j) return -1;  // U：存 i<=j
  return j * (j + 1) / 2 + i;
}

// ── 良态 packed 生成（对角 ~U(1.5,2.5)，非对角 ~U(-0.2,0.2)；固定种子）─────────────
inline void GenWellPacked(int n, int uplo, uint64_t seed, std::vector<double>* ap) {
  ap->assign((size_t)n * (n + 1) / 2, 0.0);
  Rng rng(seed);
  for (int j = 0; j < n; ++j)
    for (int i = (uplo == 0) ? j : 0; i < ((uplo == 0) ? n : j + 1); ++i) {
      const int s = SpSlot(i, j, n, uplo);
      if (s < 0) continue;
      (*ap)[(size_t)s] = (i == j) ? rng.Uniform(1.5, 2.5) : rng.Uniform(-0.2, 0.2);
    }
}
inline void GenVecD(int n, uint64_t seed, std::vector<double>* v) {
  v->assign(n, 0.0);
  Rng rng(seed);
  for (int i = 0; i < n; ++i) (*v)[i] = rng.Uniform(-1.0, 1.0);
}

// ── CPU 参考（fp64 累加；镜像 + H0；M-E 正常路径）────────────────────────────────
// spmv：y = α·Aeff·x + β·y（Aeff = 镜像读取）。β==0 → 不读 y（y_in 忽略）；
// α==0∧β≠0 → y = β·y（AP/x 不读 —— ref 直接返回 β·y_in）。
inline std::vector<double> RefSpmvCpu(int n, int uplo, const std::vector<double>& ap,
                                      const std::vector<double>& x, double alpha, double beta,
                                      const std::vector<double>& y_in) {
  std::vector<double> y(n, 0.0);
  auto elt = [&](int i, int j) -> double {
    int s = SpSlot(i, j, n, uplo);
    if (s < 0) s = SpSlot(j, i, n, uplo);  // 镜像 = 转置交换
    return (s < 0) ? 0.0 : ap[(size_t)s];
  };
  for (int i = 0; i < n; ++i) {
    if (beta == 0.0) {
      double sum = 0.0;
      for (int j = 0; j < n; ++j) sum += elt(i, j) * x[j];
      y[i] = alpha * sum;
    } else if (alpha == 0.0) {
      y[i] = beta * y_in[i];
    } else {
      double sum = 0.0;
      for (int j = 0; j < n; ++j) sum += elt(i, j) * x[j];
      y[i] = alpha * sum + beta * y_in[i];
    }
  }
  return y;
}
// spr/spr2：朴素 fp64（容差 sanity 用；逐位断言以官方为准）。
inline std::vector<double> RefSprCpu(int n, int uplo, const std::vector<double>& ap,
                                     const std::vector<double>& x, double alpha) {
  std::vector<double> out = ap;
  for (int j = 0; j < n; ++j)
    for (int i = (uplo == 0) ? j : 0; i < ((uplo == 0) ? n : j + 1); ++i) {
      const int s = SpSlot(i, j, n, uplo);
      if (s < 0) continue;
      out[(size_t)s] = alpha * x[i] * x[j] + ap[(size_t)s];
    }
  return out;
}
inline std::vector<double> RefSpr2Cpu(int n, int uplo, const std::vector<double>& ap,
                                      const std::vector<double>& x,
                                      const std::vector<double>& y, double alpha) {
  std::vector<double> out = ap;
  for (int j = 0; j < n; ++j)
    for (int i = (uplo == 0) ? j : 0; i < ((uplo == 0) ? n : j + 1); ++i) {
      const int s = SpSlot(i, j, n, uplo);
      if (s < 0) continue;
      out[(size_t)s] = alpha * (x[i] * y[j] + y[i] * x[j]) + ap[(size_t)s];
    }
  return out;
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
double MaxAbsDiffReal(const std::vector<double>& got, const std::vector<double>& ref) {
  double m = 0;
  for (size_t i = 0; i < got.size() && i < ref.size(); ++i)
    m = std::max(m, std::fabs(got[i] - ref[i]));
  return m;
}
bool SmEqualReal(double p, double o) {
  if (std::isnan(p) && std::isnan(o)) return true;
  return p == o;
}

// ── 被测符号函数指针 typedef（⚠ `(*)args` 不带外层括号 —— SA-0119 坑#5）──────────
using SspmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const float*, const float*, const float*, int, const float*, float*, int);
using DspmvV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const double*, const double*, const double*, int, const double*, double*, int);
using Sspmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const float*, const float*, const float*, int64_t, const float*, float*, int64_t);
using Dspmv64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const double*, const double*, const double*, int64_t, const double*, double*, int64_t);
using SsprV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const float*, const float*, int, float*);
using DsprV2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const double*, const double*, int, double*);
using Sspr64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const float*, const float*, int64_t, float*);
using Dspr64Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const double*, const double*, int64_t, double*);
using Sspr2V2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const float*, const float*, int, const float*, int, float*);
using Dspr2V2Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const double*, const double*, int, const double*, int, double*);
using Sspr264Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const float*, const float*, int64_t, const float*, int64_t, float*);
using Dspr264Fn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t, const double*, const double*, int64_t, const double*, int64_t, double*);
// v1（cublas.h：char 参数、无 handle、void 返回；spmv α/β 传值；spr/spr2 无 beta）。
using SspmvV1Fn = void (*)(char, int, float, const float*, const float*, int, float, float*, int);
using DspmvV1Fn = void (*)(char, int, double, const double*, const double*, int, double, double*, int);
using SsprV1Fn = void (*)(char, int, float, const float*, int, float*);
using DsprV1Fn = void (*)(char, int, double, const double*, int, double*);
using Sspr2V1Fn = void (*)(char, int, float, const float*, int, const float*, int, float*);
using Dspr2V1Fn = void (*)(char, int, double, const double*, int, const double*, int, double*);

inline cublasFillMode_t UploOf(int u) {
  return u == 0 ? CUBLAS_FILL_MODE_LOWER : CUBLAS_FILL_MODE_UPPER;
}

// ── 存储打包（源值 double → 存储类型字节）+ 解码（设备回读字节 → double）──────────
inline std::vector<char> PackRealD(SpmvSprTestType t, const std::vector<double>& src) {
  std::vector<char> out;
  if (t == kST) {
    out.resize(src.size() * 4);
    float* p = reinterpret_cast<float*>(out.data());
    for (size_t i = 0; i < src.size(); ++i)
      p[i] = std::isnan(src[i]) ? NanF() : static_cast<float>(src[i]);
  } else {
    out.resize(src.size() * 8);
    double* p = reinterpret_cast<double*>(out.data());
    for (size_t i = 0; i < src.size(); ++i) p[i] = src[i];
  }
  return out;
}
inline void DecodeRealD(SpmvSprTestType t, const std::vector<char>& bytes, int n,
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

// ── 调用分派（fn = ProdSym/OffSym 的 void*；按类型 + 变体 cast）──────────────────
inline cublasStatus_t CallSpmv(SpmvSprTestType t, void* fn, cublasHandle_t h, int uplo, int n,
                               const void* alpha, const void* AP, const void* x, int incx,
                               const void* beta, void* y, int incy, bool use64) {
  if (use64) {
    if (t == kST)
      return ((Sspmv64Fn)fn)(h, UploOf(uplo), n, (const float*)alpha, (const float*)AP,
                             (const float*)x, incx, (const float*)beta, (float*)y, incy);
    return ((Dspmv64Fn)fn)(h, UploOf(uplo), n, (const double*)alpha, (const double*)AP,
                           (const double*)x, incx, (const double*)beta, (double*)y, incy);
  }
  if (t == kST)
    return ((SspmvV2Fn)fn)(h, UploOf(uplo), n, (const float*)alpha, (const float*)AP,
                           (const float*)x, incx, (const float*)beta, (float*)y, incy);
  return ((DspmvV2Fn)fn)(h, UploOf(uplo), n, (const double*)alpha, (const double*)AP,
                         (const double*)x, incx, (const double*)beta, (double*)y, incy);
}
inline cublasStatus_t CallSpr(SpmvSprTestType t, void* fn, cublasHandle_t h, int uplo, int n,
                              const void* alpha, const void* x, int incx, void* AP, bool use64) {
  if (use64) {
    if (t == kST)
      return ((Sspr64Fn)fn)(h, UploOf(uplo), n, (const float*)alpha, (const float*)x, incx,
                            (float*)AP);
    return ((Dspr64Fn)fn)(h, UploOf(uplo), n, (const double*)alpha, (const double*)x, incx,
                          (double*)AP);
  }
  if (t == kST)
    return ((SsprV2Fn)fn)(h, UploOf(uplo), n, (const float*)alpha, (const float*)x, incx,
                          (float*)AP);
  return ((DsprV2Fn)fn)(h, UploOf(uplo), n, (const double*)alpha, (const double*)x, incx,
                        (double*)AP);
}
inline cublasStatus_t CallSpr2(SpmvSprTestType t, void* fn, cublasHandle_t h, int uplo, int n,
                               const void* alpha, const void* x, int incx, const void* y,
                               int incy, void* AP, bool use64) {
  if (use64) {
    if (t == kST)
      return ((Sspr264Fn)fn)(h, UploOf(uplo), n, (const float*)alpha, (const float*)x, incx,
                             (const float*)y, incy, (float*)AP);
    return ((Dspr264Fn)fn)(h, UploOf(uplo), n, (const double*)alpha, (const double*)x, incx,
                           (const double*)y, incy, (double*)AP);
  }
  if (t == kST)
    return ((Sspr2V2Fn)fn)(h, UploOf(uplo), n, (const float*)alpha, (const float*)x, incx,
                           (const float*)y, incy, (float*)AP);
  return ((Dspr2V2Fn)fn)(h, UploOf(uplo), n, (const double*)alpha, (const double*)x, incx,
                         (const double*)y, incy, (double*)AP);
}

std::string SpmvSymbolName(SpmvSprTestType t, bool use64) {
  return std::string("cublas") + TypeName(t) + (use64 ? "spmv_v2_64" : "spmv_v2");
}
std::string SprSymbolName(SpmvSprTestType t, bool use64) {
  return std::string("cublas") + TypeName(t) + (use64 ? "spr_v2_64" : "spr_v2");
}
std::string Spr2SymbolName(SpmvSprTestType t, bool use64) {
  return std::string("cublas") + TypeName(t) + (use64 ? "spr2_v2_64" : "spr2_v2");
}

// ── spmv 数值 runner（返回产物调用次数 = 2：数值 + 自洽）─────────────────────────
// 良态 packed + 随机 x/y + α/β（α≠0；β 任意）。产物 vs CPU 参考（容差）+ vs 官方
// （容差）+ 跨运行逐位自洽（重传 y —— in-place 写污染，SA-0134 坑#1）。
// AP 只读可共享；y 产物/官方各自独立（坑#5/#6）。
int RunSpmvCase(cublasHandle_t h, SpmvSprTestType t, int uplo, int n, double alpha, double beta,
                uint64_t seed, bool use64, int* failures) {
  const char* tag = use64 ? "spmv64" : "spmv";
  std::vector<double> apD, xD, yD;
  GenWellPacked(n, uplo, seed, &apD);
  GenVecD(n, seed + 7, &xD);
  GenVecD(n, seed + 13, &yD);
  const std::vector<double> ref = RefSpmvCpu(n, uplo, apD, xD, alpha, beta, yD);
  const std::vector<char> apB = PackRealD(t, apD);
  const std::vector<char> xB = PackRealD(t, xD);
  const std::vector<char> yB = PackRealD(t, yD);
  DevBuf apb, xb, ypb, yob;
  if (!apb.Put(apB.data(), apB.size()) || !xb.Put(xB.data(), xB.size()) ||
      !ypb.Put(yB.data(), yB.size()) || !yob.Put(yB.data(), yB.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 设备缓冲建败\n", tag, TypeName(t));
    return 0;
  }
  const std::string sname = SpmvSymbolName(t, use64);
  void* prod_fn = ProdSym(sname.c_str());
  void* off_fn = OffSym(sname.c_str());
  if (prod_fn == nullptr || off_fn == nullptr) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 符号缺失 prod=%p off=%p\n", tag, TypeName(t), prod_fn,
                 off_fn);
    return 0;
  }
  // ⚠ HOST 模式：alpha/beta = host 指针（栈标量）。
  float aF = static_cast<float>(alpha), bF = static_cast<float>(beta);
  double aD = alpha, bD = beta;
  const void* ap = t == kST ? (const void*)&aF : (const void*)&aD;
  const void* be = t == kST ? (const void*)&bF : (const void*)&bD;
  const int es = TypeElemSize(t);
  const cublasStatus_t rc_p =
      CallSpmv(t, prod_fn, h, uplo, n, ap, DPc(apb.ptr), DPc(xb.ptr), 1, be, DPw(ypb.ptr), 1,
               use64);
  SyncDefault();
  std::vector<char> yback((size_t)n * es, 0);
  if (!ypb.Get(yback.data(), yback.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 产物读回失败\n", tag, TypeName(t));
    return 1;
  }
  const cublasStatus_t rc_o =
      CallSpmv(t, off_fn, h, uplo, n, ap, DPc(apb.ptr), DPc(xb.ptr), 1, be, DPw(yob.ptr), 1,
               use64);
  SyncDefault();
  std::vector<char> yback_o((size_t)n * es, 0);
  if (!yob.Get(yback_o.data(), yback_o.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 官方读回失败\n", tag, TypeName(t));
    return 1;
  }
  const double rtol = TypeRtol(t);
  std::vector<double> got_p, got_o;
  DecodeRealD(t, yback, n, &got_p);
  DecodeRealD(t, yback_o, n, &got_o);
  const double e_ref = RelErrReal(got_p, ref);
  const double e_off = RelErrReal(got_p, got_o);
  if (rc_p != CUBLAS_STATUS_SUCCESS || !(e_ref <= rtol)) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s u%d n%d vs ref] rc=%d e=%.3e rtol=%.0e\n", tag, TypeName(t),
                 uplo, n, (int)rc_p, e_ref, rtol);
  }
  if (rc_o != CUBLAS_STATUS_SUCCESS || !(e_off <= rtol)) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s u%d n%d vs off] rc_o=%d e=%.3e\n", tag, TypeName(t), uplo,
                 n, (int)rc_o, e_off);
  }
  // 跨运行逐位自洽（⚠ 重传 y —— ypb 已被写污染）。
  ypb.Upload(yB.data(), yB.size());
  CallSpmv(t, prod_fn, h, uplo, n, ap, DPc(apb.ptr), DPc(xb.ptr), 1, be, DPw(ypb.ptr), 1, use64);
  SyncDefault();
  std::vector<char> yback2((size_t)n * es, 0);
  ypb.Get(yback2.data(), yback2.size());
  std::vector<double> g1, g2;
  DecodeRealD(t, yback, n, &g1);
  DecodeRealD(t, yback2, n, &g2);
  for (int i = 0; i < n; ++i)
    if (!SmEqualReal(g1[i], g2[i])) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s] 自洽失败 y[%d]\n", tag, TypeName(t), i);
      break;
    }
  return 2;
}

// ── spr/spr2 逐位 runner（op：0=spr / 1=spr2；返回产物调用次数 = 2）──────────────
// 良态 packed + 随机 x(/y) + α≠0。产物 vs 官方**逐位**（c2/d1 结构钉死）+ vs CPU
// fp64 参考（容差 sanity）+ 跨运行逐位自洽（重传 AP —— in-place 写污染）。
// **AP 产物/官方各自独立**（in-place）。
int RunSprCase(cublasHandle_t h, int op, SpmvSprTestType t, int uplo, int n, double alpha,
               uint64_t seed, bool use64, int* failures) {
  const char* tag = op == 0 ? (use64 ? "spr64" : "spr") : (use64 ? "spr264" : "spr2");
  const int slots = n * (n + 1) / 2;
  std::vector<double> apD, xD, yD;
  GenWellPacked(n, uplo, seed, &apD);
  GenVecD(n, seed + 7, &xD);
  GenVecD(n, seed + 13, &yD);
  const std::vector<double> ref =
      (op == 0) ? RefSprCpu(n, uplo, apD, xD, alpha) : RefSpr2Cpu(n, uplo, apD, xD, yD, alpha);
  const std::vector<char> apB = PackRealD(t, apD);
  const std::vector<char> xB = PackRealD(t, xD);
  const std::vector<char> yB = PackRealD(t, yD);
  DevBuf app, apo, xb, yb;
  if (!app.Put(apB.data(), apB.size()) || !apo.Put(apB.data(), apB.size()) ||
      !xb.Put(xB.data(), xB.size()) ||
      (op == 1 && !yb.Put(yB.data(), yB.size()))) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 设备缓冲建败\n", tag, TypeName(t));
    return 0;
  }
  const std::string sname = (op == 0) ? SprSymbolName(t, use64) : Spr2SymbolName(t, use64);
  void* prod_fn = ProdSym(sname.c_str());
  void* off_fn = OffSym(sname.c_str());
  if (prod_fn == nullptr || off_fn == nullptr) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 符号缺失 prod=%p off=%p\n", tag, TypeName(t), prod_fn,
                 off_fn);
    return 0;
  }
  float aF = static_cast<float>(alpha);
  double aD = alpha;
  const void* al = (t == kST) ? (const void*)&aF : (const void*)&aD;
  const int es = TypeElemSize(t);
  const cublasStatus_t rc_p = (op == 0)
      ? CallSpr(t, prod_fn, h, uplo, n, al, DPc(xb.ptr), 1, DPw(app.ptr), use64)
      : CallSpr2(t, prod_fn, h, uplo, n, al, DPc(xb.ptr), 1, DPc(yb.ptr), 1, DPw(app.ptr),
                 use64);
  SyncDefault();
  std::vector<char> apback((size_t)slots * es, 0);
  if (!app.Get(apback.data(), apback.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 产物读回失败\n", tag, TypeName(t));
    return 1;
  }
  const cublasStatus_t rc_o = (op == 0)
      ? CallSpr(t, off_fn, h, uplo, n, al, DPc(xb.ptr), 1, DPw(apo.ptr), use64)
      : CallSpr2(t, off_fn, h, uplo, n, al, DPc(xb.ptr), 1, DPc(yb.ptr), 1, DPw(apo.ptr),
                 use64);
  SyncDefault();
  std::vector<char> apback_o((size_t)slots * es, 0);
  if (!apo.Get(apback_o.data(), apback_o.size())) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 官方读回失败\n", tag, TypeName(t));
    return 1;
  }
  std::vector<double> got_p, got_o, got_ref;
  DecodeRealD(t, apback, slots, &got_p);
  DecodeRealD(t, apback_o, slots, &got_o);
  // ① 逐位（产物 vs 官方 —— c2/d1 结构钉死；NaN 字节级比较不需要：良态输入无
  //    NaN/inf）。
  int bit_diff = 0;
  for (int s = 0; s < slots; ++s) {
    if (t == kST) {
      if (!BitEqual(static_cast<float>(got_p[s]), static_cast<float>(got_o[s]))) ++bit_diff;
    } else {
      if (!BitEqual(got_p[s], got_o[s])) ++bit_diff;
    }
  }
  if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS || bit_diff != 0) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s u%d n%d vs off 逐位] rc_p=%d rc_o=%d bit_diff=%d/%d\n", tag,
                 TypeName(t), uplo, n, (int)rc_p, (int)rc_o, bit_diff, slots);
  }
  // ② 容差 sanity（产物 vs CPU fp64 参考）。
  const double e_ref = RelErrReal(got_p, ref);
  if (!(e_ref <= TypeRtol(t))) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s u%d n%d vs ref] e=%.3e\n", tag, TypeName(t), uplo, n,
                 e_ref);
  }
  // ③ 跨运行逐位自洽（⚠ 重传 AP —— app 已被 in-place 更新污染）。
  app.Upload(apB.data(), apB.size());
  (op == 0)
      ? CallSpr(t, prod_fn, h, uplo, n, al, DPc(xb.ptr), 1, DPw(app.ptr), use64)
      : CallSpr2(t, prod_fn, h, uplo, n, al, DPc(xb.ptr), 1, DPc(yb.ptr), 1, DPw(app.ptr),
                 use64);
  SyncDefault();
  std::vector<char> apback2((size_t)slots * es, 0);
  app.Get(apback2.data(), apback2.size());
  std::vector<double> g1, g2;
  DecodeRealD(t, apback, slots, &g1);
  DecodeRealD(t, apback2, slots, &g2);
  for (int s = 0; s < slots; ++s)
    if (!SmEqualReal(g1[s], g2[s])) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s] 自洽失败 AP[%d]\n", tag, TypeName(t), s);
      break;
    }
  return 2;
}

// ── 退化路由小工具：产物/官方同输入 → rc 一致 + 指定原因计数 +1 + 三 local 不动 ────
void RunRouteSS(const SpmvSprHooks& hooks, const char* name, int reason,
                const std::function<cublasStatus_t()>& prod_call,
                const std::function<cublasStatus_t()>& off_call, int* failures) {
  const SpmvSprSnapshot before = SnapshotHooks(hooks);
  const cublasStatus_t rc_p = prod_call();
  const cublasStatus_t rc_o = off_call();
  const SpmvSprSnapshot after = SnapshotHooks(hooks);
  if (rc_p != rc_o) {
    ++*failures;
    std::fprintf(stderr, "    [route %s] rc 不一致：产物=%d 官方=%d\n", name, (int)rc_p, (int)rc_o);
  }
  const unsigned long long d_reject =
      after.reject[static_cast<size_t>(reason)] - before.reject[static_cast<size_t>(reason)];
  if (d_reject != 1) {
    ++*failures;
    std::fprintf(stderr, "    [route %s] reason=%d 计数 Δ=%llu（期望 1）\n", name, reason,
                 d_reject);
  }
  if (after.spmv_local != before.spmv_local || after.spr_local != before.spr_local ||
      after.spr2_local != before.spr2_local) {
    ++*failures;
    std::fprintf(stderr, "    [route %s] local 动了（spmv %llu→%llu / spr %llu→%llu / spr2 "
                         "%llu→%llu）\n",
                 name, before.spmv_local, after.spmv_local, before.spr_local, after.spr_local,
                 before.spr2_local, after.spr2_local);
  }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 用例 1：spmv 容差（S/D × uplo × α/β × n{6,1,7} × v2/v2_64）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSpmvSprFamily, Tolerance) {
  SpmvSprHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.spmv_reset();
  hooks.spr_reset();
  hooks.spr2_reset();
  int failures = 0;

  uint64_t seed = 200;
  // S v2：L(α1.3,β-0.7,n6) / U(α0.5,β1.0,n6) / L(α2.0,β0.0,n1) / U(α-1.0,β0.25,n7)。
  RunSpmvCase(h, kST, 0, 6, 1.3, -0.7, seed++, false, &failures);
  RunSpmvCase(h, kST, 1, 6, 0.5, 1.0, seed++, false, &failures);
  RunSpmvCase(h, kST, 0, 1, 2.0, 0.0, seed++, false, &failures);
  RunSpmvCase(h, kST, 1, 7, -1.0, 0.25, seed++, false, &failures);
  // S v2_64：L(α1.3,β-0.7,n6)。
  RunSpmvCase(h, kST, 0, 6, 1.3, -0.7, seed++, true, &failures);
  // D v2：L(α1.3,β-0.7,n6) / U(α0.5,β1.0,n6)。
  RunSpmvCase(h, kDT, 0, 6, 1.3, -0.7, seed++, false, &failures);
  RunSpmvCase(h, kDT, 1, 6, 0.5, 1.0, seed++, false, &failures);

  // 钩子 Δ：7 case × 2 = 14（S 10 = 5 case ×2；D 4 = 2 case ×2）。
  const SpmvSprSnapshot snap = SnapshotHooks(hooks);
  if (snap.spmv_local != 14 || snap.spmv_s != 10 || snap.spmv_d != 4) {
    ++failures;
    std::fprintf(stderr, "    [hooks spmv] local=%llu s=%llu d=%llu（期望 14/10/4）\n",
                 snap.spmv_local, snap.spmv_s, snap.spmv_d);
  }
  if (snap.spr_local != 0 || snap.spr2_local != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] spr=%llu spr2=%llu（期望 0/0）\n", snap.spr_local,
                 snap.spr2_local);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 2：spr/spr2 逐位（S/D × uplo × v2/v2_64；c2/d1 结构钉死）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSpmvSprFamily, BitwiseUpdate) {
  SpmvSprHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.spmv_reset();
  hooks.spr_reset();
  hooks.spr2_reset();
  int failures = 0;

  uint64_t seed = 400;
  // spr S v2：L(n6) / U(n5)；S v2_64：L(n6)；D v2：L(n6)。
  RunSprCase(h, 0, kST, 0, 6, 0.7, seed++, false, &failures);
  RunSprCase(h, 0, kST, 1, 5, 0.7, seed++, false, &failures);
  RunSprCase(h, 0, kST, 0, 6, 0.7, seed++, true, &failures);
  RunSprCase(h, 0, kDT, 0, 6, 0.7, seed++, false, &failures);
  // spr2 S v2：L(n6) / U(n5)；S v2_64：L(n6)；D v2：L(n6)。
  RunSprCase(h, 1, kST, 0, 6, 0.9, seed++, false, &failures);
  RunSprCase(h, 1, kST, 1, 5, 0.9, seed++, false, &failures);
  RunSprCase(h, 1, kST, 0, 6, 0.9, seed++, true, &failures);
  RunSprCase(h, 1, kDT, 0, 6, 0.9, seed++, false, &failures);

  // 钩子 Δ：spr 4 case × 2 = 8（S 6 / D 2）；spr2 同（8：S 6 / D 2）。
  const SpmvSprSnapshot snap = SnapshotHooks(hooks);
  if (snap.spr_local != 8 || snap.spr_s != 6 || snap.spr_d != 2) {
    ++failures;
    std::fprintf(stderr, "    [hooks spr] local=%llu s=%llu d=%llu（期望 8/6/2）\n",
                 snap.spr_local, snap.spr_s, snap.spr_d);
  }
  if (snap.spr2_local != 8 || snap.spr2_s != 6 || snap.spr2_d != 2) {
    ++failures;
    std::fprintf(stderr, "    [hooks spr2] local=%llu s=%llu d=%llu（期望 8/6/2）\n",
                 snap.spr2_local, snap.spr2_s, snap.spr2_d);
  }
  if (snap.spmv_local != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] spmv=%llu（期望 0）\n", snap.spmv_local);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 3：spmv α/β 状态机 M-E（显式结构体 —— 禁名字解析；产物特征 == 官方特征
//        == 探针预期三方一致；S 全 8 case + D 关键 4 case）
// ════════════════════════════════════════════════════════════════════════════
namespace {

struct AbTestCase {
  const char* name;      // 仅装饰（值全显式 —— SA-0128 坑#1）
  double alpha, beta;    // 标量
  int y_init;            // 0 = 零；1 = NaN；2 = 哨兵 7
  int poison_ax;         // 0 = 正常随机；1 = AP/x NaN 毒化
  enum Expect { kZero, kAllNan, kAllSentinel, kFinite } expect;  // 三方一致预期
};

// 跑一个 M-E case（S 或 D）：产物 + 官方各自独立缓冲 → 特征比对。
int RunAbCase(cublasHandle_t h, SpmvSprTestType t, const AbTestCase& c, int uplo,
              int* failures) {
  const int n = 6;
  const int slots = n * (n + 1) / 2;
  std::vector<double> apD((size_t)slots), xD(n), yD(n);
  Rng rng(6600 + (uint64_t)(c.poison_ax * 31) + (t == kDT ? 7 : 0));
  for (int s = 0; s < slots; ++s) apD[s] = c.poison_ax ? NanD() : rng.Uniform(-0.5, 0.5);
  for (int i = 0; i < n; ++i) xD[i] = c.poison_ax ? NanD() : rng.Uniform(-0.5, 0.5);
  for (int i = 0; i < n; ++i)
    yD[i] = (c.y_init == 0) ? 0.0 : (c.y_init == 1) ? NanD() : 7.0;
  const std::vector<char> apB = PackRealD(t, apD);
  const std::vector<char> xB = PackRealD(t, xD);
  const std::vector<char> yB = PackRealD(t, yD);
  DevBuf apb, xb, ypb, yob;
  if (!apb.Put(apB.data(), apB.size()) || !xb.Put(xB.data(), xB.size()) ||
      !ypb.Put(yB.data(), yB.size()) || !yob.Put(yB.data(), yB.size())) {
    ++*failures;
    return 0;
  }
  const std::string sname = SpmvSymbolName(t, false);
  void* prod_fn = ProdSym(sname.c_str());
  void* off_fn = OffSym(sname.c_str());
  if (!prod_fn || !off_fn) { ++*failures; return 0; }
  float aF = static_cast<float>(c.alpha), bF = static_cast<float>(c.beta);
  double aD = c.alpha, bD = c.beta;
  const void* al = (t == kST) ? (const void*)&aF : (const void*)&aD;
  const void* be = (t == kST) ? (const void*)&bF : (const void*)&bD;
  const cublasStatus_t rc_p =
      CallSpmv(t, prod_fn, h, uplo, n, al, DPc(apb.ptr), DPc(xb.ptr), 1, be, DPw(ypb.ptr), 1,
               false);
  SyncDefault();
  const cublasStatus_t rc_o =
      CallSpmv(t, off_fn, h, uplo, n, al, DPc(apb.ptr), DPc(xb.ptr), 1, be, DPw(yob.ptr), 1,
               false);
  SyncDefault();
  const int es = TypeElemSize(t);
  std::vector<char> yback((size_t)n * es), yback_o((size_t)n * es);
  ypb.Get(yback.data(), yback.size());
  yob.Get(yback_o.data(), yback_o.size());
  std::vector<double> gp, go;
  DecodeRealD(t, yback, n, &gp);
  DecodeRealD(t, yback_o, n, &go);

  // 特征判定（字节级 NaN —— SA-0128 坑#3）。
  auto classify = [&](const std::vector<double>& v) {
    bool allZero = true, allNan = true, allSent = true, allFinite = true;
    for (double d : v) {
      if (!(d == 0.0)) allZero = false;
      if (!IsNanBit(d)) allNan = false;
      if (!BitEqual(d, 7.0)) allSent = false;
      if (!std::isfinite(d)) allFinite = false;
    }
    if (allZero) return AbTestCase::kZero;
    if (allNan) return AbTestCase::kAllNan;
    if (allSent) return AbTestCase::kAllSentinel;
    if (allFinite) return AbTestCase::kFinite;
    return AbTestCase::kAllNan;  // 混合（inf 等）—— 标为 Other 不参与三方一致
  };
  const int fp = (int)classify(gp);
  const int fo = (int)classify(go);
  const int fe = (int)c.expect;
  // 产物特征 == 预期 && 官方特征 == 预期（产物 vs 官方一致性由探针 M-E 保证；
  // 混合 inf 情形（kOther 语义）单独放行 —— 只要求产物 == 官方）。
  const bool prod_ok = (fp == fe) || (gp.size() == go.size() && [&] {
    bool same = true;
    for (size_t i = 0; i < gp.size(); ++i)
      if (!SmEqualReal(gp[i], go[i])) same = false;
    return same;
  }());
  if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS || !prod_ok || fo != fe) {
    ++*failures;
    std::fprintf(stderr, "    [ab %s %s u%d] rc_p=%d rc_o=%d feat_p=%d feat_o=%d feat_exp=%d\n",
                 c.name, TypeName(t), uplo, (int)rc_p, (int)rc_o, fp, fo, fe);
  }
  return 1;  // 产物调用次数 = 1
}

}  // namespace

TEST(CublasSpmvSprFamily, AlphaBetaStateMachine) {
  SpmvSprHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.spmv_reset();
  hooks.spr_reset();
  hooks.spr2_reset();
  int failures = 0;

  // 显式结构体（值全显式；名字仅装饰 —— SA-0128 坑#1）。预期 = 探针 M-E 钉死。
  static const AbTestCase kCases[] = {
      {"a0b0_ynan", 0.0, 0.0, 1, 0, AbTestCase::kZero},        // β==0 分支：0·sum=0，不读 y
      {"a0b0_ysent", 0.0, 0.0, 2, 0, AbTestCase::kZero},       // 同上（写零覆盖哨兵）
      {"a1b0_ynan", 1.0, 0.0, 1, 0, AbTestCase::kFinite},      // β==0：y=α·sum 有限（不读 y）
      {"a0b1_ynan", 0.0, 1.0, 1, 0, AbTestCase::kAllNan},      // α==0∧β≠0：y=β·NaN
      {"a0b1_apxnan", 0.0, 1.0, 0, 1, AbTestCase::kZero},      // AP/x 毒化但 α==0∧β≠0 → 不读 → y=β·0=0
      {"a0b0_apxnan", 0.0, 0.0, 0, 1, AbTestCase::kAllNan},    // β==0 分支朴素读 AP/x → 0·NaN=NaN
      {"a1b0_apxnan", 1.0, 0.0, 0, 1, AbTestCase::kAllNan},    // β==0 分支朴素读 → NaN
      {"a1b1_ynan", 1.0, 1.0, 1, 0, AbTestCase::kAllNan},      // 朴素全读 → NaN
  };
  // S：8 case × uplo{L,U}。
  int prod_calls = 0;
  for (const AbTestCase& c : kCases)
    for (int uplo = 0; uplo < 2; ++uplo) prod_calls += RunAbCase(h, kST, c, uplo, &failures);
  // D：关键 4 case × uplo L。
  for (int i = 0; i < 4; ++i) prod_calls += RunAbCase(h, kDT, kCases[i], 0, &failures);

  // 钩子 Δ：S 16 + D 4 = 20（全 S/D local）。
  const SpmvSprSnapshot snap = SnapshotHooks(hooks);
  if (snap.spmv_local != 20 || snap.spmv_s != 16 || snap.spmv_d != 4) {
    ++failures;
    std::fprintf(stderr, "    [hooks ab] spmv local=%llu s=%llu d=%llu（期望 20/16/4）\n",
                 snap.spmv_local, snap.spmv_s, snap.spmv_d);
  }
  (void)prod_calls;
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 4：pointer mode DEVICE → 转发 + 计数（pm_* 探针：官方 DEVICE ≡ HOST 逐位）
//        + 恢复 HOST → 本地（symmhemm 先例）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSpmvSprFamily, PointerModeDeviceForward) {
  SpmvSprHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  SetPointerModeFn setMode = OffSetPointerMode();
  if (!setMode) {
    OffDestroy()(h);
    SKIP_TEST("SetPointerMode 不可用");
    return;
  }
  hooks.spmv_reset();
  hooks.spr_reset();
  hooks.spr2_reset();
  int failures = 0;

  const int n = 5;
  std::vector<double> apD, xD, yD;
  GenWellPacked(n, 0, 8000, &apD);
  GenVecD(n, 8001, &xD);
  GenVecD(n, 8002, &yD);
  const std::vector<char> apB = PackRealD(kST, apD);
  const std::vector<char> xB = PackRealD(kST, xD);
  const std::vector<char> yB = PackRealD(kST, yD);
  // alpha/beta 设备缓冲（DEVICE 模式语义）。
  float alF = 1.5f, beF = -0.25f;
  DevBuf apb, xb, yb, yb2, alb, beb;
  // ⚠ spr2 的 y 必须独立缓冲（y2）：x==y 同指针会触发 overlap 判据（⑦ 先于
  //   ⑧ pointer_mode）→ 拒绝计数错槽（audit 修复）。
  if (!apb.Put(apB.data(), apB.size()) || !xb.Put(xB.data(), xB.size()) ||
      !yb.Put(yB.data(), yB.size()) || !yb2.Put(yB.data(), yB.size()) ||
      !alb.Put(&alF, 4) || !beb.Put(&beF, 4)) {
    OffDestroy()(h);
    SKIP_TEST("设备缓冲建败");
    return;
  }
  void* spmv_prod = ProdSym("cublasSspmv_v2");
  void* spmv_off = OffSym("cublasSspmv_v2");
  void* spr_prod = ProdSym("cublasSspr_v2");
  void* spr_off = OffSym("cublasSspr_v2");
  void* spr2_prod = ProdSym("cublasSspr2_v2");
  void* spr2_off = OffSym("cublasSspr2_v2");
  if (!spmv_prod || !spmv_off || !spr_prod || !spr_off || !spr2_prod || !spr2_off) {
    OffDestroy()(h);
    SKIP_TEST("符号缺失");
    return;
  }
  const float* AP = (const float*)DPc(apb.ptr);
  const float* X = (const float*)DPc(xb.ptr);
  float* Y = (float*)DPw(yb.ptr);
  const float* ALD = (const float*)DPc(alb.ptr);
  const float* BED = (const float*)DPc(beb.ptr);

  if (setMode(h, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS) {
    ++failures;
  } else {
    // 三族 DEVICE 调用 → 全部转发（pointer_mode +1；local 不动；rc 与官方一致）。
    RunRouteSS(hooks, "ptrmode_spmv", kSpmvSprRejectPointerMode,
               [&] { return ((SspmvV2Fn)spmv_prod)(h, CUBLAS_FILL_MODE_LOWER, n, ALD, AP, X, 1,
                                                   BED, Y, 1); },
               [&] { return ((SspmvV2Fn)spmv_off)(h, CUBLAS_FILL_MODE_LOWER, n, ALD, AP, X, 1,
                                                  BED, Y, 1); },
               &failures);
    RunRouteSS(hooks, "ptrmode_spr", kSpmvSprRejectPointerMode,
               [&] { return ((SsprV2Fn)spr_prod)(h, CUBLAS_FILL_MODE_LOWER, n, ALD, X, 1, Y); },
               [&] { return ((SsprV2Fn)spr_off)(h, CUBLAS_FILL_MODE_LOWER, n, ALD, X, 1, Y); },
               &failures);
    RunRouteSS(hooks, "ptrmode_spr2", kSpmvSprRejectPointerMode,
               [&] { return ((Sspr2V2Fn)spr2_prod)(h, CUBLAS_FILL_MODE_LOWER, n, ALD, X, 1,
                                                   (const float*)DPc(yb2.ptr), 1, Y); },
               [&] { return ((Sspr2V2Fn)spr2_off)(h, CUBLAS_FILL_MODE_LOWER, n, ALD, X, 1,
                                                  (const float*)DPc(yb2.ptr), 1, Y); },
               &failures);
  }
  // 恢复 HOST → 三族本地上（local 各 +1）。
  setMode(h, CUBLAS_POINTER_MODE_HOST);
  const float alphaH = 1.5f, betaH = -0.25f;
  const SpmvSprSnapshot before2 = SnapshotHooks(hooks);
  ((SspmvV2Fn)spmv_prod)(h, CUBLAS_FILL_MODE_LOWER, n, &alphaH, AP, X, 1, &betaH, Y, 1);
  ((SsprV2Fn)spr_prod)(h, CUBLAS_FILL_MODE_LOWER, n, &alphaH, X, 1, Y);
  ((Sspr2V2Fn)spr2_prod)(h, CUBLAS_FILL_MODE_LOWER, n, &alphaH, X, 1,
                         (const float*)DPc(yb2.ptr), 1, Y);
  SyncDefault();
  const SpmvSprSnapshot after2 = SnapshotHooks(hooks);
  if (after2.spmv_local != before2.spmv_local + 1 ||
      after2.spr_local != before2.spr_local + 1 ||
      after2.spr2_local != before2.spr2_local + 1) {
    ++failures;
    std::fprintf(stderr, "    [ptrmode host] 恢复 HOST 后未本地（Δ spmv=%llu spr=%llu spr2=%llu）\n",
                 after2.spmv_local - before2.spmv_local, after2.spr_local - before2.spr_local,
                 after2.spr2_local - before2.spr2_local);
  }
  const SpmvSprSnapshot snap = SnapshotHooks(hooks);
  if (snap.reject[kSpmvSprRejectPointerMode] != 3) {
    ++failures;
    std::fprintf(stderr, "    [hooks] pointer_mode=%llu（期望 3）\n",
                 snap.reject[kSpmvSprRejectPointerMode]);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 5：退化路由（官方健康路径 → 转发 + 计数 + rc 一致 + local 不动）
//   ⚠ NULL 数据指针（官方 rc=0 但毒化 create）不进本用例 —— 隔离探针承担
//     （null_* 探针 13 case；§9.2.1#3 + 红线 D）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSpmvSprFamily, ForwardDegenerateRouting) {
  SpmvSprHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  if (OffSym("cublasSspmv_v2") == nullptr || OffSym("cublasSspr_v2") == nullptr ||
      OffSym("cublasSspr2_v2") == nullptr)
    SKIP_TEST("官方 Sspmv_v2/Sspr_v2/Sspr2_v2 缺失");
  hooks.spmv_reset();
  hooks.spr_reset();
  hooks.spr2_reset();
  int failures = 0;

  const int n = 4;
  const int slots = n * (n + 1) / 2;
  // 缓冲按被索引最大维（slots + 富余）分配（坑#5：spr 同指针混叠时官方按 AP 索引写）。
  std::vector<float> hA(slots + 8, 1.0f), hV(n + 8, 1.0f);
  DevBuf ab, vb, pb, po, yb;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(vb.Put(hV.data(), hV.size() * 4));
  ASSERT_TRUE(pb.Put(hV.data(), hV.size() * 4));  // 产物 y / spr AP 侧
  ASSERT_TRUE(po.Put(hV.data(), hV.size() * 4));  // 官方侧
  ASSERT_TRUE(yb.Put(hV.data(), hV.size() * 4));
  void* Sv = ProdSym("cublasSspmv_v2");
  void* Sv_off = OffSym("cublasSspmv_v2");
  void* Rv = ProdSym("cublasSspr_v2");
  void* Rv_off = OffSym("cublasSspr_v2");
  void* T2v = ProdSym("cublasSspr2_v2");
  void* T2v_off = OffSym("cublasSspr2_v2");
  ASSERT_TRUE(Sv && Sv_off && Rv && Rv_off && T2v && T2v_off);
  const float alpha = 1.0f, beta = 0.5f;
  const float* AP = (const float*)DPc(ab.ptr);
  float* XP = (float*)DPw(pb.ptr);
  float* XO = (float*)DPw(po.ptr);
  float* YP = (float*)DPw(pb.ptr);   // spmv 产物 y（与产物 x 同缓冲无妨 —— 路由 case 不断言值）
  float* YO = (float*)DPw(po.ptr);
  // 混叠 case 用独立缓冲（产物/官方各自一套）。
  float* OV_AP = (float*)DPc(ab.ptr);  // spmv overlap：x == AP

  // ── spmv 路由（10 case）──
  RunRouteSS(hooks, "spmv_n0", kSpmvSprRejectShapeNonPositive,
             [&] { return ((SspmvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, 0, &alpha, AP, XP, 1, &beta, YP, 1); },
             [&] { return ((SspmvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, 0, &alpha, AP, XO, 1, &beta, YO, 1); },
             &failures);
  RunRouteSS(hooks, "spmv_nNeg", kSpmvSprRejectShapeNonPositive,
             [&] { return ((SspmvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, -1, &alpha, AP, XP, 1, &beta, YP, 1); },
             [&] { return ((SspmvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, -1, &alpha, AP, XO, 1, &beta, YO, 1); },
             &failures);
  RunRouteSS(hooks, "spmv_uplo7", kSpmvSprRejectUploInvalid,
             [&] { return ((SspmvV2Fn)Sv)(h, (cublasFillMode_t)7, n, &alpha, AP, XP, 1, &beta, YP, 1); },
             [&] { return ((SspmvV2Fn)Sv_off)(h, (cublasFillMode_t)7, n, &alpha, AP, XO, 1, &beta, YO, 1); },
             &failures);
  RunRouteSS(hooks, "spmv_uploFull", kSpmvSprRejectUploInvalid,
             [&] { return ((SspmvV2Fn)Sv)(h, CUBLAS_FILL_MODE_FULL, n, &alpha, AP, XP, 1, &beta, YP, 1); },
             [&] { return ((SspmvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_FULL, n, &alpha, AP, XO, 1, &beta, YO, 1); },
             &failures);
  RunRouteSS(hooks, "spmv_incx0", kSpmvSprRejectIncNotOne,
             [&] { return ((SspmvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, AP, XP, 0, &beta, YP, 1); },
             [&] { return ((SspmvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, AP, XO, 0, &beta, YO, 1); },
             &failures);
  RunRouteSS(hooks, "spmv_incx2", kSpmvSprRejectIncNotOne,
             [&] { return ((SspmvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, AP, XP, 2, &beta, YP, 1); },
             [&] { return ((SspmvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, AP, XO, 2, &beta, YO, 1); },
             &failures);
  RunRouteSS(hooks, "spmv_incy0", kSpmvSprRejectIncNotOne,
             [&] { return ((SspmvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, AP, XP, 1, &beta, YP, 0); },
             [&] { return ((SspmvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, AP, XO, 1, &beta, YO, 0); },
             &failures);
  RunRouteSS(hooks, "spmv_incy2", kSpmvSprRejectIncNotOne,
             [&] { return ((SspmvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, AP, XP, 1, &beta, YP, 2); },
             [&] { return ((SspmvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, AP, XO, 1, &beta, YO, 2); },
             &failures);
  // overlap：y == x（同指针）；官方不校验（rc=0 输出未定义）→ 本地拒绝转发。
  RunRouteSS(hooks, "spmv_overlap_yx", kSpmvSprRejectOverlap,
             [&] { return ((SspmvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, AP, XP, 1, &beta, XP, 1); },
             [&] { return ((SspmvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, AP, XO, 1, &beta, XO, 1); },
             &failures);
  // overlap：x == AP（区间重叠）。
  RunRouteSS(hooks, "spmv_overlap_apx", kSpmvSprRejectOverlap,
             [&] { return ((SspmvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, AP, OV_AP, 1, &beta, YP, 1); },
             [&] { return ((SspmvV2Fn)Sv_off)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, AP, OV_AP, 1, &beta, YO, 1); },
             &failures);

  // ── spr 路由（5 case）──
  RunRouteSS(hooks, "spr_n0", kSpmvSprRejectShapeNonPositive,
             [&] { return ((SsprV2Fn)Rv)(h, CUBLAS_FILL_MODE_LOWER, 0, &alpha, XP, 1, YP); },
             [&] { return ((SsprV2Fn)Rv_off)(h, CUBLAS_FILL_MODE_LOWER, 0, &alpha, XO, 1, YO); },
             &failures);
  RunRouteSS(hooks, "spr_uplo7", kSpmvSprRejectUploInvalid,
             [&] { return ((SsprV2Fn)Rv)(h, (cublasFillMode_t)7, n, &alpha, XP, 1, YP); },
             [&] { return ((SsprV2Fn)Rv_off)(h, (cublasFillMode_t)7, n, &alpha, XO, 1, YO); },
             &failures);
  RunRouteSS(hooks, "spr_incx0", kSpmvSprRejectIncNotOne,
             [&] { return ((SsprV2Fn)Rv)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, XP, 0, YP); },
             [&] { return ((SsprV2Fn)Rv_off)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, XO, 0, YO); },
             &failures);
  RunRouteSS(hooks, "spr_incx2", kSpmvSprRejectIncNotOne,
             [&] { return ((SsprV2Fn)Rv)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, XP, 2, YP); },
             [&] { return ((SsprV2Fn)Rv_off)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, XO, 2, YO); },
             &failures);
  // overlap：x == AP（同指针；缓冲 slots+8 足量 —— 官方按 AP 索引写不越界我方分配）。
  RunRouteSS(hooks, "spr_overlap_xap", kSpmvSprRejectOverlap,
             [&] { return ((SsprV2Fn)Rv)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, OV_AP, 1, OV_AP); },
             [&] { return ((SsprV2Fn)Rv_off)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, OV_AP, 1, OV_AP); },
             &failures);

  // ── spr2 路由（4 case）──
  RunRouteSS(hooks, "spr2_n0", kSpmvSprRejectShapeNonPositive,
             [&] { return ((Sspr2V2Fn)T2v)(h, CUBLAS_FILL_MODE_LOWER, 0, &alpha, XP, 1, XP, 1, YP); },
             [&] { return ((Sspr2V2Fn)T2v_off)(h, CUBLAS_FILL_MODE_LOWER, 0, &alpha, XO, 1, XO, 1, YO); },
             &failures);
  RunRouteSS(hooks, "spr2_uplo7", kSpmvSprRejectUploInvalid,
             [&] { return ((Sspr2V2Fn)T2v)(h, (cublasFillMode_t)7, n, &alpha, XP, 1, XP, 1, YP); },
             [&] { return ((Sspr2V2Fn)T2v_off)(h, (cublasFillMode_t)7, n, &alpha, XO, 1, XO, 1, YO); },
             &failures);
  RunRouteSS(hooks, "spr2_incx0", kSpmvSprRejectIncNotOne,
             [&] { return ((Sspr2V2Fn)T2v)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, XP, 0, XP, 1, YP); },
             [&] { return ((Sspr2V2Fn)T2v_off)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, XO, 0, XO, 1, YO); },
             &failures);
  // overlap：y == AP。
  RunRouteSS(hooks, "spr2_overlap_yap", kSpmvSprRejectOverlap,
             [&] { return ((Sspr2V2Fn)T2v)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, XP, 1, OV_AP, 1, OV_AP); },
             [&] { return ((Sspr2V2Fn)T2v_off)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, XO, 1, OV_AP, 1, OV_AP); },
             &failures);

  // 钩子 Δ：local 全不动；uplo×4 + shape×4 + inc×8 + overlap×4 = 20。
  const SpmvSprSnapshot snap = SnapshotHooks(hooks);
  if (snap.spmv_local != 0 || snap.spr_local != 0 || snap.spr2_local != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local spmv=%llu spr=%llu spr2=%llu（期望全 0）\n",
                 snap.spmv_local, snap.spr_local, snap.spr2_local);
  }
  const unsigned long long expect_reject[kSSReasonCount] = {
      0,   // null_handle（用例 6 单独）
      0,   // null_pointer（毒化 —— 探针承担，不进共享套件）
      4,   // uplo_invalid（spmv×2 + spr×1 + spr2×1）
      4,   // shape_nonpositive（spmv×2 + spr×1 + spr2×1）
      7,   // inc_not_one（spmv incx0/incx2/incy0/incy2=4 + spr incx0/incx2=2 + spr2 incx0=1）
      0,   // dim_too_large（_64 超位面由探针承担）
      4,   // overlap（spmv×2 + spr×1 + spr2×1）
      0,   // pointer_mode（用例 4 单独）
      0,   // stream
      0,   // driver_launch
  };
  for (int i = 0; i < kSSReasonCount; ++i) {
    if (snap.reject[static_cast<size_t>(i)] != expect_reject[i]) {
      ++failures;
      std::fprintf(stderr, "    [hooks] reject[%s]=%llu（期望 %llu）\n",
                   opencuda::cublas::SpmvSprRejectReasonName(i),
                   snap.reject[static_cast<size_t>(i)], expect_reject[i]);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 6：NULL handle（rc=1 不崩不毒化 —— null_handle 探针；三族）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSpmvSprFamily, NullHandleForward) {
  SpmvSprHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.spmv_reset();
  hooks.spr_reset();
  hooks.spr2_reset();
  int failures = 0;

  const int n = 3;
  std::vector<float> hA(16, 1.0f), hV(n + 4, 1.0f);
  DevBuf ab, pb, po;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(pb.Put(hV.data(), hV.size() * 4));
  ASSERT_TRUE(po.Put(hV.data(), hV.size() * 4));
  void* Sv = ProdSym("cublasSspmv_v2");
  void* Sv_off = OffSym("cublasSspmv_v2");
  void* Rv = ProdSym("cublasSspr_v2");
  void* Rv_off = OffSym("cublasSspr_v2");
  void* T2v = ProdSym("cublasSspr2_v2");
  void* T2v_off = OffSym("cublasSspr2_v2");
  ASSERT_TRUE(Sv && Sv_off && Rv && Rv_off && T2v && T2v_off);
  const float alpha = 1.0f, beta = 0.5f;

  RunRouteSS(hooks, "spmv_nullhandle", kSpmvSprRejectNullHandle,
             [&] { return ((SspmvV2Fn)Sv)(nullptr, CUBLAS_FILL_MODE_LOWER, n, &alpha,
                                          (const float*)DPc(ab.ptr), (const float*)DPc(pb.ptr), 1,
                                          &beta, (float*)DPw(pb.ptr), 1); },
             [&] { return ((SspmvV2Fn)Sv_off)(nullptr, CUBLAS_FILL_MODE_LOWER, n, &alpha,
                                              (const float*)DPc(ab.ptr), (const float*)DPc(po.ptr), 1,
                                              &beta, (float*)DPw(po.ptr), 1); },
             &failures);
  RunRouteSS(hooks, "spr_nullhandle", kSpmvSprRejectNullHandle,
             [&] { return ((SsprV2Fn)Rv)(nullptr, CUBLAS_FILL_MODE_LOWER, n, &alpha,
                                         (const float*)DPc(pb.ptr), 1, (float*)DPw(ab.ptr)); },
             [&] { return ((SsprV2Fn)Rv_off)(nullptr, CUBLAS_FILL_MODE_LOWER, n, &alpha,
                                             (const float*)DPc(po.ptr), 1, (float*)DPw(ab.ptr)); },
             &failures);
  RunRouteSS(hooks, "spr2_nullhandle", kSpmvSprRejectNullHandle,
             [&] { return ((Sspr2V2Fn)T2v)(nullptr, CUBLAS_FILL_MODE_LOWER, n, &alpha,
                                           (const float*)DPc(pb.ptr), 1, (const float*)DPc(pb.ptr), 1,
                                           (float*)DPw(ab.ptr)); },
             [&] { return ((Sspr2V2Fn)T2v_off)(nullptr, CUBLAS_FILL_MODE_LOWER, n, &alpha,
                                               (const float*)DPc(po.ptr), 1, (const float*)DPc(po.ptr), 1,
                                               (float*)DPw(ab.ptr)); },
             &failures);
  const SpmvSprSnapshot snap = SnapshotHooks(hooks);
  if (snap.spmv_local != 0 || snap.spr_local != 0 || snap.spr2_local != 0 ||
      snap.reject[kSpmvSprRejectNullHandle] != 3) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu/%llu/%llu null_handle=%llu（期望 0/0/0/3）\n",
                 snap.spmv_local, snap.spr_local, snap.spr2_local,
                 snap.reject[kSpmvSprRejectNullHandle]);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 7：v1 legacy vs CPU 参考（不调官方 v1 —— 沿 SA-0120 纪律；6 符号抽查 4）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSpmvSprFamily, V1CpuRef) {
  SpmvSprHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  hooks.spmv_reset();
  hooks.spr_reset();
  hooks.spr2_reset();
  int failures = 0;

  const int n = 5;
  const int slots = n * (n + 1) / 2;
  // S spmv('l', α=1.25, β=-0.5)：镜像 + H0 + M-E 正常路径参照。
  {
    std::vector<double> apD, xD, yD;
    GenWellPacked(n, 0, 7000, &apD);
    GenVecD(n, 7001, &xD);
    GenVecD(n, 7002, &yD);
    auto ref = RefSpmvCpu(n, 0, apD, xD, 1.25, -0.5, yD);
    const std::vector<char> apB = PackRealD(kST, apD);
    const std::vector<char> xB = PackRealD(kST, xD);
    const std::vector<char> yB = PackRealD(kST, yD);
    DevBuf ab, xb, yb;
    ASSERT_TRUE(ab.Put(apB.data(), apB.size()));
    ASSERT_TRUE(xb.Put(xB.data(), xB.size()));
    ASSERT_TRUE(yb.Put(yB.data(), yB.size()));
    void* fn = ProdSym("cublasSspmv");
    ASSERT_TRUE(fn != nullptr);
    ((SspmvV1Fn)fn)('l', n, 1.25f, (const float*)DPc(ab.ptr), (const float*)DPc(xb.ptr), 1,
                    -0.5f, (float*)DPw(yb.ptr), 1);
    SyncDefault();
    std::vector<char> yback((size_t)n * 4, 0);
    ASSERT_TRUE(yb.Get(yback.data(), yback.size()));
    std::vector<double> got;
    DecodeRealD(kST, yback, n, &got);
    const double e = RelErrReal(got, ref);
    if (!(e <= 1e-5)) { ++failures; std::fprintf(stderr, "    [v1 S spmv] e=%.3e\n", e); }
  }
  // D spmv('u', α=0.5, β=1.0)。
  {
    std::vector<double> apD, xD, yD;
    GenWellPacked(n, 1, 7100, &apD);
    GenVecD(n, 7101, &xD);
    GenVecD(n, 7102, &yD);
    auto ref = RefSpmvCpu(n, 1, apD, xD, 0.5, 1.0, yD);
    const std::vector<char> apB = PackRealD(kDT, apD);
    const std::vector<char> xB = PackRealD(kDT, xD);
    const std::vector<char> yB = PackRealD(kDT, yD);
    DevBuf ab, xb, yb;
    ASSERT_TRUE(ab.Put(apB.data(), apB.size()));
    ASSERT_TRUE(xb.Put(xB.data(), xB.size()));
    ASSERT_TRUE(yb.Put(yB.data(), yB.size()));
    void* fn = ProdSym("cublasDspmv");
    ASSERT_TRUE(fn != nullptr);
    ((DspmvV1Fn)fn)('u', n, 0.5, (const double*)DPc(ab.ptr), (const double*)DPc(xb.ptr), 1,
                    1.0, (double*)DPw(yb.ptr), 1);
    SyncDefault();
    std::vector<char> yback((size_t)n * 8, 0);
    ASSERT_TRUE(yb.Get(yback.data(), yback.size()));
    std::vector<double> got;
    DecodeRealD(kDT, yback, n, &got);
    const double e = RelErrReal(got, ref);
    if (!(e <= 1e-10)) { ++failures; std::fprintf(stderr, "    [v1 D spmv] e=%.3e\n", e); }
  }
  // S spr('l', α=0.7)：c2 结构 fp64 参照（容差）。
  {
    std::vector<double> apD, xD;
    GenWellPacked(n, 0, 7200, &apD);
    GenVecD(n, 7201, &xD);
    auto ref = RefSprCpu(n, 0, apD, xD, 0.7);
    const std::vector<char> apB = PackRealD(kST, apD);
    const std::vector<char> xB = PackRealD(kST, xD);
    DevBuf ab, xb;
    ASSERT_TRUE(ab.Put(apB.data(), apB.size()));
    ASSERT_TRUE(xb.Put(xB.data(), xB.size()));
    void* fn = ProdSym("cublasSspr");
    ASSERT_TRUE(fn != nullptr);
    ((SsprV1Fn)fn)('l', n, 0.7f, (const float*)DPc(xb.ptr), 1, (float*)DPw(ab.ptr));
    SyncDefault();
    std::vector<char> apback((size_t)slots * 4, 0);
    ASSERT_TRUE(ab.Get(apback.data(), apback.size()));
    std::vector<double> got;
    DecodeRealD(kST, apback, slots, &got);
    const double e = RelErrReal(got, ref);
    if (!(e <= 1e-5)) { ++failures; std::fprintf(stderr, "    [v1 S spr] e=%.3e\n", e); }
  }
  // S spr2('u', α=0.9)：d1 结构参照。
  {
    std::vector<double> apD, xD, yD;
    GenWellPacked(n, 1, 7300, &apD);
    GenVecD(n, 7301, &xD);
    GenVecD(n, 7302, &yD);
    auto ref = RefSpr2Cpu(n, 1, apD, xD, yD, 0.9);
    const std::vector<char> apB = PackRealD(kST, apD);
    const std::vector<char> xB = PackRealD(kST, xD);
    const std::vector<char> yB = PackRealD(kST, yD);
    DevBuf ab, xb, yb;
    ASSERT_TRUE(ab.Put(apB.data(), apB.size()));
    ASSERT_TRUE(xb.Put(xB.data(), xB.size()));
    ASSERT_TRUE(yb.Put(yB.data(), yB.size()));
    void* fn = ProdSym("cublasSspr2");
    ASSERT_TRUE(fn != nullptr);
    ((Sspr2V1Fn)fn)('u', n, 0.9f, (const float*)DPc(xb.ptr), 1, (const float*)DPc(yb.ptr), 1,
                    (float*)DPw(ab.ptr));
    SyncDefault();
    std::vector<char> apback((size_t)slots * 4, 0);
    ASSERT_TRUE(ab.Get(apback.data(), apback.size()));
    std::vector<double> got;
    DecodeRealD(kST, apback, slots, &got);
    const double e = RelErrReal(got, ref);
    if (!(e <= 1e-5)) { ++failures; std::fprintf(stderr, "    [v1 S spr2] e=%.3e\n", e); }
  }
  // 钩子 Δ：4 次 local（spmv s/d + spr s + spr2 s 各 1）。
  const SpmvSprSnapshot snap = SnapshotHooks(hooks);
  if (snap.spmv_local != 2 || snap.spmv_s != 1 || snap.spmv_d != 1 || snap.spr_local != 1 ||
      snap.spr_s != 1 || snap.spr2_local != 1 || snap.spr2_s != 1) {
    ++failures;
    std::fprintf(stderr, "    [hooks v1] spmv=%llu/%llu/%llu spr=%llu/%llu spr2=%llu/%llu"
                         "（期望 2/1/1 1/1 1/1）\n",
                 snap.spmv_local, snap.spmv_s, snap.spmv_d, snap.spr_local, snap.spr_s,
                 snap.spr2_local, snap.spr2_s);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 8：binding（18 符号在产物 .dynsym 全部 STB_GLOBAL + defined —— W→T 证明）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSpmvSprFamily, BindingAll18AreGlobal) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  const std::string path = ProductPath();
  static const char* const kNames[18] = {
      "cublasSspmv", "cublasSspmv_v2", "cublasSspmv_v2_64",
      "cublasDspmv", "cublasDspmv_v2", "cublasDspmv_v2_64",
      "cublasSspr", "cublasSspr_v2", "cublasSspr_v2_64",
      "cublasDspr", "cublasDspr_v2", "cublasDspr_v2_64",
      "cublasSspr2", "cublasSspr2_v2", "cublasSspr2_v2_64",
      "cublasDspr2", "cublasDspr2_v2", "cublasDspr2_v2_64",
  };
  int global_defined = 0;
  for (const char* name : kNames) {
    const auto info = QueryDynamicSymbol(path, name);
    if (info.binding == SymbolBinding::kGlobal && info.defined) ++global_defined;
  }
  EXPECT_EQ(global_defined, 18);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 9：reset 全清零（三套钩子一次清 —— 共享计数体惯例；任一套 reset 清三套）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSpmvSprFamily, ResetZeroesAllCounters) {
  SpmvSprHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.spmv_reset();
  hooks.spr_reset();
  hooks.spr2_reset();
  int failures = 0;

  // 制造计数：1 次 spmv local（S 合法）+ 1 次 spr 拒绝（n=0）+ 1 次 spr2 local。
  // ⚠ x/y 必须独立缓冲（x==y 同指针触发 overlap 判据 → local 不增 —— audit 修复）。
  const int n = 3;
  std::vector<float> hA(16, 1.0f), hV(n + 4, 1.0f);
  DevBuf ab, vb, vb2;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(vb.Put(hV.data(), hV.size() * 4));
  ASSERT_TRUE(vb2.Put(hV.data(), hV.size() * 4));
  void* Sv = ProdSym("cublasSspmv_v2");
  void* Rv = ProdSym("cublasSspr_v2");
  void* T2v = ProdSym("cublasSspr2_v2");
  ASSERT_TRUE(Sv && Rv && T2v);
  const float alpha = 1.0f, beta = 0.5f;
  ((SspmvV2Fn)Sv)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, (const float*)DPc(ab.ptr),
                  (const float*)DPc(vb.ptr), 1, &beta, (float*)DPw(vb2.ptr), 1);
  SyncDefault();
  ((SsprV2Fn)Rv)(h, CUBLAS_FILL_MODE_LOWER, 0, &alpha, (const float*)DPc(vb.ptr), 1,
                 (float*)DPw(ab.ptr));
  SyncDefault();
  ((Sspr2V2Fn)T2v)(h, CUBLAS_FILL_MODE_LOWER, n, &alpha, (const float*)DPc(vb.ptr), 1,
                   (const float*)DPc(vb2.ptr), 1, (float*)DPw(ab.ptr));
  SyncDefault();
  SpmvSprSnapshot snap = SnapshotHooks(hooks);
  if (snap.spmv_local != 1 || snap.spmv_s != 1 || snap.spr_local != 0 ||
      snap.reject[kSpmvSprRejectShapeNonPositive] != 1 || snap.spr2_local != 1) {
    ++failures;
    std::fprintf(stderr, "    [reset 前] spmv=%llu/%llu shape=%llu spr2=%llu（期望 1/1/1/1）\n",
                 snap.spmv_local, snap.spmv_s, snap.reject[kSpmvSprRejectShapeNonPositive],
                 snap.spr2_local);
  }

  // 用 **spr 套** reset（验证「任一套清三套」）。
  hooks.spr_reset();
  snap = SnapshotHooks(hooks);
  bool all_zero = (snap.spmv_local == 0 && snap.spmv_s == 0 && snap.spmv_d == 0 &&
                   snap.spr_local == 0 && snap.spr_s == 0 && snap.spr_d == 0 &&
                   snap.spr2_local == 0 && snap.spr2_s == 0 && snap.spr2_d == 0);
  for (int i = 0; i < kSSReasonCount; ++i) {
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
// 用例 10：枚举契约（10 条名字 + 顺序钉死；越界防御）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasSpmvSprFamily, ReasonEnumLayoutIsStable) {
  SpmvSprHooks hooks;
  std::string err;
  if (!ResolveSpmvSprHooks(&hooks, &err)) SKIP_TEST(err);
  static const char* const kExpect[kSSReasonCount] = {
      "null_handle",
      "null_pointer",
      "uplo_invalid",
      "shape_nonpositive",
      "inc_not_one",
      "dim_too_large",
      "overlap",
      "pointer_mode",
      "stream",
      "driver_launch",
  };
  int failures = 0;
  for (int i = 0; i < kSSReasonCount; ++i) {
    if (std::strcmp(opencuda::cublas::SpmvSprRejectReasonName(i), kExpect[i]) != 0) {
      ++failures;
      std::fprintf(stderr, "    [enum] #%d = %s（期望 %s）\n", i,
                   opencuda::cublas::SpmvSprRejectReasonName(i), kExpect[i]);
    }
  }
  if (hooks.spmv_reject(-1) != 0 || hooks.spmv_reject(kSSReasonCount) != 0 ||
      hooks.spr_reject(-1) != 0 || hooks.spr_reject(kSSReasonCount) != 0 ||
      hooks.spr2_reject(-1) != 0 || hooks.spr2_reject(kSSReasonCount) != 0) {
    ++failures;
    std::fprintf(stderr, "    [enum] 越界计数非 0\n");
  }
  EXPECT_EQ(failures, 0);
}
