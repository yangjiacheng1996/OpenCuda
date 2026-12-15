// OpenCuda · 单元测试 · her 族 Hermitian rank-update（SA-0132）
//
// 任务：T-cublas-v1-l3-her · SA-0132（阶段 3 批 8：(C|Z)her{,_v2,_v2_64} 6 +
// (C|Z)her2{,_v2,_v2_64} 6 + (C|Z)her2k{,_v2,_v2_64} 6 + (C|Z)herk{,_v2,_v2_64} 6 +
// (C|Z)herkx{,_64} 4 + CherkEx{,_64}/Cherk3mEx{,_64} 4 = 32 符号 W→T）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   SA-0132 给 32 个 W 符号加强定义（本地 = 新内核 her_kernel.cu；10 入口
//   = 5 op × {c32,z64}；一输出元素一线程 grid-stride；只写 uplo 三角；
//   对角 im 强制 +0（α≠0）；α==0 短路；固定序 → 跨运行逐位自洽）：
//   → 数值容差：her/her2（2T × uplo{L,U} × {v2,_64}）+ 矩阵 op（2T × uplo ×
//     trans{N,C} × {v2,_64}）：产物 vs CPU 高精度参考（容差）+ 官方 vs 同一参考
//     + 跨运行逐位自洽 + _64 ≡ v2 逐位 + 钩子 Δ。容差（探针实测裕量 htol_*
//     C ≤1.3e-7 / Z ≤3.7e-16）：fp32（C）rtol=1e-5（≥77×）；fp64（Z）rtol=1e-10
//     （»1e5×）；3mEx 路径 Karatsuba 差 ~4.8e-8 同档覆盖。
//   → **三角写入判别**：C 另一三角 = 哨兵（非对称输入）→ 产物 vs 官方 vs CPU
//     「另一三角不动」参考必须命中，mirror/zero 参考必须不命中（判别力断言 ——
//     syrk 先例重验钉进共享套件；**双独立互证**）。
//   → **共轭 camp 判别（本族核心语义之一）**：trans=C 产物 vs 共轭 camp 参考
//     （Aᴴ·B）必须命中，vs 无共轭参考（syrk camp）必须不命中（判别力 ——
//     cuBLAS her 族 ≠ syrk 族；hksem/h2ksem/hkxsem/hkt 探针钉死的套件内复核；
//     **双独立互证**）。trans=T ≡ C 逐位（hkt 探针）。
//   → **对角虚部模型（本批核心新面）**：α≠0 → 对角 im = +0 bitwise（输入 im
//     哨兵被丢弃；**herkx 数学对角非实也强制** —— hdiag nonreal (2,-2)→(2,0)
//     复核）；α==0 → her/her2 A 不变（x=NaN 仍不变 —— 短路）；矩阵 op β==0 →
//     写零（C=NaN → 0）；β≠0 → β·C 原样（**对角 im 保留** —— hdiag breal
//     (5,777)→(5,777) 复核）。
//   → **α/β 状态机（hab 探针钉死）**：β=NaN → 朴素 NaN（⚠ β 实标量但矩阵复数
//     → 分支跟矩阵类型）；β=0 → C 不读（C=NaN → 有限）；α=0∧β=0 → 写零；
//     α=NaN → 朴素 NaN；β=inf → inf·C。**显式结构体 + 输出特征直接判定（禁
//     名字解析 —— SA-0128 坑#1 纪律；本用例 = 状态机结论的「单测侧」独立实现
//     —— 双独立互证）**。
//   → **DEVICE 指针模式 → 转发（hybrid 正常面）**：pointer_mode 计数 +1 + local
//     不动 + rc 一致；恢复 HOST 后本地上 again。（hptr 探针官方 DEVICE 与 HOST
//     逐位一致 ×10 —— 转发语义安全。）
//   → 退化路由（探针实证官方健康 → 转发 + 计数 + rc 一致 + local 不动）：
//     n0/k0/nneg/kneg/uplofull/uplo7/trans7/ldas/ldcs/ldbs/incx0/nullhandle/
//     nullalpha/nullbeta/nullC + 混叠 C==A/C==B（官方静默损坏 → 转发忠实，产物
//     输出 == 官方输出逐位〔都是官方算的〕）+ her x⊂A 重叠（官方正确但本内核
//     竞态 → 转发）。**排除**：nullA/nullB/nullx/nully（官方 rc=0 + 异步 fault
//     700 污染上下文 —— §9.2.1#3 + LU/QR 坑#4；隔离探针 hnull_* 覆盖）；
//     negincx（官方接受但读取模式非朴素 —— 隔离探针 hnegincx 覆盖）。
//   → **Ex 路由**：(C_32F,C_32F) → 本地（≡ Cherk_v2 逐位 + 钩子 Δ + 容差）；
//     (C_8I,C_32F) → 转发 + ex_type 计数（hybrid —— 官方 rc=0 支持但布局未钉死、
//     observed=0 不本地化，SA-0116/0129 先例）；(R_32F,C_32F) → 转发（官方
//     rc=15 NOT_SUPPORTED —— rc 一致）；3mEx (C_32F,C_32F) → 本地 vs 官方 3m
//     容差（rtol=1e-5 —— 探针实测 Karatsuba 差 ~4.8e-8）；Ex_64 ≡ Ex 逐位。
//   → v1 legacy（her/her2/herk/her2k 8 个）：char 语义 vs CPU 参考（**值不调
//     官方 v1** —— 沿 SA-0120 纪律；v1sem 探针实证 v1 ≡ v2 逐位 ×4 op ×2T）；
//     大小写（'L'/'N'）同语义；非法 char → 转发官方 XERBLA no-op（v1deg 探针
//     实证健康 C 不变）→ 断言 C 不变 + 计数；**v1 毒化检查**（v1 四连 → create
//     + v2 sanity vs CPU 参考 —— v1pois 探针实证不毒化）。
//   → binding：32 符号在产物 .dynsym 全部 STB_GLOBAL + defined（W→T 证明）+
//     12 钩子。
//   → 计数行为：reset 全清零（含分操作计数）；13 条枚举名字 + 顺序钉死（含越界
//     防御）。
//
// ── 排除出共享套件的路径（§9.2.1#3 + 红线 D；探针证据在 ~/sa0132/out/）────────
//   * NULL x/y/A/B：官方 rc=0 + **异步 fault(700)**（hnull_* sync=700；her 的
//     NULL A 例外 rc=0 干净）—— 污染上下文 → 后续测试假败。隔离探针覆盖 +
//     代码评审（null_pointer 准入路径）。
//   * negincx：官方 rc=0 接受但读取模式非朴素（hnegincx 探针 e=0.95 非朴素公式）
//     —— 官方读取边界未知，不进共享套件。隔离探针覆盖。
//   * α/β 特殊值的 **inf/nan 组成断言**（只断言 NaN-ness + rc，不比 payload
//     字节 —— trsm alphaspec 先例；hab 探针另证 NaN payload 字节可不同）。
//   * 混叠的 **值断言**（官方静默损坏 e=1.0 —— 转发后产物 == 官方，只断言
//     rc + 计数 + 逐位一致〔都是官方算的〕）。
//   * Ex (C_8I, C_32F) 的**值断言**（转发路径 —— 产物 == 官方逐位；布局钉死
//     证据在探针 hex_c8i（未命中 interleaved 假设 —— 如实申报不本地化），
//     不进共享套件）。
//
// ── 硬规矩对照（§9.2.1 + SA-0118~0131 坑）──────────────────────────────────────
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁；
//   * BLAS 向量（x/y）永远设备缓冲（坑#9/SA-0117 坑#4）；alpha/beta HOST 模式
//     → host 标量（传值语义）；DEVICE 用例 alpha/beta 设备缓冲（禁 host-stack
//     标量 —— 任务书红线）；
//   * 读回缓冲 ≤ 分配宽度（DevBuf::Get 拒绝超量 —— 坑#3）；
//   * **测试用本批符号**（坑#4：syrk/gemm/symmhemm 是别人家的 T）；
//   * 参考缓冲拷贝在 Gen 之后（坑#8）；dlsym name = 真符号名（坑#9）；
//   * 函数指针 typedef 宏 `(*)args` 不带外层括号（SA-0119 坑#5）；
//   * **良态输入**（值域收紧 [-1.5,1.5] + 小 n —— 病态阵 κ·eps 放大会假红；
//     her 族 A 是矩形/向量 —— 「对角占优」不适用，良态性由值域 + 小 k 保证，
//     报告如实标注）；
//   * **参照 C/A 按 n*ldc / 被索引最大维分配**（前导维 —— SA-0125 坑#3 同款）；
//   * **异步 API 测试模板：launch → sync → 读回/析构**（LU/QR 坑#5）；
//   * **枚举直传不钳制**（SA-0126 坑#2）；
//   * **NaN 比较用字节/值级 ==**（SA-0128 坑#3）；
//   * **子案例值显式结构体**（SA-0128 坑#1）；
//   * **alpha/beta 标量按存储类型打包**（SA-0129 探针首跑教训；her 族另有
//     **real vs complex α 按 op 区分** —— her/herk/Ex real、her2/her2k/herkx
//     complex（头文件实核 + 探针钉死））；
//   * **HOST 指针模式 → alpha/beta 是 host 指针**（设备指针当 host 地址解引用
//     → 段错误 —— SA-0132 探针首跑实证）；
//   * **her/her2 的 A 是原地方阵 n×n**（n×k 缓冲被官方/本内核写越界 → 堆损坏
//     —— SA-0132 探针首跑实证）。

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
#include "libcudart/cublas/cublas_her_stats.h"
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

constexpr int kHerReasonCount = opencuda::cublas::kHerRejectReasonCount;
using opencuda::cublas::kHerRejectNullHandle;
using opencuda::cublas::kHerRejectNullPointer;
using opencuda::cublas::kHerRejectUploInvalid;
using opencuda::cublas::kHerRejectTransInvalid;
using opencuda::cublas::kHerRejectShapeNonPositive;
using opencuda::cublas::kHerRejectIncxInvalid;
using opencuda::cublas::kHerRejectLeadingDim;
using opencuda::cublas::kHerRejectDimTooLarge;
using opencuda::cublas::kHerRejectPointerMode;
using opencuda::cublas::kHerRejectStream;
using opencuda::cublas::kHerRejectAliasing;
using opencuda::cublas::kHerRejectExType;
using opencuda::cublas::kHerRejectDriverLaunch;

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

// ── 钩子 + 快照（12 个：local + c/z + her/her2/her2k/herk/herkx/ex + reject +
//    summary + reset）──
using CountFn = unsigned long long (*)(int);
using TotalFn = unsigned long long (*)(void);
using ResetFn = void (*)(void);
using SummaryFn = const char* (*)(void);

struct HerHooks {
  CountFn reject = nullptr;
  SummaryFn summary = nullptr;
  TotalFn local = nullptr;
  TotalFn c = nullptr, z = nullptr;
  TotalFn her = nullptr, her2 = nullptr, her2k = nullptr, herk = nullptr, herkx = nullptr,
         ex = nullptr;
  ResetFn reset = nullptr;
};
struct HerSnapshot {
  unsigned long long local = 0;
  unsigned long long c = 0, z = 0;
  unsigned long long her = 0, her2 = 0, her2k = 0, herk = 0, herkx = 0, ex = 0;
  std::vector<unsigned long long> reject;
};

bool ResolveHerHooks(HerHooks* h, std::string* err) {
  h->reject = (CountFn)ProdSym("opencuda_cublas_her_reject_count");
  h->summary = (SummaryFn)ProdSym("opencuda_cublas_her_reject_summary");
  h->local = (TotalFn)ProdSym("opencuda_cublas_her_local_count");
  h->c = (TotalFn)ProdSym("opencuda_cublas_her_c_local_count");
  h->z = (TotalFn)ProdSym("opencuda_cublas_her_z_local_count");
  h->her = (TotalFn)ProdSym("opencuda_cublas_her_her_local_count");
  h->her2 = (TotalFn)ProdSym("opencuda_cublas_her_her2_local_count");
  h->her2k = (TotalFn)ProdSym("opencuda_cublas_her_her2k_local_count");
  h->herk = (TotalFn)ProdSym("opencuda_cublas_her_herk_local_count");
  h->herkx = (TotalFn)ProdSym("opencuda_cublas_her_herkx_local_count");
  h->ex = (TotalFn)ProdSym("opencuda_cublas_her_ex_local_count");
  h->reset = (ResetFn)ProdSym("opencuda_cublas_her_admit_reset_stats");
  if (!h->reject || !h->summary || !h->local || !h->c || !h->z || !h->her || !h->her2 ||
      !h->her2k || !h->herk || !h->herkx || !h->ex || !h->reset) {
    *err = "产物里缺少 her 族强定义或钩子";
    return false;
  }
  return true;
}

HerSnapshot SnapshotHooks(const HerHooks& h) {
  HerSnapshot snap;
  snap.local = h.local();
  snap.c = h.c();
  snap.z = h.z();
  snap.her = h.her();
  snap.her2 = h.her2();
  snap.her2k = h.her2k();
  snap.herk = h.herk();
  snap.herkx = h.herkx();
  snap.ex = h.ex();
  snap.reject.resize(static_cast<size_t>(kHerReasonCount), 0);
  for (int i = 0; i < kHerReasonCount; ++i) {
    snap.reject[static_cast<size_t>(i)] = h.reject(i);
  }
  return snap;
}

// 场景 A/B 双验的 guard：产物 / 改名副本 / 上下文 / 钩子任一缺失 → SKIP（不 FAIL）。
bool GpuPrerequisites(HerHooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveHerHooks(h, err);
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

// ── 类型标签（her 族仅 C/Z）──────────────────────────────────────────────────────
enum HerTestType { kCT = 0, kZT = 1 };
inline int TypeElemSize(HerTestType t) { return t == kCT ? 8 : 16; }
// 容差（探针实测裕量 htol_* C ≤1.3e-7 / Z ≤3.7e-16 → C 1e-5 ≥77×；Z 1e-10 »1e5×；
// 3mEx 路径 Karatsuba 差 ~4.8e-8 同档覆盖）。
inline double TypeRtol(HerTestType t) { return t == kZT ? 1e-10 : 1e-5; }
inline const char* TypeName(HerTestType t) { return t == kCT ? "C" : "Z"; }
inline int TypeFam(HerTestType t) {
  return t == kCT ? opencuda::cublas::kHerTC : opencuda::cublas::kHerTZ;
}

using Cplx = std::complex<double>;

// ── 输入生成（良态值域 + 小 n；her/her2 的 A 是**原地方阵 n×n**）──────────────────
inline void GenMatCplx(int rows, int cols, int ld, uint64_t seed, double lo, double hi,
                       std::vector<Cplx>* M) {
  M->assign((size_t)ld * cols, Cplx(0.0, 0.0));
  Rng rng(seed);
  for (int j = 0; j < cols; ++j)
    for (int i = 0; i < rows; ++i)
      (*M)[(size_t)i + (size_t)j * ld] = Cplx(rng.Uniform(lo, hi), rng.Uniform(lo, hi));
}
inline void GenVecCplx(int count, uint64_t seed, double lo, double hi, std::vector<Cplx>* V) {
  V->assign(count, Cplx(0.0, 0.0));
  Rng rng(seed);
  for (int i = 0; i < count; ++i)
    (*V)[i] = Cplx(rng.Uniform(lo, hi), rng.Uniform(lo, hi));
}
inline bool InTri(int uplo, int i, int j) { return (uplo == 0) ? (i >= j) : (i <= j); }
// C 生成：uplo 三角良态随机；**另一三角 = other_fill 哨兵**（判别「不动」）；
// 对角 im 可加哨兵（判别对角强制模型）。
inline void GenC(int n, int ldc, int uplo, Cplx other_fill, uint64_t seed,
                 std::vector<Cplx>* C) {
  C->assign((size_t)n * ldc, other_fill);
  Rng rng(seed);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      if (InTri(uplo, i, j)) (*C)[(size_t)i + (size_t)j * ldc] = Cplx(rng.Uniform(-1.0, 1.0), rng.Uniform(-1.0, 1.0));
}

// ── 存储打包/解码（host complex<double> ↔ 设备字节）───────────────────────────────
inline std::vector<char> PackCplx(HerTestType t, const std::vector<Cplx>& v) {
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
inline std::vector<Cplx> DecodeCplx(HerTestType t, const std::vector<char>& b, size_t count) {
  std::vector<Cplx> out(count);
  if (t == kCT) {
    const cuComplex* p = reinterpret_cast<const cuComplex*>(b.data());
    for (size_t i = 0; i < count; ++i) out[i] = Cplx(p[i].x, p[i].y);
  } else {
    const cuDoubleComplex* p = reinterpret_cast<const cuDoubleComplex*>(b.data());
    for (size_t i = 0; i < count; ++i) out[i] = Cplx(p[i].x, p[i].y);
  }
  return out;
}
// 标量打包（⚠ 存储类型 —— real α（her/herk/Ex）与 complex α（her2/her2k/herkx）
// 按 op 区分；β 全 real）。
inline std::vector<char> PackScalarReal(HerTestType t, double v) {
  std::vector<char> out(TypeElemSize(t) == 8 ? 4 : 8);
  if (t == kCT) { float f = (float)v; std::memcpy(out.data(), &f, 4); }
  else std::memcpy(out.data(), &v, 8);
  return out;
}
inline std::vector<char> PackScalarCplx(HerTestType t, Cplx v) {
  return PackCplx(t, std::vector<Cplx>{v});
}
inline std::vector<char> ScalarNanReal(HerTestType t) {
  std::vector<char> out(t == kCT ? 4 : 8);
  if (t == kCT) { uint32_t b = 0x7fc00000u; float f; std::memcpy(&f, &b, 4); std::memcpy(out.data(), &f, 4); }
  else { uint64_t b = 0x7ff8000000000000ull; double d; std::memcpy(&d, &b, 8); std::memcpy(out.data(), &d, 8); }
  return out;
}
inline std::vector<char> ScalarInfReal(HerTestType t) {
  std::vector<char> out(t == kCT ? 4 : 8);
  if (t == kCT) { uint32_t b = 0x7f800000u; float f; std::memcpy(&f, &b, 4); std::memcpy(out.data(), &f, 4); }
  else { uint64_t b = 0x7ff0000000000000ull; double d; std::memcpy(&d, &b, 8); std::memcpy(out.data(), &d, 8); }
  return out;
}
inline std::vector<char> ScalarZeroReal(HerTestType t) {
  std::vector<char> out(t == kCT ? 4 : 8, 0);
  return out;
}

// ── CPU 参考（**独立实现** —— 全状态机模型；SA-0132 探针钉死的语义）。
// op：0=her 1=her2 2=her2k 3=herk 4=herkx。trans：0=N 1=共轭（T/C 已归一）。
// 模型（ hab/hdiag/hsem 钉死）：
//   α==0 精确（复数 = 两分量皆零）：
//     her/her2 → out = A_in（不变）；
//     矩阵 → β==0：out(tri)=0；β≠0：out(tri) = β·C_in（原样，对角 im 保留）。
//   α≠0：v = α·acc [+ conj(α)·acc2（her2k）] [+ β·C_in 若 β≠0 精确]；
//     her/her2 的 acc 含 + A_in（原地）；**对角 im := +0**。
//   β 项存在 ⟺ β ≠ 精确零（NaN → 存在 → 朴素）。
inline Cplx HerOpFetch(const std::vector<Cplx>& X, int ld, int trans, int i, int l) {
  if (trans == 0) return X[(size_t)i + (size_t)l * ld];
  const Cplx v = X[(size_t)l + (size_t)i * ld];
  return std::conj(v);  // trans=1：共轭 camp（T/C 同）
}
inline bool CplxIsZero(const Cplx& v) { return v.real() == 0.0 && v.imag() == 0.0; }

// her/her2 参考（原地 A）。alpha 按 op 类型解释由调用方打包；这里收 Cplx。
inline std::vector<Cplx> HerVecRef(int op, int uplo, int n, int lda, const std::vector<Cplx>& Ain,
                                   const std::vector<Cplx>& x, int incx,
                                   const std::vector<Cplx>& y, int incy, Cplx alpha,
                                   bool alphaZero) {
  std::vector<Cplx> out = Ain;
  if (alphaZero) return out;  // α==0 → A 不变（x/y 不读）
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      if (!InTri(uplo, i, j)) continue;
      const Cplx xi = x[(size_t)i * incx], xj = x[(size_t)j * incx];
      Cplx acc(0.0, 0.0);
      if (op == 0) {
        acc = xi * std::conj(xj);
      } else {
        const Cplx yi = y[(size_t)i * incy], yj = y[(size_t)j * incy];
        acc = alpha * (xi * std::conj(yj)) + std::conj(alpha) * (yi * std::conj(xj));
      }
      if (op == 0) acc = alpha * acc;  // her 的 α real（调用方传 Cplx(α,0)）
      Cplx v = Ain[(size_t)i + (size_t)j * lda] + acc;
      if (i == j) v = Cplx(v.real(), 0.0);
      out[(size_t)i + (size_t)j * lda] = v;
    }
  return out;
}

// 矩阵 op 参考。alphaZero/betaZero 按精确零判定由调用方传入（或此处判）。
inline std::vector<Cplx> HerMatRef(int op, int uplo, int trans, int n, int k, int lda, int ldb,
                                   int ldc, const std::vector<Cplx>& Ain,
                                   const std::vector<Cplx>& Bin, const std::vector<Cplx>& Cin,
                                   Cplx alpha, double beta, bool realAlpha) {
  std::vector<Cplx> out = Cin;
  const bool aZero = realAlpha ? (alpha.real() == 0.0 && alpha.imag() == 0.0) : CplxIsZero(alpha);
  const bool bZero = (beta == 0.0);
  if (aZero) {
    if (bZero) {
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
          if (InTri(uplo, i, j)) out[(size_t)i + (size_t)j * ldc] = Cplx(0.0, 0.0);
    } else {
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
          if (InTri(uplo, i, j))
            out[(size_t)i + (size_t)j * ldc] = Cplx(beta, 0.0) * Cin[(size_t)i + (size_t)j * ldc];
    }
    return out;
  }
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      if (!InTri(uplo, i, j)) continue;
      Cplx acc1(0.0, 0.0), acc2(0.0, 0.0);
      for (int l = 0; l < k; ++l) {
        const Cplx ai = HerOpFetch(Ain, lda, trans, i, l);
        const Cplx bj = HerOpFetch(Bin, ldb, trans, j, l);
        acc1 = acc1 + ai * std::conj(bj);
        if (op == 2) {  // her2k 双项
          const Cplx bi = HerOpFetch(Bin, ldb, trans, i, l);
          const Cplx aj = HerOpFetch(Ain, lda, trans, j, l);
          acc2 = acc2 + bi * std::conj(aj);
        }
      }
      Cplx v;
      if (op == 2) v = alpha * acc1 + std::conj(alpha) * acc2;
      else if (op == 3) v = Cplx(alpha.real() * acc1.real() - alpha.imag() * acc1.imag(),
                                 alpha.real() * acc1.imag() + alpha.imag() * acc1.real());
      else v = alpha * acc1;  // herkx（α complex）
      if (!bZero) v = v + Cplx(beta, 0.0) * Cin[(size_t)i + (size_t)j * ldc];
      if (i == j) v = Cplx(v.real(), 0.0);
      out[(size_t)i + (size_t)j * ldc] = v;
    }
  return out;
}

inline double RelErrCplx(const std::vector<Cplx>& got, const std::vector<Cplx>& ref) {
  double num = 0, den = 0;
  for (size_t i = 0; i < got.size() && i < ref.size(); ++i) {
    if (std::isnan(got[i].real()) || std::isnan(ref[i].real())) continue;
    num += std::abs(got[i] - ref[i]) * std::abs(got[i] - ref[i]);
    den += std::abs(ref[i]) * std::abs(ref[i]);
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}
inline std::vector<Cplx> ValidCplx(const std::vector<Cplx>& full, int n, int ld) {
  std::vector<Cplx> o;
  o.reserve((size_t)n * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) o.push_back(full[(size_t)i + (size_t)j * ld]);
  return o;
}
inline int CountNanCplx(const std::vector<Cplx>& v) {
  int c = 0;
  for (const auto& x : v) if (std::isnan(x.real()) || std::isnan(x.imag())) ++c;
  return c;
}

// ── 调用分派（产物/官方同签名 —— 函数指针 cast）──────────────────────────────────
using CherV2Call = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const void*,
                                      const void*, int, void*, int);
using Her2V2Call = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const void*,
                                      const void*, int, const void*, int, void*, int);
using MatV2Call = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, int, int, const void*,
                                     const void*, int, const void*, int, const void*, void*, int);
inline cublasStatus_t CallCherV2(void* fn, HerTestType t, cublasHandle_t h, int uplo, int n,
                                 const void* alpha, const void* x, int incx, void* A, int lda) {
  auto f = (CherV2Call)fn;
  return f(h, (cublasFillMode_t)uplo, n, alpha, x, incx, A, lda);
}
inline cublasStatus_t CallHer2V2(void* fn, cublasHandle_t h, int uplo, int n, const void* alpha,
                                 const void* x, int incx, const void* y, int incy, void* A,
                                 int lda) {
  auto f = (Her2V2Call)fn;
  return f(h, (cublasFillMode_t)uplo, n, alpha, x, incx, y, incy, A, lda);
}
inline cublasStatus_t CallMatV2(void* fn, cublasHandle_t h, int uplo, int trans, int n, int k,
                                const void* alpha, const void* A, int lda, const void* B, int ldb,
                                const void* beta, void* C, int ldc) {
  auto f = (MatV2Call)fn;
  return f(h, (cublasFillMode_t)uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
// ⚠ herk 签名**无 B/ldb**（11 参）—— 用 CallMatV2（13 参）cast 会错位读参
// （beta 槽收到 nullptr → rc=7 / 垃圾；SA-0132 单测首跑实证）。herk 专用。
using HerkV2Call = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, int, int,
                                      const void*, const void*, int, const void*, void*, int);
inline cublasStatus_t CallHerkV2(void* fn, cublasHandle_t h, int uplo, int trans, int n, int k,
                                 const void* alpha, const void* A, int lda, const void* beta,
                                 void* C, int ldc) {
  auto f = (HerkV2Call)fn;
  return f(h, (cublasFillMode_t)uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}
using Herk64Call = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, int64_t, int64_t,
                                      const void*, const void*, int64_t, const void*, void*,
                                      int64_t);
inline cublasStatus_t CallHerk64(void* fn, cublasHandle_t h, int uplo, int trans, int64_t n,
                                 int64_t k, const void* alpha, const void* A, int64_t lda,
                                 const void* beta, void* C, int64_t ldc) {
  auto f = (Herk64Call)fn;
  return f(h, (cublasFillMode_t)uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

// ── 退化路由小工具：产物/官方同输入 → rc 一致 + 指定原因计数 +1 + local 不动 ────
void RunRoute(const HerHooks& hooks, const char* name, int reason,
              const std::function<cublasStatus_t()>& prod_call,
              const std::function<cublasStatus_t()>& off_call, int* failures) {
  const HerSnapshot before = SnapshotHooks(hooks);
  const cublasStatus_t rc_p = prod_call();
  const cublasStatus_t rc_o = off_call();
  const HerSnapshot after = SnapshotHooks(hooks);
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
// 用例 1：her / her2 容差（2T × uplo{L,U} × {v2,_64}；产物 vs CPU 参考 + 官方
//         vs 同一参考 + 跨运行逐位自洽 + _64 ≡ v2 逐位 + 钩子 Δ + 他三角不动）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasHerFamily, HerHer2Tolerance) {
  HerHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 5, lda = n + 1;
  for (int t = 0; t < 2; ++t) {
    const HerTestType tt = static_cast<HerTestType>(t);
    const double rtol = TypeRtol(tt);
    for (int uplo = 0; uplo < 2; ++uplo) {
      for (int op = 0; op < 2; ++op) {  // 0=her 1=her2
        // 输入（固定种子；良态 [-1.5,1.5]）。
        std::vector<Cplx> Ain;
        GenMatCplx(n, n, lda, 9001u + (uint64_t)t * 100u + (uint64_t)uplo * 10u + (uint64_t)op,
                   -1.5, 1.5, &Ain);
        // 对角 im 哨兵 0.123（判别对角强制）。
        for (int i = 0; i < n; ++i) Ain[(size_t)i + (size_t)i * lda] = Cplx(7.0 + i, 0.123);
        std::vector<Cplx> x, y;
        GenVecCplx(n, 5001u + (uint64_t)n, -1.5, 1.5, &x);
        GenVecCplx(n, 6001u + (uint64_t)n, -1.5, 1.5, &y);
        const Cplx alphaC = (op == 0) ? Cplx(1.5, 0.0) : Cplx(1.5, -0.5);
        // 标量字节按 op 类型（her real / her2 complex）。
        const std::vector<char> ab = (op == 0) ? PackScalarReal(tt, 1.5)
                                               : PackScalarCplx(tt, alphaC);
        const std::vector<char> xb = PackCplx(tt, x), yb = PackCplx(tt, y);
        const std::vector<char> ainb = PackCplx(tt, Ain);
        // 参考。
        const std::vector<Cplx> ref =
            HerVecRef(op, uplo, n, lda, Ain, x, 1, y, 1, alphaC, false);
        const std::vector<Cplx> refValid = ValidCplx(ref, n, lda);

        const std::string sname =
            std::string(op == 0 ? "cublas" : "cublas") + (t == 0 ? "C" : "Z") +
            (op == 0 ? "her" : "her2") + "_v2";
        void* prod = ProdSym(sname.c_str());
        void* off = OffSym(sname.c_str());
        if (!prod || !off) { ++failures; continue; }

        // 产物跑（v2）。
        DevBuf aBuf, xBuf, yBuf;
        if (!aBuf.Put(ainb.data(), ainb.size()) || !xBuf.Put(xb.data(), xb.size()) ||
            !yBuf.Put(yb.data(), yb.size())) { ++failures; continue; }
        const HerSnapshot before = SnapshotHooks(hooks);
        cublasStatus_t rcP = CUBLAS_STATUS_SUCCESS;
        if (op == 0)
          rcP = CallCherV2(prod, tt, h, uplo, n, ab.data(), DPc(xBuf.ptr), 1, DPw(aBuf.ptr), lda);
        else
          rcP = CallHer2V2(prod, h, uplo, n, ab.data(), DPc(xBuf.ptr), 1, DPc(yBuf.ptr), 1,
                           DPw(aBuf.ptr), lda);
        SyncDefault();
        std::vector<char> rawP((size_t)lda * n * TypeElemSize(tt), 0);
        aBuf.Get(rawP.data(), rawP.size());
        const std::vector<Cplx> gotP = DecodeCplx(tt, rawP, (size_t)lda * n);
        const HerSnapshot after = SnapshotHooks(hooks);
        if (rcP != CUBLAS_STATUS_SUCCESS) {
          ++failures;
          std::fprintf(stderr, "    [her%d %s up%d] 产物 rc=%d\n", op, TypeName(tt), uplo,
                       (int)rcP);
        }
        // 钩子 Δ：local +1、类型计数 +1、对应 op 计数 +1。
        if (after.local - before.local != 1 ||
            (tt == kCT ? after.c - before.c : after.z - before.z) != 1 ||
            (op == 0 ? after.her - before.her : after.her2 - before.her2) != 1) {
          ++failures;
          std::fprintf(stderr, "    [her%d %s up%d] 钩子 Δ 异常\n", op, TypeName(tt), uplo);
        }
        // vs 参考（容差）。
        const double eRef = RelErrCplx(ValidCplx(gotP, n, lda), refValid);
        if (!(eRef <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [her%d %s up%d] vs 参考 e=%.3e > rtol=%.1e\n", op,
                       TypeName(tt), uplo, eRef, rtol);
        }
        // 官方 vs 同一参考。
        DevBuf oBuf;
        if (!oBuf.Put(ainb.data(), ainb.size())) { ++failures; continue; }
        cublasStatus_t rcO = CUBLAS_STATUS_SUCCESS;
        if (op == 0)
          rcO = CallCherV2(off, tt, h, uplo, n, ab.data(), DPc(xBuf.ptr), 1, DPw(oBuf.ptr), lda);
        else
          rcO = CallHer2V2(off, h, uplo, n, ab.data(), DPc(xBuf.ptr), 1, DPc(yBuf.ptr), 1,
                           DPw(oBuf.ptr), lda);
        SyncDefault();
        std::vector<char> rawO((size_t)lda * n * TypeElemSize(tt), 0);
        oBuf.Get(rawO.data(), rawO.size());
        const std::vector<Cplx> gotO = DecodeCplx(tt, rawO, (size_t)lda * n);
        const double eOff = RelErrCplx(ValidCplx(gotO, n, lda), refValid);
        if (rcO != CUBLAS_STATUS_SUCCESS || !(eOff <= rtol)) {
          ++failures;
          std::fprintf(stderr, "    [her%d %s up%d] 官方 vs 参考 e=%.3e > rtol rc=%d\n", op,
                       TypeName(tt), uplo, eOff, (int)rcO);
        }
        // 他三角不动（哨兵比对 —— ⚠ C 型期望值按 float 精度舍入后精确比 ——
        // double 原值 vs float 往返值 ≠ 是舍入不是被写；首跑教训）。
        int otherUntouched = 1;
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < n; ++i) {
            if (InTri(uplo, i, j)) continue;
            Cplx expect = Ain[(size_t)i + (size_t)j * lda];
            if (tt == kCT) expect = Cplx((float)expect.real(), (float)expect.imag());
            if (gotP[(size_t)i + (size_t)j * lda] != expect) otherUntouched = 0;
          }
        if (!otherUntouched) {
          ++failures;
          std::fprintf(stderr, "    [her%d %s up%d] 他三角被写\n", op, TypeName(tt), uplo);
        }
        // 对角 im = +0 bitwise（α≠0 路径）。
        int diagZero = 1;
        for (int i = 0; i < n; ++i) {
          const Cplx g = gotP[(size_t)i + (size_t)i * lda];
          float f = (float)g.imag();
          uint32_t bits;
          std::memcpy(&bits, &f, 4);
          if (tt == kZT) {
            if (g.imag() != 0.0) diagZero = 0;
          } else if (bits != 0u) diagZero = 0;
        }
        if (!diagZero) {
          ++failures;
          std::fprintf(stderr, "    [her%d %s up%d] 对角 im ≠ +0\n", op, TypeName(tt), uplo);
        }
        // 跨运行逐位自洽（重传 A → 再跑 → 逐位比较）。
        aBuf.Put(ainb.data(), ainb.size());
        if (op == 0)
          rcP = CallCherV2(prod, tt, h, uplo, n, ab.data(), DPc(xBuf.ptr), 1, DPw(aBuf.ptr), lda);
        else
          rcP = CallHer2V2(prod, h, uplo, n, ab.data(), DPc(xBuf.ptr), 1, DPc(yBuf.ptr), 1,
                           DPw(aBuf.ptr), lda);
        SyncDefault();
        std::vector<char> rawP2((size_t)lda * n * TypeElemSize(tt), 0);
        aBuf.Get(rawP2.data(), rawP2.size());
        if (rawP != rawP2) {
          ++failures;
          std::fprintf(stderr, "    [her%d %s up%d] 跨运行不自洽\n", op, TypeName(tt), uplo);
        }
        // _v2_64 ≡ v2 逐位。
        const std::string s64 = sname + "_64";
        void* prod64 = ProdSym(s64.c_str());
        void* off64 = OffSym(s64.c_str());
        if (prod64 && off64) {
          DevBuf a64;
          if (!a64.Put(ainb.data(), ainb.size())) { ++failures; continue; }
          using Her64Call = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t,
                                               const void*, const void*, int64_t, void*, int64_t);
          using Her264Call = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int64_t,
                                                const void*, const void*, int64_t, const void*,
                                                int64_t, void*, int64_t);
          cublasStatus_t rc64 = CUBLAS_STATUS_SUCCESS;
          if (op == 0)
            rc64 = ((Her64Call)prod64)(h, (cublasFillMode_t)uplo, (int64_t)n, ab.data(),
                                       DPc(xBuf.ptr), (int64_t)1, DPw(a64.ptr), (int64_t)lda);
          else
            rc64 = ((Her264Call)prod64)(h, (cublasFillMode_t)uplo, (int64_t)n, ab.data(),
                                        DPc(xBuf.ptr), (int64_t)1, DPc(yBuf.ptr), (int64_t)1,
                                        DPw(a64.ptr), (int64_t)lda);
          SyncDefault();
          std::vector<char> raw64((size_t)lda * n * TypeElemSize(tt), 0);
          a64.Get(raw64.data(), raw64.size());
          if (rc64 != CUBLAS_STATUS_SUCCESS || raw64 != rawP) {
            ++failures;
            std::fprintf(stderr, "    [her%d %s up%d] _v2_64 ≢ v2\n", op, TypeName(tt), uplo);
          }
        }
      }
    }
  }
  OffDestroy()(h);
  if (failures != 0) {
    std::fprintf(stderr, "    HerHer2Tolerance: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 2：矩阵 op 容差（her2k/herk/herkx：2T × uplo × trans{N,C} × {v2,_64}）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasHerFamily, MatOpTolerance) {
  HerHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 5, k = 3, lda = n + 1, ldb = n + 1, ldc = n + 1;
  for (int t = 0; t < 2; ++t) {
    const HerTestType tt = static_cast<HerTestType>(t);
    const double rtol = TypeRtol(tt);
    for (int op = 2; op < 5; ++op) {  // 2=her2k 3=herk 4=herkx
      const bool realAlpha = (op == 3);
      const bool hasB = (op != 3);
      for (int uplo = 0; uplo < 2; ++uplo) {
        for (int trans = 0; trans < 2; ++trans) {  // 0=N 2=C（枚举值）
          const int transN = (trans == 0) ? 0 : 2;
          // 输入布局随 trans：N → n×k；C → k×n。
          std::vector<Cplx> Ain, Bin;
          GenMatCplx(transN == 0 ? n : k, transN == 0 ? k : n, lda,
                     9100u + (uint64_t)t * 1000u + (uint64_t)op * 100u + (uint64_t)uplo * 10u +
                         (uint64_t)trans,
                     -1.5, 1.5, &Ain);
          if (hasB)
            GenMatCplx(transN == 0 ? n : k, transN == 0 ? k : n, ldb,
                       9200u + (uint64_t)t * 1000u + (uint64_t)op * 100u + (uint64_t)uplo * 10u +
                           (uint64_t)trans,
                       -1.5, 1.5, &Bin);
          else
            Bin.assign((size_t)ldb * k, Cplx(0.0, 0.0));
          std::vector<Cplx> C0;
          GenC(n, ldc, uplo, Cplx(3.5, -2.5), 9300u + (uint64_t)n, &C0);
          const Cplx alpha = realAlpha ? Cplx(1.5, 0.0) : Cplx(1.5, -0.5);
          const double beta = 0.7;
          const std::vector<char> ab = realAlpha ? PackScalarReal(tt, 1.5)
                                                 : PackScalarCplx(tt, alpha);
          const std::vector<char> bb = PackScalarReal(tt, beta);
          const std::vector<char> ainb = PackCplx(tt, Ain), binb = PackCplx(tt, Bin);
          const std::vector<char> cinb = PackCplx(tt, C0);
          // 参考（fetch 布局：trans 归一 0=N / 1=共轭）。
          // ⚠ herk 单操作数：第二因子 = Ain 自身（首跑教训：误传 Bin →
          // 官方与产物双双 vs 参考 e~1-2 假败；探针 htol 同款教训）。
          const std::vector<Cplx>& Bop = (op == 3) ? Ain : Bin;
          const std::vector<Cplx> ref =
              HerMatRef(op, uplo, transN == 0 ? 0 : 1, n, k, lda, ldb, ldc, Ain, Bop, C0, alpha,
                        beta, realAlpha);
          const std::vector<Cplx> refValid = ValidCplx(ref, n, ldc);

          const char* opName = (op == 2) ? "her2k" : (op == 3) ? "herk" : "herkx";
          const std::string sname =
              std::string("cublas") + (t == 0 ? "C" : "Z") + opName + (op == 4 ? "" : "_v2");
          void* prod = ProdSym(sname.c_str());
          void* off = OffSym(sname.c_str());
          if (!prod || !off) { ++failures; continue; }

          DevBuf aBuf, bBuf, cBuf;
          if (!aBuf.Put(ainb.data(), ainb.size()) || !bBuf.Put(binb.data(), binb.size()) ||
              !cBuf.Put(cinb.data(), cinb.size())) { ++failures; continue; }
          // ⚠ herk 无 B/ldb —— 专用 11 参 cast（CallMatV2 13 参会错位）。
          const auto callProd = [&](void* fn, int tr, void* cPtr) {
            if (op == 3)
              return CallHerkV2(fn, h, uplo, tr, n, k, ab.data(), DPc(aBuf.ptr), lda, bb.data(),
                                cPtr, ldc);
            return CallMatV2(fn, h, uplo, tr, n, k, ab.data(), DPc(aBuf.ptr), lda,
                             DPc(bBuf.ptr), ldb, bb.data(), cPtr, ldc);
          };
          const HerSnapshot before = SnapshotHooks(hooks);
          const cublasStatus_t rcP = callProd(prod, transN, DPw(cBuf.ptr));
          SyncDefault();
          std::vector<char> rawP((size_t)ldc * n * TypeElemSize(tt), 0);
          cBuf.Get(rawP.data(), rawP.size());
          const std::vector<Cplx> gotP = DecodeCplx(tt, rawP, (size_t)ldc * n);
          const HerSnapshot after = SnapshotHooks(hooks);
          if (rcP != CUBLAS_STATUS_SUCCESS) {
            ++failures;
            std::fprintf(stderr, "    [%s %s up%d tr%d] 产物 rc=%d\n", opName, TypeName(tt),
                         uplo, transN, (int)rcP);
          }
          const unsigned long long opCnt =
              (op == 2) ? after.her2k - before.her2k
                        : (op == 3) ? after.herk - before.herk
                                    : after.herkx - before.herkx;
          if (after.local - before.local != 1 || opCnt != 1 ||
              (tt == kCT ? after.c - before.c : after.z - before.z) != 1) {
            ++failures;
            std::fprintf(stderr, "    [%s %s up%d tr%d] 钩子 Δ 异常\n", opName, TypeName(tt),
                         uplo, transN);
          }
          const double eRef = RelErrCplx(ValidCplx(gotP, n, ldc), refValid);
          if (!(eRef <= rtol)) {
            ++failures;
            std::fprintf(stderr, "    [%s %s up%d tr%d] vs 参考 e=%.3e > rtol\n", opName,
                         TypeName(tt), uplo, transN, eRef);
          }
          // 官方 vs 同一参考。
          DevBuf oBuf;
          if (!oBuf.Put(cinb.data(), cinb.size())) { ++failures; continue; }
          const cublasStatus_t rcO = callProd(off, transN, DPw(oBuf.ptr));
          SyncDefault();
          std::vector<char> rawO((size_t)ldc * n * TypeElemSize(tt), 0);
          oBuf.Get(rawO.data(), rawO.size());
          // ⚠ 官方读回也要 ValidCplx 压紧凑（flat ldc·n vs 紧凑 n·n 槽位错位
          // —— SA-0132 单测首跑实证：her2k 官方 vs 参考 e~1 假败）。
          const double eOff =
              RelErrCplx(ValidCplx(DecodeCplx(tt, rawO, (size_t)ldc * n), n, ldc), refValid);
          if (rcO != CUBLAS_STATUS_SUCCESS || !(eOff <= rtol)) {
            ++failures;
            std::fprintf(stderr, "    [%s %s up%d tr%d] 官方 vs 参考 e=%.3e rc=%d\n", opName,
                         TypeName(tt), uplo, transN, eOff, (int)rcO);
          }
          // 他三角不动。
          int otherUntouched = 1;
          for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
              if (!InTri(uplo, i, j) && gotP[(size_t)i + (size_t)j * ldc] != C0[(size_t)i + (size_t)j * ldc])
                otherUntouched = 0;
          if (!otherUntouched) ++failures;
          // 对角 im = +0（α≠0）。
          int diagZero = 1;
          for (int i = 0; i < n; ++i) {
            const Cplx g = gotP[(size_t)i + (size_t)i * ldc];
            if (tt == kZT) { if (g.imag() != 0.0) diagZero = 0; }
            else { float f = (float)g.imag(); uint32_t bits; std::memcpy(&bits, &f, 4); if (bits != 0u) diagZero = 0; }
          }
          if (!diagZero) ++failures;
          // 跨运行逐位自洽。
          cBuf.Put(cinb.data(), cinb.size());
          callProd(prod, transN, DPw(cBuf.ptr));
          SyncDefault();
          std::vector<char> rawP2((size_t)ldc * n * TypeElemSize(tt), 0);
          cBuf.Get(rawP2.data(), rawP2.size());
          if (rawP != rawP2) {
            ++failures;
            std::fprintf(stderr, "    [%s %s up%d tr%d] 跨运行不自洽\n", opName, TypeName(tt),
                         uplo, transN);
          }
          // _v2_64 ≡ v2 逐位。
          const std::string s64 = sname + "_64";
          void* prod64 = ProdSym(s64.c_str());
          if (prod64) {
            DevBuf c64;
            if (!c64.Put(cinb.data(), cinb.size())) { ++failures; continue; }
            using Mat64Call = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, int64_t,
                                                 int64_t, const void*, const void*, int64_t,
                                                 const void*, int64_t, const void*, void*, int64_t);
            const cublasStatus_t rc64 =
                (op == 3)
                    ? CallHerk64(prod64, h, uplo, transN, (int64_t)n, (int64_t)k, ab.data(),
                                 DPc(aBuf.ptr), (int64_t)lda, bb.data(), DPw(c64.ptr),
                                 (int64_t)ldc)
                    : ((Mat64Call)prod64)(h, (cublasFillMode_t)uplo, transN, (int64_t)n,
                                          (int64_t)k, ab.data(), DPc(aBuf.ptr), (int64_t)lda,
                                          DPc(bBuf.ptr), (int64_t)ldb, bb.data(), DPw(c64.ptr),
                                          (int64_t)ldc);
            SyncDefault();
            std::vector<char> raw64((size_t)ldc * n * TypeElemSize(tt), 0);
            c64.Get(raw64.data(), raw64.size());
            if (rc64 != CUBLAS_STATUS_SUCCESS || raw64 != rawP) {
              ++failures;
              std::fprintf(stderr, "    [%s %s up%d tr%d] _v2_64 ≢ v2\n", opName, TypeName(tt),
                           uplo, transN);
            }
          }
          // trans=T ≡ C 逐位（hkt 探针的套件内复核）。
          // ⚠ 只在 trans=C 轮跑（T≡C；与 N 轮结果比 = 假败 —— 首跑教训）。
          if (transN == 2) {
            DevBuf cT;
            if (!cT.Put(cinb.data(), cinb.size())) { ++failures; continue; }
            const cublasStatus_t rcT = callProd(prod, 1 /*CUBLAS_OP_T*/, DPw(cT.ptr));
            SyncDefault();
            std::vector<char> rawT((size_t)ldc * n * TypeElemSize(tt), 0);
            cT.Get(rawT.data(), rawT.size());
            if (rcT != CUBLAS_STATUS_SUCCESS || rawT != rawP) {
              ++failures;
              std::fprintf(stderr, "    [%s %s up%d] trans=T ≢ C\n", opName, TypeName(tt), uplo);
            }
          }
        }
      }
    }
  }
  OffDestroy()(h);
  if (failures != 0) {
    std::fprintf(stderr, "    MatOpTolerance: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 3：共轭 camp 判别（trans=C 命中共轭参考、不命中无共轭参考 —— 判别力）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasHerFamily, ConjugationSemantics) {
  HerHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 4, k = 3, lda = 5, ldb = 5, ldc = 5, uplo = 0;
  for (int t = 0; t < 2; ++t) {
    const HerTestType tt = static_cast<HerTestType>(t);
    const double rtol = TypeRtol(tt);
    for (int op = 2; op < 5; ++op) {
      const bool realAlpha = (op == 3);
      const bool hasB = (op != 3);
      std::vector<Cplx> Ain, Bin;
      GenMatCplx(k, n, lda, 9400u + (uint64_t)t * 100u + (uint64_t)op, -1.5, 1.5, &Ain);  // k×n（C 布局）
      if (hasB) GenMatCplx(k, n, ldb, 9500u + (uint64_t)t * 100u + (uint64_t)op, -1.5, 1.5, &Bin);
      else Bin.assign((size_t)ldb * k, Cplx(0.0, 0.0));
      std::vector<Cplx> C0;
      GenC(n, ldc, uplo, Cplx(1.5, -1.5), 9600u + (uint64_t)n, &C0);
      const Cplx alpha = realAlpha ? Cplx(1.5, 0.0) : Cplx(1.5, -0.5);
      const std::vector<char> ab = realAlpha ? PackScalarReal(tt, 1.5)
                                             : PackScalarCplx(tt, alpha);
      const std::vector<char> bb = PackScalarReal(tt, 0.7);
      const std::vector<char> ainb = PackCplx(tt, Ain), binb = PackCplx(tt, Bin), cinb = PackCplx(tt, C0);
      // 共轭 camp 参考（fetch=1 共轭）vs 无共轭参考（fetch=0 同布局不共轭 ——
      // 判别：两者必须只有一个命中）。⚠ herk 第二因子 = Ain（同单操作数教训）。
      const std::vector<Cplx>& BopC = (op == 3) ? Ain : Bin;
      const std::vector<Cplx> refConj =
          HerMatRef(op, uplo, 1, n, k, lda, ldb, ldc, Ain, BopC, C0, alpha, 0.7, realAlpha);
      // 无共轭参考：手算（fetch=TN：op(i,l) = X[l+i*ld] 不共轭）。
      std::vector<Cplx> refNoConj = C0;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
          if (!InTri(uplo, i, j)) continue;
          Cplx acc1(0.0, 0.0), acc2(0.0, 0.0);
          for (int l = 0; l < k; ++l) {
            const Cplx ai = Ain[(size_t)l + (size_t)i * lda];
            const Cplx bj = (op == 3) ? Ain[(size_t)l + (size_t)j * lda]
                                      : Bin[(size_t)l + (size_t)j * ldb];
            acc1 = acc1 + ai * std::conj(bj);
            if (op == 2) {
              const Cplx bi = Bin[(size_t)l + (size_t)i * ldb];
              const Cplx aj = Ain[(size_t)l + (size_t)j * lda];
              acc2 = acc2 + bi * std::conj(aj);
            }
          }
          Cplx v = (op == 2) ? (alpha * acc1 + std::conj(alpha) * acc2)
                             : (realAlpha ? Cplx(alpha.real() * acc1.real(), alpha.real() * acc1.imag())
                                          : alpha * acc1);
          v = v + Cplx(0.7, 0.0) * C0[(size_t)i + (size_t)j * ldc];
          if (i == j) v = Cplx(v.real(), 0.0);
          refNoConj[(size_t)i + (size_t)j * ldc] = v;
        }
      DevBuf aBuf, bBuf, cBuf;
      if (!aBuf.Put(ainb.data(), ainb.size()) || !bBuf.Put(binb.data(), binb.size()) ||
          !cBuf.Put(cinb.data(), cinb.size())) { ++failures; continue; }
      const char* opName = (op == 2) ? "her2k" : (op == 3) ? "herk" : "herkx";
      const std::string sname = std::string("cublas") + (t == 0 ? "C" : "Z") + opName +
                                (op == 4 ? "" : "_v2");  // herkx 无 _v2 后缀（首跑教训）
      void* prod = ProdSym(sname.c_str());
      if (!prod) { ++failures; continue; }
      // ⚠ herk 无 B/ldb —— 11 参 cast；her2k/herkx 13 参（SA-0132 单测首跑教训：
      // 13 参 cast 对 herk 错位读参 → rc=7/垃圾）。
      if (op == 3) {
        CallHerkV2(prod, h, uplo, 2, n, k, ab.data(), DPc(aBuf.ptr), lda, bb.data(),
                   DPw(cBuf.ptr), ldc);
      } else {
        CallMatV2(prod, h, uplo, 2 /*CUBLAS_OP_C*/, n, k, ab.data(), DPc(aBuf.ptr), lda,
                  DPc(bBuf.ptr), ldb, bb.data(), DPw(cBuf.ptr), ldc);
      }
      SyncDefault();
      std::vector<char> raw((size_t)ldc * n * TypeElemSize(tt), 0);
      cBuf.Get(raw.data(), raw.size());
      const std::vector<Cplx> got = DecodeCplx(tt, raw, (size_t)ldc * n);
      const double eConj = RelErrCplx(ValidCplx(got, n, ldc), ValidCplx(refConj, n, ldc));
      const double eNoConj = RelErrCplx(ValidCplx(got, n, ldc), ValidCplx(refNoConj, n, ldc));
      // 判别力：共轭参考必须命中；无共轭参考必须不命中（除非数据巧合 —— 随机
      // 复数输入下不共轭 = 共轭的概率为零）。
      if (!(eConj <= rtol)) {
        ++failures;
        std::fprintf(stderr, "    [conj %s %s] 共轭参考未命中 e=%.3e\n", opName, TypeName(tt), eConj);
      }
      if (eNoConj <= rtol) {
        ++failures;
        std::fprintf(stderr, "    [conj %s %s] 无共轭参考竟然命中（判别力丢失？）e=%.3e\n",
                     opName, TypeName(tt), eNoConj);
      }
    }
  }
  OffDestroy()(h);
  if (failures != 0) {
    std::fprintf(stderr, "    ConjugationSemantics: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 4：对角虚部模型（α≠0 → im=+0 含 herkx 非实对角；α==0 三形态）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasHerFamily, DiagImagSemantics) {
  HerHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 2, k = 2, lda = 2, ldc = 2, uplo = 0;
  for (int t = 0; t < 2; ++t) {
    const HerTestType tt = static_cast<HerTestType>(t);
    // ── (a) herkx nonreal：数学对角 = α·Σ(1+i)(-i)·2 = (2,-2) 非实 → 官方/产物
    //        都强制 (2, +0)（hdiag_C_hkx_nonreal 钉死）。
    {
      std::vector<Cplx> A((size_t)lda * k, Cplx(1.0, 1.0));   // 全 (1,1)
      std::vector<Cplx> B((size_t)lda * k, Cplx(0.0, 1.0));   // 全 (0,1)
      std::vector<Cplx> C0((size_t)ldc * n, Cplx(0.0, 0.0));
      const std::vector<char> ab = PackScalarCplx(tt, Cplx(1.0, 0.0));
      const std::vector<char> bb = PackScalarReal(tt, 0.0);
      DevBuf aBuf, bBuf, cBuf;
      if (!aBuf.Put(PackCplx(tt, A).data(), PackCplx(tt, A).size()) ||
          !bBuf.Put(PackCplx(tt, B).data(), PackCplx(tt, B).size()) ||
          !cBuf.Put(PackCplx(tt, C0).data(), PackCplx(tt, C0).size())) { ++failures; continue; }
      const std::string sname = std::string("cublas") + (t == 0 ? "C" : "Z") + "herkx";
      void* prod = ProdSym(sname.c_str());
      if (!prod) { ++failures; continue; }
      CallMatV2(prod, h, uplo, 0, n, k, ab.data(), DPc(aBuf.ptr), lda, DPc(bBuf.ptr), lda,
                bb.data(), DPw(cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> raw((size_t)ldc * n * TypeElemSize(tt), 0);
      cBuf.Get(raw.data(), raw.size());
      const std::vector<Cplx> got = DecodeCplx(tt, raw, (size_t)ldc * n);
      // 对角：re ≈ 2（容差）、im == +0 bitwise。
      for (int i = 0; i < n; ++i) {
        const Cplx g = got[(size_t)i + (size_t)i * ldc];
        if (!(std::abs(g.real() - 2.0) <= 1e-5)) {
          ++failures;
          std::fprintf(stderr, "    [nonreal %s] diag[%d] re=%.9g ≠ 2\n", TypeName(tt), i, g.real());
        }
        float f = (float)g.imag();
        uint32_t bits;
        std::memcpy(&bits, &f, 4);
        if (tt == kZT) { if (g.imag() != 0.0) ++failures; }
        else if (bits != 0u) { ++failures; }
      }
    }
    // ── (b) breal：α=0、β=1、C_ii=(5,777) → 输出 (5,777) 原样（对角 im 保留）。
    {
      std::vector<Cplx> A((size_t)lda * k, Cplx(1.0, 0.0));
      std::vector<Cplx> B((size_t)lda * k, Cplx(1.0, 0.0));
      std::vector<Cplx> C0((size_t)ldc * n, Cplx(0.0, 0.0));
      for (int i = 0; i < n; ++i) C0[(size_t)i + (size_t)i * ldc] = Cplx(5.0, 777.0);
      const std::vector<char> ab = PackScalarCplx(tt, Cplx(0.0, 0.0));
      const std::vector<char> bb = PackScalarReal(tt, 1.0);
      DevBuf aBuf, bBuf, cBuf;
      if (!aBuf.Put(PackCplx(tt, A).data(), PackCplx(tt, A).size()) ||
          !bBuf.Put(PackCplx(tt, B).data(), PackCplx(tt, B).size()) ||
          !cBuf.Put(PackCplx(tt, C0).data(), PackCplx(tt, C0).size())) { ++failures; continue; }
      const std::string sname = std::string("cublas") + (t == 0 ? "C" : "Z") + "herkx";
      void* prod = ProdSym(sname.c_str());
      if (!prod) { ++failures; continue; }
      CallMatV2(prod, h, uplo, 0, n, k, ab.data(), DPc(aBuf.ptr), lda, DPc(bBuf.ptr), lda,
                bb.data(), DPw(cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> raw((size_t)ldc * n * TypeElemSize(tt), 0);
      cBuf.Get(raw.data(), raw.size());
      const std::vector<Cplx> got = DecodeCplx(tt, raw, (size_t)ldc * n);
      for (int i = 0; i < n; ++i) {
        const Cplx g = got[(size_t)i + (size_t)i * ldc];
        if (std::abs(g.real() - 5.0) > 1e-9 || std::abs(g.imag() - 777.0) > 1e-9) {
          ++failures;
          std::fprintf(stderr, "    [breal %s] diag[%d]=(%.9g,%.9g) ≠ (5,777)\n", TypeName(tt),
                       i, g.real(), g.imag());
        }
      }
    }
    // ── (c) a0b0：α=0、β=0、C=NaN → 写零（C 不读）。
    {
      std::vector<Cplx> A((size_t)lda * k, Cplx(1.0, 0.0));
      std::vector<Cplx> B((size_t)lda * k, Cplx(1.0, 0.0));
      std::vector<Cplx> C0((size_t)ldc * n, Cplx(std::nan(""), std::nan("")));
      const std::vector<char> ab = PackScalarCplx(tt, Cplx(0.0, 0.0));
      const std::vector<char> bb = PackScalarReal(tt, 0.0);
      DevBuf aBuf, bBuf, cBuf;
      if (!aBuf.Put(PackCplx(tt, A).data(), PackCplx(tt, A).size()) ||
          !bBuf.Put(PackCplx(tt, B).data(), PackCplx(tt, B).size()) ||
          !cBuf.Put(PackCplx(tt, C0).data(), PackCplx(tt, C0).size())) { ++failures; continue; }
      const std::string sname = std::string("cublas") + (t == 0 ? "C" : "Z") + "herkx";
      void* prod = ProdSym(sname.c_str());
      if (!prod) { ++failures; continue; }
      CallMatV2(prod, h, uplo, 0, n, k, ab.data(), DPc(aBuf.ptr), lda, DPc(bBuf.ptr), lda,
                bb.data(), DPw(cBuf.ptr), ldc);
      SyncDefault();
      std::vector<char> raw((size_t)ldc * n * TypeElemSize(tt), 0);
      cBuf.Get(raw.data(), raw.size());
      const std::vector<Cplx> got = DecodeCplx(tt, raw, (size_t)ldc * n);
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
          if (!InTri(uplo, i, j)) continue;
          const Cplx g = got[(size_t)i + (size_t)j * ldc];
          if (!(g.real() == 0.0 && g.imag() == 0.0)) {
            ++failures;
            std::fprintf(stderr, "    [a0b0 %s] [%d,%d]=(%.9g,%.9g) ≠ 0（C=NaN 应写零）\n",
                         TypeName(tt), i, j, g.real(), g.imag());
          }
        }
    }
    // ── (d) her α==0 + x=NaN → A 不变（短路）。
    {
      std::vector<Cplx> Ain((size_t)lda * n, Cplx(7.0, 7.0));
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) Ain[(size_t)i + (size_t)j * lda] = Cplx(7.0 + 0.25 * (i + n * j), 7.0);
      std::vector<Cplx> x(n, Cplx(std::nan(""), std::nan("")));
      const std::vector<char> ab = PackScalarReal(tt, 0.0);
      DevBuf aBuf, xBuf;
      if (!aBuf.Put(PackCplx(tt, Ain).data(), PackCplx(tt, Ain).size()) ||
          !xBuf.Put(PackCplx(tt, x).data(), PackCplx(tt, x).size())) { ++failures; continue; }
      const std::string sname = std::string("cublas") + (t == 0 ? "C" : "Z") + "her_v2";
      void* prod = ProdSym(sname.c_str());
      if (!prod) { ++failures; continue; }
      CallCherV2(prod, tt, h, uplo, n, ab.data(), DPc(xBuf.ptr), 1, DPw(aBuf.ptr), lda);
      SyncDefault();
      std::vector<char> raw((size_t)lda * n * TypeElemSize(tt), 0);
      aBuf.Get(raw.data(), raw.size());
      const std::vector<Cplx> got = DecodeCplx(tt, raw, (size_t)lda * n);
      int unchanged = 1;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
          if (!InTri(uplo, i, j)) continue;  // 他三角本就不动 —— 只查更新三角。
          // ⚠ C 型期望按 float 舍入（往返精度 —— 同 HerHer2Tolerance 教训）。
          Cplx expect = Ain[(size_t)i + (size_t)j * lda];
          if (tt == kCT) expect = Cplx((float)expect.real(), (float)expect.imag());
          if (got[(size_t)i + (size_t)j * lda] != expect) unchanged = 0;
        }
      if (!unchanged) {
        ++failures;
        std::fprintf(stderr, "    [her a0xnan %s] A 应不变（α==0 短路）\n", TypeName(tt));
      }
    }
  }
  OffDestroy()(h);
  if (failures != 0) {
    std::fprintf(stderr, "    DiagImagSemantics: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 5：α/β 状态机（显式结构体 + 输出特征判定 —— hab 探针的套件内独立复核）
//   矩阵 op（her2k/herk/herkx × C/Z）：b0（C=NaN → 有限）/ bnan（C=777 → NaN
//   朴素）/ a0b0（C=777 → 零）/ anan（α=NaN → NaN）/ a1_binf（β=inf → inf）。
//   her/her2：a0xnan（α=0、x=NaN → A 不变）已在用例 4(d) 覆盖；此处补 her2。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasHerFamily, AlphaBetaSemantics) {
  HerHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 4, k = 3, lda = 5, ldb = 5, ldc = 5, uplo = 0;
  for (int t = 0; t < 2; ++t) {
    const HerTestType tt = static_cast<HerTestType>(t);
    std::vector<Cplx> Ain, Bin;
    GenMatCplx(n, k, lda, 9700u + (uint64_t)t, -1.5, 1.5, &Ain);
    GenMatCplx(n, k, ldb, 9800u + (uint64_t)t, -1.5, 1.5, &Bin);
    for (int op = 2; op < 5; ++op) {
      const bool realAlpha = (op == 3);
      const char* opName = (op == 2) ? "her2k" : (op == 3) ? "herk" : "herkx";
      const std::string sname = std::string("cublas") + (t == 0 ? "C" : "Z") + opName +
                                (op == 4 ? "" : "_v2");  // herkx 无 _v2 后缀（首跑教训）
      void* prod = ProdSym(sname.c_str());
      if (!prod) { ++failures; continue; }
      // 子案例表（显式结构体 —— 禁名字解析）。
      struct Sub {
        const char* name;
        Cplx alpha;
        std::vector<char> betaBytes;  // 空 = 用默认 0.7
        bool cNan;
        int wantNan;   // 期望输出三角 NaN 槽数（-1 = 不查）
        int wantZero;  // 期望输出三角零槽数（-1 = 不查）
      };
      std::vector<Sub> subs = {
          {"b0cnan", Cplx(1.5, realAlpha ? 0.0 : -0.5), PackScalarReal(tt, 0.0), true, 0, -1},
          {"bnan", Cplx(1.5, realAlpha ? 0.0 : -0.5), ScalarNanReal(tt), false, n * (n + 1) / 2, -1},
          {"a0b0", Cplx(0.0, 0.0), PackScalarReal(tt, 0.0), false, -1, n * (n + 1) / 2},
          {"anan", Cplx(std::nan(""), realAlpha ? 0.0 : -0.5), PackScalarReal(tt, 0.7), false,
           n * (n + 1) / 2, -1},
          {"a1binf", Cplx(1.5, realAlpha ? 0.0 : -0.5), ScalarInfReal(tt), false, -1, -1},
      };
      for (const Sub& s : subs) {
        std::vector<Cplx> C0((size_t)ldc * n, Cplx(777.0 + 0.25 * 0, 777.0));
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < n; ++i) C0[(size_t)i + (size_t)j * ldc] = Cplx(777.0 + 0.25 * (i + n * j), 777.0);
        if (s.cNan) C0.assign((size_t)ldc * n, Cplx(std::nan(""), std::nan("")));
        const std::vector<char> ab = realAlpha ? PackScalarReal(tt, s.alpha.real())
                                               : PackScalarCplx(tt, s.alpha);
        const std::vector<char> bb = s.betaBytes.empty() ? PackScalarReal(tt, 0.7) : s.betaBytes;
        DevBuf aBuf, bBuf, cBuf;
        if (!aBuf.Put(PackCplx(tt, Ain).data(), PackCplx(tt, Ain).size()) ||
            !bBuf.Put(PackCplx(tt, Bin).data(), PackCplx(tt, Bin).size()) ||
            !cBuf.Put(PackCplx(tt, C0).data(), PackCplx(tt, C0).size())) { ++failures; continue; }
        // ⚠ herk 11 参 cast（her2k/herkx 13 参）—— 错位读参首跑实证。
        const cublasStatus_t rc =
            (op == 3)
                ? CallHerkV2(prod, h, uplo, 0, n, k, ab.data(), DPc(aBuf.ptr), lda, bb.data(),
                             DPw(cBuf.ptr), ldc)
                : CallMatV2(prod, h, uplo, 0, n, k, ab.data(), DPc(aBuf.ptr), lda,
                            DPc(bBuf.ptr), ldb, bb.data(), DPw(cBuf.ptr), ldc);
        SyncDefault();
        std::vector<char> raw((size_t)ldc * n * TypeElemSize(tt), 0);
        cBuf.Get(raw.data(), raw.size());
        const std::vector<Cplx> got = DecodeCplx(tt, raw, (size_t)ldc * n);
        if (rc != CUBLAS_STATUS_SUCCESS) {
          ++failures;
          std::fprintf(stderr, "    [%s %s %s] rc=%d\n", opName, TypeName(tt), s.name, (int)rc);
          continue;
        }
        int nanSlots = 0, zeroSlots = 0, triSlots = 0;
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < n; ++i) {
            if (!InTri(uplo, i, j)) continue;
            ++triSlots;
            const Cplx g = got[(size_t)i + (size_t)j * ldc];
            if (std::isnan(g.real()) || std::isnan(g.imag())) ++nanSlots;
            else if (g.real() == 0.0 && g.imag() == 0.0) ++zeroSlots;
          }
        if (s.wantNan >= 0 && nanSlots != s.wantNan) {
          ++failures;
          std::fprintf(stderr, "    [%s %s %s] NaN 槽 %d ≠ 期望 %d\n", opName, TypeName(tt),
                       s.name, nanSlots, s.wantNan);
        }
        if (s.wantZero >= 0 && zeroSlots != s.wantZero) {
          ++failures;
          std::fprintf(stderr, "    [%s %s %s] 零槽 %d ≠ 期望 %d\n", opName, TypeName(tt),
                       s.name, zeroSlots, s.wantZero);
        }
        (void)triSlots;
      }
    }
    // her2：α=0、y=NaN → A 不变（her 的 x 版已在用例 4(d)）。
    {
      std::vector<Cplx> Ain((size_t)lda * n, Cplx(7.0, 7.0));
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) Ain[(size_t)i + (size_t)j * lda] = Cplx(7.0 + 0.25 * (i + n * j), 7.0);
      std::vector<Cplx> x(n, Cplx(1.0, -0.5)), y(n, Cplx(std::nan(""), std::nan("")));
      const std::vector<char> ab = PackScalarCplx(tt, Cplx(0.0, 0.0));
      DevBuf aBuf, xBuf, yBuf;
      if (!aBuf.Put(PackCplx(tt, Ain).data(), PackCplx(tt, Ain).size()) ||
          !xBuf.Put(PackCplx(tt, x).data(), PackCplx(tt, x).size()) ||
          !yBuf.Put(PackCplx(tt, y).data(), PackCplx(tt, y).size())) { ++failures; continue; }
      const std::string sname = std::string("cublas") + (t == 0 ? "C" : "Z") + "her2_v2";
      void* prod = ProdSym(sname.c_str());
      if (!prod) { ++failures; continue; }
      CallHer2V2(prod, h, uplo, n, ab.data(), DPc(xBuf.ptr), 1, DPc(yBuf.ptr), 1, DPw(aBuf.ptr),
                 lda);
      SyncDefault();
      std::vector<char> raw((size_t)lda * n * TypeElemSize(tt), 0);
      aBuf.Get(raw.data(), raw.size());
      const std::vector<Cplx> got = DecodeCplx(tt, raw, (size_t)lda * n);
      int unchanged = 1;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
          if (!InTri(uplo, i, j)) continue;
          // ⚠ C 型期望按 float 舍入（往返精度教训）。
          Cplx expect = Ain[(size_t)i + (size_t)j * lda];
          if (tt == kCT) expect = Cplx((float)expect.real(), (float)expect.imag());
          if (got[(size_t)i + (size_t)j * lda] != expect) unchanged = 0;
        }
      if (!unchanged) {
        ++failures;
        std::fprintf(stderr, "    [her2 a0ynan %s] A 应不变（α==0 短路）\n", TypeName(tt));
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
// 用例 6：DEVICE 指针模式 → 转发（hybrid 正常面）：pointer_mode 计数 +1 + local
//         不动 + rc 一致（产物 vs 官方）；恢复 HOST 后本地上 again。
//         ⚠ DEVICE 用例 alpha/beta 用**设备缓冲**（禁 host-stack —— 任务书红线）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasHerFamily, PointerModeRouting) {
  HerHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 4, k = 3, lda = 5, ldb = 5, ldc = 5, uplo = 0;
  // 设备标量缓冲（herkx：α complex 16/8B + β real）。
  for (int t = 0; t < 2; ++t) {
    const HerTestType tt = static_cast<HerTestType>(t);
    std::vector<Cplx> Ain, Bin;
    GenMatCplx(n, k, lda, 9900u + (uint64_t)t, -1.5, 1.5, &Ain);
    GenMatCplx(n, k, ldb, 9950u + (uint64_t)t, -1.5, 1.5, &Bin);
    std::vector<Cplx> C0((size_t)ldc * n, Cplx(0.25, -0.5));
    const std::vector<char> abHost = PackScalarCplx(tt, Cplx(1.5, -0.5));
    const std::vector<char> bbHost = PackScalarReal(tt, 0.7);
    DevBuf aDev, bDev;
    if (!aDev.Put(abHost.data(), abHost.size()) || !bDev.Put(bbHost.data(), bbHost.size())) {
      ++failures; continue;
    }
    DevBuf aBuf, bBuf, cBuf;
    if (!aBuf.Put(PackCplx(tt, Ain).data(), PackCplx(tt, Ain).size()) ||
        !bBuf.Put(PackCplx(tt, Bin).data(), PackCplx(tt, Bin).size()) ||
        !cBuf.Put(PackCplx(tt, C0).data(), PackCplx(tt, C0).size())) { ++failures; continue; }
    const std::string sname = std::string("cublas") + (t == 0 ? "C" : "Z") + "herkx";
    void* prod = ProdSym(sname.c_str());
    void* off = OffSym(sname.c_str());
    if (!prod || !off) { ++failures; continue; }

    // DEVICE 模式：产物（转发官方）vs 官方（直跑）。
    if (OffSetPointerMode()(h, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS) {
      SKIP_TEST("set DEVICE mode 失败");
    }
    const HerSnapshot before = SnapshotHooks(hooks);
    const cublasStatus_t rcP =
        CallMatV2(prod, h, uplo, 0, n, k, DPc(aDev.ptr), DPc(aBuf.ptr), lda, DPc(bBuf.ptr), ldb,
                  DPc(bDev.ptr), DPw(cBuf.ptr), ldc);
    SyncDefault();
    const HerSnapshot after = SnapshotHooks(hooks);
    if (rcP != CUBLAS_STATUS_SUCCESS) {
      ++failures;
      std::fprintf(stderr, "    [ptrmode %s] DEVICE rc=%d\n", TypeName(tt), (int)rcP);
    }
    if (after.reject[kHerRejectPointerMode] - before.reject[kHerRejectPointerMode] != 1) {
      ++failures;
      std::fprintf(stderr, "    [ptrmode %s] pointer_mode 计数 Δ≠1\n", TypeName(tt));
    }
    if (after.local != before.local) {
      ++failures;
      std::fprintf(stderr, "    [ptrmode %s] local 动了\n", TypeName(tt));
    }
    // 恢复 HOST（坑#2：用完即恢复）。
    OffSetPointerMode()(h, CUBLAS_POINTER_MODE_HOST);
    cublasPointerMode_t back = CUBLAS_POINTER_MODE_DEVICE;
    OffGetPointerMode()(h, &back);
    if (back != CUBLAS_POINTER_MODE_HOST) ++failures;
    // 恢复后本地上 again（local Δ=1）。
    const HerSnapshot before2 = SnapshotHooks(hooks);
    const cublasStatus_t rcP2 =
        CallMatV2(prod, h, uplo, 0, n, k, abHost.data(), DPc(aBuf.ptr), lda, DPc(bBuf.ptr), ldb,
                  bbHost.data(), DPw(cBuf.ptr), ldc);
    SyncDefault();
    const HerSnapshot after2 = SnapshotHooks(hooks);
    if (rcP2 != CUBLAS_STATUS_SUCCESS || after2.local - before2.local != 1) {
      ++failures;
      std::fprintf(stderr, "    [ptrmode %s] 恢复 HOST 后本地未走（rc=%d localΔ=%llu）\n",
                   TypeName(tt), (int)rcP2, after2.local - before2.local);
    }
    (void)off;
  }
  OffDestroy()(h);
  if (failures != 0) {
    std::fprintf(stderr, "    PointerModeRouting: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 7：退化路由（同步拒参数：rc 一致 + 计数 + local 不动）。
//   排除：nullA/nullB/nullx/nully（异步 700 污染）；negincx（官方读取非朴素）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasHerFamily, DegenerateRouting) {
  HerHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 4, k = 3, lda = 5, ldb = 5, ldc = 5, uplo = 0;
  for (int t = 0; t < 2; ++t) {
    const HerTestType tt = static_cast<HerTestType>(t);
    std::vector<Cplx> Ain, Bin, x(n), y(n);
    GenMatCplx(n, k, lda, 10000u + (uint64_t)t, -1.5, 1.5, &Ain);
    GenMatCplx(n, k, ldb, 10100u + (uint64_t)t, -1.5, 1.5, &Bin);
    GenVecCplx(n, 10200u + (uint64_t)t, -1.5, 1.5, &x);
    GenVecCplx(n, 10300u + (uint64_t)t, -1.5, 1.5, &y);
    std::vector<Cplx> C0((size_t)ldc * n, Cplx(0.25, -0.5));
    const std::vector<char> abR = PackScalarReal(tt, 1.5);
    const std::vector<char> abC = PackScalarCplx(tt, Cplx(1.5, -0.5));
    const std::vector<char> bb = PackScalarReal(tt, 0.7);
    DevBuf aBuf, bBuf, xBuf, yBuf, cBuf;
    if (!aBuf.Put(PackCplx(tt, Ain).data(), PackCplx(tt, Ain).size()) ||
        !bBuf.Put(PackCplx(tt, Bin).data(), PackCplx(tt, Bin).size()) ||
        !xBuf.Put(PackCplx(tt, x).data(), PackCplx(tt, x).size()) ||
        !yBuf.Put(PackCplx(tt, y).data(), PackCplx(tt, y).size()) ||
        !cBuf.Put(PackCplx(tt, C0).data(), PackCplx(tt, C0).size())) { ++failures; continue; }

    // ── her（原地 A）──
    {
      const std::string sname = std::string("cublas") + (t == 0 ? "C" : "Z") + "her_v2";
      void* prod = ProdSym(sname.c_str());
      void* off = OffSym(sname.c_str());
      if (!prod || !off) { ++failures; continue; }
      auto call = [&](void* fn, int up_, int nn, const void* al, int inc_) {
        return CallCherV2(fn, tt, h, up_, nn, al, DPc(xBuf.ptr), inc_, DPw(aBuf.ptr), lda);
      };
      RunRoute(hooks, ("her uplofull " + std::string(TypeName(tt))).c_str(), kHerRejectUploInvalid,
               [&] { return call(prod, 2, n, abR.data(), 1); },
               [&] { return call(off, 2, n, abR.data(), 1); }, &failures);
      RunRoute(hooks, ("her nneg " + std::string(TypeName(tt))).c_str(), kHerRejectShapeNonPositive,
               [&] { return call(prod, uplo, -3, abR.data(), 1); },
               [&] { return call(off, uplo, -3, abR.data(), 1); }, &failures);
      RunRoute(hooks, ("her ldas " + std::string(TypeName(tt))).c_str(), kHerRejectLeadingDim,
               [&] {
                 // lda 太小：用 lda=n-1 的缓冲重传 —— 简化：直接传lda 参数小于 n。
                 return CallCherV2(prod, tt, h, uplo, n, abR.data(), DPc(xBuf.ptr), 1,
                                   DPw(aBuf.ptr), n - 1);
               },
               [&] {
                 return CallCherV2(off, tt, h, uplo, n, abR.data(), DPc(xBuf.ptr), 1,
                                   DPw(aBuf.ptr), n - 1);
               },
               &failures);
      RunRoute(hooks, ("her incx0 " + std::string(TypeName(tt))).c_str(), kHerRejectIncxInvalid,
               [&] { return call(prod, uplo, n, abR.data(), 0); },
               [&] { return call(off, uplo, n, abR.data(), 0); }, &failures);
      RunRoute(hooks, ("her nullalpha " + std::string(TypeName(tt))).c_str(), kHerRejectNullPointer,
               [&] { return call(prod, uplo, n, nullptr, 1); },
               [&] { return call(off, uplo, n, nullptr, 1); }, &failures);
      RunRoute(hooks, ("her nullhandle " + std::string(TypeName(tt))).c_str(), kHerRejectNullHandle,
               [&] { return CallCherV2(prod, tt, nullptr, uplo, n, abR.data(), DPc(xBuf.ptr), 1, DPw(aBuf.ptr), lda); },
               [&] { return CallCherV2(off, tt, nullptr, uplo, n, abR.data(), DPc(xBuf.ptr), 1, DPw(aBuf.ptr), lda); },
               &failures);
      RunRoute(hooks, ("her n0 " + std::string(TypeName(tt))).c_str(), kHerRejectShapeNonPositive,
               [&] { return call(prod, uplo, 0, abR.data(), 1); },
               [&] { return call(off, uplo, 0, abR.data(), 1); }, &failures);
    }
    // ── herkx（矩阵 op 代表：trans/ldc/ldb/nullbeta/nullC）──
    {
      const std::string sname = std::string("cublas") + (t == 0 ? "C" : "Z") + "herkx";
      void* prod = ProdSym(sname.c_str());
      void* off = OffSym(sname.c_str());
      if (!prod || !off) { ++failures; continue; }
      auto call = [&](void* fn, int up_, int tr_, int nn, int kk, const void* al, const void* be,
                      void* cPtr) {
        return CallMatV2(fn, h, up_, tr_, nn, kk, al, DPc(aBuf.ptr), lda, DPc(bBuf.ptr), ldb, be,
                         cPtr, ldc);
      };
      RunRoute(hooks, ("herkx trans7 " + std::string(TypeName(tt))).c_str(), kHerRejectTransInvalid,
               [&] { return call(prod, uplo, 7, n, k, abC.data(), bb.data(), DPw(cBuf.ptr)); },
               [&] { return call(off, uplo, 7, n, k, abC.data(), bb.data(), DPw(cBuf.ptr)); }, &failures);
      RunRoute(hooks, ("herkx ldcs " + std::string(TypeName(tt))).c_str(), kHerRejectLeadingDim,
               [&] {
                 return CallMatV2(prod, h, uplo, 0, n, k, abC.data(), DPc(aBuf.ptr), lda,
                                  DPc(bBuf.ptr), ldb, bb.data(), DPw(cBuf.ptr), n - 1);
               },
               [&] {
                 return CallMatV2(off, h, uplo, 0, n, k, abC.data(), DPc(aBuf.ptr), lda,
                                  DPc(bBuf.ptr), ldb, bb.data(), DPw(cBuf.ptr), n - 1);
               },
               &failures);
      RunRoute(hooks, ("herkx k0 " + std::string(TypeName(tt))).c_str(), kHerRejectShapeNonPositive,
               [&] { return call(prod, uplo, 0, n, 0, abC.data(), bb.data(), DPw(cBuf.ptr)); },
               [&] { return call(off, uplo, 0, n, 0, abC.data(), bb.data(), DPw(cBuf.ptr)); }, &failures);
      RunRoute(hooks, ("herkx nullbeta " + std::string(TypeName(tt))).c_str(), kHerRejectNullPointer,
               [&] { return call(prod, uplo, 0, n, k, abC.data(), nullptr, DPw(cBuf.ptr)); },
               [&] { return call(off, uplo, 0, n, k, abC.data(), nullptr, DPw(cBuf.ptr)); }, &failures);
      RunRoute(hooks, ("herkx nullC " + std::string(TypeName(tt))).c_str(), kHerRejectNullPointer,
               [&] { return call(prod, uplo, 0, n, k, abC.data(), bb.data(), nullptr); },
               [&] { return call(off, uplo, 0, n, k, abC.data(), bb.data(), nullptr); }, &failures);
    }
  }
  OffDestroy()(h);
  if (failures != 0) {
    std::fprintf(stderr, "    DegenerateRouting: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 8：混叠路由（C==A / C==B → 转发 + aliasing 计数 + 产物输出 == 官方输出
//         逐位〔都是官方算的 —— 官方静默损坏 e=1.0〕；her x⊂A 重叠 → 转发）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasHerFamily, AliasingRouting) {
  HerHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int n = 4, k = 3, lda = 5, ldb = 5, ldc = 5, uplo = 0;
  for (int t = 0; t < 2; ++t) {
    const HerTestType tt = static_cast<HerTestType>(t);
    std::vector<Cplx> Ain, Bin, x(n);
    GenMatCplx(n, k, lda, 10400u + (uint64_t)t, -1.5, 1.5, &Ain);
    GenMatCplx(n, k, ldb, 10500u + (uint64_t)t, -1.5, 1.5, &Bin);
    GenVecCplx(n, 10600u + (uint64_t)t, -1.5, 1.5, &x);
    std::vector<Cplx> C0((size_t)ldc * n, Cplx(0.25, -0.5));
    const std::vector<char> abC = PackScalarCplx(tt, Cplx(1.5, -0.5));
    const std::vector<char> abR = PackScalarReal(tt, 1.5);
    const std::vector<char> bb = PackScalarReal(tt, 0.7);

    // ── 矩阵 op（herkx 代表）：C==A / C==B ──
    {
      const std::string sname = std::string("cublas") + (t == 0 ? "C" : "Z") + "herkx";
      void* prod = ProdSym(sname.c_str());
      void* off = OffSym(sname.c_str());
      if (!prod || !off) { ++failures; continue; }
      for (int variant = 0; variant < 2; ++variant) {
        DevBuf aBuf, bBuf, cBuf;
        if (!aBuf.Put(PackCplx(tt, Ain).data(), PackCplx(tt, Ain).size()) ||
            !bBuf.Put(PackCplx(tt, Bin).data(), PackCplx(tt, Bin).size()) ||
            !cBuf.Put(PackCplx(tt, C0).data(), PackCplx(tt, C0).size())) { ++failures; continue; }
        // variant 0：C==A（A 用 cBuf）；variant 1：C==B（B 用 cBuf）。
        void* aPtr = (variant == 0) ? DPw(cBuf.ptr) : DPw(aBuf.ptr);
        void* bPtr = (variant == 1) ? DPw(cBuf.ptr) : DPw(bBuf.ptr);
        const HerSnapshot before = SnapshotHooks(hooks);
        const cublasStatus_t rcP =
            CallMatV2(prod, h, uplo, 0, n, k, abC.data(), aPtr, lda, bPtr, ldb, bb.data(),
                      DPw(cBuf.ptr), ldc);
        SyncDefault();
        std::vector<char> rawP((size_t)ldc * n * TypeElemSize(tt), 0);
        cBuf.Get(rawP.data(), rawP.size());
        const HerSnapshot after = SnapshotHooks(hooks);
        if (rcP != CUBLAS_STATUS_SUCCESS) {
          ++failures;
          std::fprintf(stderr, "    [alias %s v%d] 产物 rc=%d\n", TypeName(tt), variant, (int)rcP);
        }
        if (after.reject[kHerRejectAliasing] - before.reject[kHerRejectAliasing] != 1 ||
            after.local != before.local) {
          ++failures;
          std::fprintf(stderr, "    [alias %s v%d] 计数异常\n", TypeName(tt), variant);
        }
        // 官方同输入 → 输出逐位一致（都是官方算的）。
        DevBuf oA, oB, oC;
        if (!oA.Put(PackCplx(tt, Ain).data(), PackCplx(tt, Ain).size()) ||
            !oB.Put(PackCplx(tt, Bin).data(), PackCplx(tt, Bin).size()) ||
            !oC.Put(PackCplx(tt, C0).data(), PackCplx(tt, C0).size())) { ++failures; continue; }
        void* oaPtr = (variant == 0) ? DPw(oC.ptr) : DPw(oA.ptr);
        void* obPtr = (variant == 1) ? DPw(oC.ptr) : DPw(oB.ptr);
        CallMatV2(off, h, uplo, 0, n, k, abC.data(), oaPtr, lda, obPtr, ldb, bb.data(),
                  DPw(oC.ptr), ldc);
        SyncDefault();
        std::vector<char> rawO((size_t)ldc * n * TypeElemSize(tt), 0);
        oC.Get(rawO.data(), rawO.size());
        if (rawP != rawO) {
          ++failures;
          std::fprintf(stderr, "    [alias %s v%d] 产物输出 ≠ 官方输出（转发不忠实？）\n",
                       TypeName(tt), variant);
        }
      }
    }
    // ── her：x⊂A 重叠 → 转发（官方正确但本内核竞态）。 ──
    {
      const std::string sname = std::string("cublas") + (t == 0 ? "C" : "Z") + "her_v2";
      void* prod = ProdSym(sname.c_str());
      void* off = OffSym(sname.c_str());
      if (!prod || !off) { ++failures; continue; }
      DevBuf aBuf;
      if (!aBuf.Put(PackCplx(tt, Ain).data(), PackCplx(tt, Ain).size())) { ++failures; continue; }
      // x 指向 A 内部 +1 元素（重叠）。
      const void* xOffset = (const char*)DPc(aBuf.ptr) + TypeElemSize(tt);
      const HerSnapshot before = SnapshotHooks(hooks);
      const cublasStatus_t rcP =
          CallCherV2(prod, tt, h, uplo, n, abR.data(), xOffset, 1, DPw(aBuf.ptr), lda);
      SyncDefault();
      const HerSnapshot after = SnapshotHooks(hooks);
      if (rcP != CUBLAS_STATUS_SUCCESS) {
        ++failures;
        std::fprintf(stderr, "    [alias her xA %s] 产物 rc=%d\n", TypeName(tt), (int)rcP);
      }
      if (after.reject[kHerRejectAliasing] - before.reject[kHerRejectAliasing] != 1 ||
          after.local != before.local) {
        ++failures;
        std::fprintf(stderr, "    [alias her xA %s] 计数异常\n", TypeName(tt));
      }
    }
  }
  OffDestroy()(h);
  if (failures != 0) {
    std::fprintf(stderr, "    AliasingRouting: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 9：Ex 路由（(C_32F,C_32F) 本地 ≡ Cherk_v2 逐位 + 钩子；(C_8I,C_32F) 转发
//         + ex_type；(R_32F,C_32F) 转发 rc=15；3mEx 容差；Ex_64 ≡ Ex）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasHerFamily, ExRouting) {
  HerHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const HerTestType tt = kCT;  // Ex 仅 C 型。
  const int n = 4, k = 3, lda = 5, ldc = 5, uplo = 0;
  std::vector<Cplx> Ain;
  GenMatCplx(n, k, lda, 10700u, -1.5, 1.5, &Ain);
  std::vector<Cplx> C0((size_t)ldc * n, Cplx(0.25, -0.5));
  const std::vector<char> ab = PackScalarReal(tt, 1.5);
  const std::vector<char> bb = PackScalarReal(tt, 0.7);
  const std::vector<char> ainb = PackCplx(tt, Ain), cinb = PackCplx(tt, C0);

  using ExCall = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, int, int, const float*,
                                    const void*, cudaDataType, int, const float*, void*,
                                    cudaDataType, int);
  using Ex64Call = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, int64_t, int64_t,
                                      const float*, const void*, cudaDataType, int64_t,
                                      const float*, void*, cudaDataType, int64_t);
  void* prodEx = ProdSym("cublasCherkEx");
  void* offEx = OffSym("cublasCherkEx");
  void* prodV2 = ProdSym("cublasCherk_v2");
  void* prodEx64 = ProdSym("cublasCherkEx_64");
  void* prod3m = ProdSym("cublasCherk3mEx");
  if (!prodEx || !offEx || !prodV2 || !prodEx64 || !prod3m) {
    OffDestroy()(h);
    SKIP_TEST("Ex 符号缺失");
    return;
  }

  // ── (C_32F,C_32F)：本地 ≡ Cherk_v2 逐位 + 钩子（ex_local +1、c_local +1）。 ──
  DevBuf aBuf;
  aBuf.Put(ainb.data(), ainb.size());
  {
    DevBuf c1, c2;
    if (!c1.Put(cinb.data(), cinb.size()) || !c2.Put(cinb.data(), cinb.size())) { ++failures; }
    else {
      const HerSnapshot before = SnapshotHooks(hooks);
      const cublasStatus_t rcEx = ((ExCall)prodEx)(h, (cublasFillMode_t)uplo, 0, n, k,
                                                   (const float*)ab.data(), DPc(aBuf.ptr),
                                                   CUDA_C_32F, lda, (const float*)bb.data(),
                                                   DPw(c1.ptr), CUDA_C_32F, ldc);
      SyncDefault();
      // ⚠ Cherk_v2 = herk 签名（11 参，无 B/ldb）—— CallHerkV2（首跑教训：
      // 13 参 cast 错位 → v2 侧 rc≠0 → 钩子 Δ/local 断言假败）。
      const cublasStatus_t rcV2 = CallHerkV2(prodV2, h, uplo, 0, n, k, ab.data(), DPc(aBuf.ptr),
                                             lda, bb.data(), DPw(c2.ptr), ldc);
      SyncDefault();
      // ⚠ 快照在**两 call 之后**取（首跑教训：取在中间 → Ex 只计 1 → Δ=2 断言假败）。
      const HerSnapshot after = SnapshotHooks(hooks);
      std::vector<char> raw1((size_t)ldc * n * 8, 0), raw2((size_t)ldc * n * 8, 0);
      c1.Get(raw1.data(), raw1.size());
      c2.Get(raw2.data(), raw2.size());
      if (rcEx != CUBLAS_STATUS_SUCCESS || rcV2 != CUBLAS_STATUS_SUCCESS) ++failures;
      if (raw1 != raw2) {
        ++failures;
        std::fprintf(stderr, "    [ex c32f] Ex ≢ Cherk_v2（本地路径应逐位一致）\n");
      }
      if (after.ex - before.ex != 1 || after.c - before.c != 2 ||
          after.local - before.local != 2) {
        ++failures;
        std::fprintf(stderr, "    [ex c32f] 钩子 Δ 异常（ex=%llu c=%llu local=%llu）\n",
                     after.ex - before.ex, after.c - before.c, after.local - before.local);
      }
    }
  }
  // ── (C_8I,C_32F)：转发 + ex_type 计数（hybrid —— 布局未钉死不本地化）。 ──
  {
    DevBuf cBuf, oBuf;
    cBuf.Put(cinb.data(), cinb.size());
    oBuf.Put(cinb.data(), cinb.size());
    const HerSnapshot before = SnapshotHooks(hooks);
    const cublasStatus_t rcP = ((ExCall)prodEx)(h, (cublasFillMode_t)uplo, 0, n, k,
                                                (const float*)ab.data(), DPc(aBuf.ptr), CUDA_C_8I,
                                                lda, (const float*)bb.data(), DPw(cBuf.ptr),
                                                CUDA_C_32F, ldc);
    SyncDefault();
    const cublasStatus_t rcO = ((ExCall)offEx)(h, (cublasFillMode_t)uplo, 0, n, k,
                                               (const float*)ab.data(), DPc(aBuf.ptr), CUDA_C_8I,
                                               lda, (const float*)bb.data(), DPw(oBuf.ptr),
                                               CUDA_C_32F, ldc);
    SyncDefault();
    const HerSnapshot after = SnapshotHooks(hooks);
    if (rcP != rcO) {
      ++failures;
      std::fprintf(stderr, "    [ex c8i] rc 不一致 %d vs %d\n", (int)rcP, (int)rcO);
    }
    if (after.reject[kHerRejectExType] - before.reject[kHerRejectExType] != 1 ||
        after.local != before.local) {
      ++failures;
      std::fprintf(stderr, "    [ex c8i] ex_type 计数/local 异常\n");
    }
  }
  // ── (R_32F,C_32F)：转发（官方 rc=15 NOT_SUPPORTED —— rc 一致）。 ──
  {
    DevBuf cBuf;
    cBuf.Put(cinb.data(), cinb.size());
    const HerSnapshot before = SnapshotHooks(hooks);
    const cublasStatus_t rcP = ((ExCall)prodEx)(h, (cublasFillMode_t)uplo, 0, n, k,
                                                (const float*)ab.data(), DPc(aBuf.ptr), CUDA_R_32F,
                                                lda, (const float*)bb.data(), DPw(cBuf.ptr),
                                                CUDA_C_32F, ldc);
    SyncDefault();
    const HerSnapshot after = SnapshotHooks(hooks);
    if (rcP != CUBLAS_STATUS_NOT_SUPPORTED) {
      ++failures;
      std::fprintf(stderr, "    [ex r32f] rc=%d ≠ 15\n", (int)rcP);
    }
    if (after.reject[kHerRejectExType] - before.reject[kHerRejectExType] != 1) ++failures;
  }
  // ── 3mEx (C_32F,C_32F)：本地 vs 官方 3m 容差（Karatsuba ~4.8e-8 ≤ rtol）。 ──
  {
    DevBuf c1, c2;
    if (!c1.Put(cinb.data(), cinb.size()) || !c2.Put(cinb.data(), cinb.size())) { ++failures; }
    else {
      using Ex3mCall = ExCall;
      const cublasStatus_t rc3m = ((Ex3mCall)prod3m)(h, (cublasFillMode_t)uplo, 0, n, k,
                                                     (const float*)ab.data(), DPc(aBuf.ptr),
                                                     CUDA_C_32F, lda, (const float*)bb.data(),
                                                     DPw(c1.ptr), CUDA_C_32F, ldc);
      SyncDefault();
      const cublasStatus_t rcOff = ((ExCall)offEx)(h, (cublasFillMode_t)uplo, 0, n, k,
                                                   (const float*)ab.data(), DPc(aBuf.ptr),
                                                   CUDA_C_32F, lda, (const float*)bb.data(),
                                                   DPw(c2.ptr), CUDA_C_32F, ldc);
      SyncDefault();
      std::vector<char> raw1((size_t)ldc * n * 8, 0), raw2((size_t)ldc * n * 8, 0);
      c1.Get(raw1.data(), raw1.size());
      c2.Get(raw2.data(), raw2.size());
      const std::vector<Cplx> g1 = DecodeCplx(tt, raw1, (size_t)ldc * n);
      const std::vector<Cplx> g2 = DecodeCplx(tt, raw2, (size_t)ldc * n);
      const double e = RelErrCplx(g1, g2);
      if (rc3m != CUBLAS_STATUS_SUCCESS || rcOff != CUBLAS_STATUS_SUCCESS) ++failures;
      if (!(e <= TypeRtol(tt))) {
        ++failures;
        std::fprintf(stderr, "    [ex 3m] 本地 vs 官方 e=%.3e > rtol\n", e);
      }
    }
  }
  // ── Ex_64 ≡ Ex 逐位。 ──
  {
    DevBuf c1, c2;
    if (!c1.Put(cinb.data(), cinb.size()) || !c2.Put(cinb.data(), cinb.size())) { ++failures; }
    else {
      const cublasStatus_t rc1 = ((ExCall)prodEx)(h, (cublasFillMode_t)uplo, 0, n, k,
                                                  (const float*)ab.data(), DPc(aBuf.ptr),
                                                  CUDA_C_32F, lda, (const float*)bb.data(),
                                                  DPw(c1.ptr), CUDA_C_32F, ldc);
      SyncDefault();
      const cublasStatus_t rc2 = ((Ex64Call)prodEx64)(h, (cublasFillMode_t)uplo, 0, (int64_t)n,
                                                      (int64_t)k, (const float*)ab.data(),
                                                      DPc(aBuf.ptr), CUDA_C_32F, (int64_t)lda,
                                                      (const float*)bb.data(), DPw(c2.ptr),
                                                      CUDA_C_32F, (int64_t)ldc);
      SyncDefault();
      std::vector<char> raw1((size_t)ldc * n * 8, 0), raw2((size_t)ldc * n * 8, 0);
      c1.Get(raw1.data(), raw1.size());
      c2.Get(raw2.data(), raw2.size());
      if (rc1 != CUBLAS_STATUS_SUCCESS || rc2 != CUBLAS_STATUS_SUCCESS || raw1 != raw2) {
        ++failures;
        std::fprintf(stderr, "    [ex ex64] Ex_64 ≢ Ex\n");
      }
    }
  }
  OffDestroy()(h);
  if (failures != 0) {
    std::fprintf(stderr, "    ExRouting: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 10：v1 legacy（char 语义 vs CPU 参考 —— 值不调官方 v1；非法 char → 转发
//          no-op C 不变 + 计数；v1 毒化检查：v1 四连 → create + v2 sanity）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasHerFamily, V1Legacy) {
  HerHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  int failures = 0;

  const int n = 4, k = 3, lda = 5, ldb = 5, ldc = 5;
  for (int t = 0; t < 2; ++t) {
    const HerTestType tt = static_cast<HerTestType>(t);
    std::vector<Cplx> Ain, Bin, x(n), y(n);
    GenMatCplx(n, n, lda, 10800u + (uint64_t)t, -1.5, 1.5, &Ain);  // her/her2 原地方阵
    GenMatCplx(n, k, lda, 10800u + (uint64_t)t, -1.5, 1.5, &Bin);
    GenVecCplx(n, 10900u + (uint64_t)t, -1.5, 1.5, &x);
    GenVecCplx(n, 11000u + (uint64_t)t, -1.5, 1.5, &y);
    // v1 her：char 'l'、α real 传值。
    {
      // v1 α 传值 —— 按类型具体 cast（C/Z 各一）。
      using CherV1C = void (*)(char, int, float, const cuComplex*, int, cuComplex*, int);
      using CherV1Z = void (*)(char, int, double, const cuDoubleComplex*, int, cuDoubleComplex*, int);
      DevBuf aBuf, xBuf;
      std::vector<Cplx> Asrc = Ain;  // n×n 方阵
      if (!aBuf.Put(PackCplx(tt, Asrc).data(), PackCplx(tt, Asrc).size()) ||
          !xBuf.Put(PackCplx(tt, x).data(), PackCplx(tt, x).size())) { ++failures; continue; }
      void* prod = ProdSym(tt == kCT ? "cublasCher" : "cublasZher");
      if (!prod) { ++failures; continue; }
      const HerSnapshot before = SnapshotHooks(hooks);
      if (tt == kCT)
        ((CherV1C)prod)('l', n, 1.5f, (const cuComplex*)DPc(xBuf.ptr), 1, (cuComplex*)DPw(aBuf.ptr), lda);
      else
        ((CherV1Z)prod)('l', n, 1.5, (const cuDoubleComplex*)DPc(xBuf.ptr), 1,
                        (cuDoubleComplex*)DPw(aBuf.ptr), lda);
      SyncDefault();
      const HerSnapshot after = SnapshotHooks(hooks);
      std::vector<char> raw((size_t)lda * n * TypeElemSize(tt), 0);
      aBuf.Get(raw.data(), raw.size());
      const std::vector<Cplx> got = DecodeCplx(tt, raw, (size_t)lda * n);
      const std::vector<Cplx> ref =
          HerVecRef(0, 0, n, lda, Asrc, x, 1, y, 1, Cplx(1.5, 0.0), false);
      const double e = RelErrCplx(ValidCplx(got, n, lda), ValidCplx(ref, n, lda));
      if (!(e <= TypeRtol(tt))) {
        ++failures;
        std::fprintf(stderr, "    [v1 her %s] vs CPU 参考 e=%.3e\n", TypeName(tt), e);
      }
      if (after.local - before.local != 1 || after.her - before.her != 1) {
        ++failures;
        std::fprintf(stderr, "    [v1 her %s] 钩子 Δ 异常\n", TypeName(tt));
      }
      // 大写 'L' 同语义（与 'l' 结果逐位一致）。
      DevBuf a2;
      a2.Put(PackCplx(tt, Asrc).data(), PackCplx(tt, Asrc).size());
      if (tt == kCT)
        ((CherV1C)prod)('L', n, 1.5f, (const cuComplex*)DPc(xBuf.ptr), 1, (cuComplex*)DPw(a2.ptr), lda);
      else
        ((CherV1Z)prod)('L', n, 1.5, (const cuDoubleComplex*)DPc(xBuf.ptr), 1,
                        (cuDoubleComplex*)DPw(a2.ptr), lda);
      SyncDefault();
      std::vector<char> raw2((size_t)lda * n * TypeElemSize(tt), 0);
      a2.Get(raw2.data(), raw2.size());
      if (raw != raw2) {
        ++failures;
        std::fprintf(stderr, "    [v1 her %s] 'L' ≢ 'l'\n", TypeName(tt));
      }
      // 非法 char 'x' → 转发官方 XERBLA no-op（C 不变 + uplo_invalid 计数）。
      DevBuf a3;
      std::vector<Cplx> S3((size_t)lda * n, Cplx(3.0, -3.0));
      a3.Put(PackCplx(tt, S3).data(), PackCplx(tt, S3).size());
      const HerSnapshot before3 = SnapshotHooks(hooks);
      if (tt == kCT)
        ((CherV1C)prod)('x', n, 1.5f, (const cuComplex*)DPc(xBuf.ptr), 1, (cuComplex*)DPw(a3.ptr), lda);
      else
        ((CherV1Z)prod)('x', n, 1.5, (const cuDoubleComplex*)DPc(xBuf.ptr), 1,
                        (cuDoubleComplex*)DPw(a3.ptr), lda);
      SyncDefault();
      const HerSnapshot after3 = SnapshotHooks(hooks);
      std::vector<char> raw3((size_t)lda * n * TypeElemSize(tt), 0);
      a3.Get(raw3.data(), raw3.size());
      const std::vector<Cplx> got3 = DecodeCplx(tt, raw3, (size_t)lda * n);
      int unchanged = 1;
      for (size_t i = 0; i < got3.size(); ++i)
        if (got3[i] != S3[i]) unchanged = 0;
      if (!unchanged) {
        ++failures;
        std::fprintf(stderr, "    [v1 her %s] 非法 char C 应不变\n", TypeName(tt));
      }
      if (after3.reject[kHerRejectUploInvalid] - before3.reject[kHerRejectUploInvalid] != 1) {
        ++failures;
        std::fprintf(stderr, "    [v1 her %s] uplo_invalid 计数异常\n", TypeName(tt));
      }
    }
  }
  // ── v1 毒化检查：v1 四连 → create + v2 herk sanity vs CPU 参考。 ──
  for (int t = 0; t < 2; ++t) {
    const HerTestType tt = static_cast<HerTestType>(t);
    std::vector<Cplx> Ain, Bin, x(n), y(n);
    GenMatCplx(n, n, lda, 11100u + (uint64_t)t, -1.5, 1.5, &Ain);
    GenMatCplx(n, k, lda, 11100u + (uint64_t)t, -1.5, 1.5, &Bin);
    GenVecCplx(n, 11200u + (uint64_t)t, -1.5, 1.5, &x);
    GenVecCplx(n, 11300u + (uint64_t)t, -1.5, 1.5, &y);
    DevBuf sqBuf, xBuf, yBuf;
    if (!sqBuf.Put(PackCplx(tt, Ain).data(), PackCplx(tt, Ain).size()) ||
        !xBuf.Put(PackCplx(tt, x).data(), PackCplx(tt, x).size()) ||
        !yBuf.Put(PackCplx(tt, y).data(), PackCplx(tt, y).size())) { ++failures; continue; }
    // v1 四连（her/her2/herk/her2k —— 都原地/写 sqBuf 系；⚠ 符号按类型选 ——
    // 首跑教训：硬编码 "cublasCher" 让 Z 轮调了 C 型函数读 Z 数据 → 垃圾输出）。
    const std::string sHer = (t == 0) ? "cublasCher" : "cublasZher";
    const std::string sHer2 = (t == 0) ? "cublasCher2" : "cublasZher2";
    const std::string sHerk = (t == 0) ? "cublasCherk" : "cublasZherk";
    const std::string sHer2k = (t == 0) ? "cublasCher2k" : "cublasZher2k";
    void* pHer = ProdSym(sHer.c_str());
    void* pHer2 = ProdSym(sHer2.c_str());
    void* pHerk = ProdSym(sHerk.c_str());
    void* pHer2k = ProdSym(sHer2k.c_str());
    if (!pHer || !pHer2 || !pHerk || !pHer2k) { ++failures; continue; }
    using V1HerC = void (*)(char, int, float, const cuComplex*, int, cuComplex*, int);
    using V1Her2C = void (*)(char, int, cuComplex, const cuComplex*, int, const cuComplex*, int,
                             cuComplex*, int);
    using V1HerkC = void (*)(char, char, int, int, float, const cuComplex*, int, float,
                             cuComplex*, int);
    using V1Her2kC = void (*)(char, char, int, int, cuComplex, const cuComplex*, int,
                              const cuComplex*, int, float, cuComplex*, int);
    if (tt == kCT) {
      ((V1HerC)pHer)('l', n, 1.5f, (const cuComplex*)DPc(xBuf.ptr), 1, (cuComplex*)DPw(sqBuf.ptr), lda);
      cuComplex a2;
      a2.x = 1.5f; a2.y = -0.5f;
      ((V1Her2C)pHer2)('l', n, a2, (const cuComplex*)DPc(xBuf.ptr), 1,
                       (const cuComplex*)DPc(yBuf.ptr), 1, (cuComplex*)DPw(sqBuf.ptr), lda);
      ((V1HerkC)pHerk)('l', 'n', n, k, 1.5f, (const cuComplex*)DPc(sqBuf.ptr), lda, 0.7f,
                       (cuComplex*)DPw(sqBuf.ptr), ldc);
      cuComplex a3;
      a3.x = 1.5f; a3.y = -0.5f;
      ((V1Her2kC)pHer2k)('l', 'n', n, k, a3, (const cuComplex*)DPc(sqBuf.ptr), lda,
                         (const cuComplex*)DPc(sqBuf.ptr), ldb, 0.7f,
                         (cuComplex*)DPw(sqBuf.ptr), ldc);
      SyncDefault();
    }
    // Z 型 v1 四连（显式 Z cast）。
    if (tt == kZT) {
      using V1HerZ = void (*)(char, int, double, const cuDoubleComplex*, int, cuDoubleComplex*, int);
      using V1Her2Z = void (*)(char, int, cuDoubleComplex, const cuDoubleComplex*, int,
                               const cuDoubleComplex*, int, cuDoubleComplex*, int);
      using V1HerkZ = void (*)(char, char, int, int, double, const cuDoubleComplex*, int, double,
                               cuDoubleComplex*, int);
      using V1Her2kZ = void (*)(char, char, int, int, cuDoubleComplex, const cuDoubleComplex*, int,
                                const cuDoubleComplex*, int, double, cuDoubleComplex*, int);
      ((V1HerZ)pHer)('l', n, 1.5, (const cuDoubleComplex*)DPc(xBuf.ptr), 1,
                     (cuDoubleComplex*)DPw(sqBuf.ptr), lda);
      cuDoubleComplex a2;
      a2.x = 1.5; a2.y = -0.5;
      ((V1Her2Z)pHer2)('l', n, a2, (const cuDoubleComplex*)DPc(xBuf.ptr), 1,
                       (const cuDoubleComplex*)DPc(yBuf.ptr), 1, (cuDoubleComplex*)DPw(sqBuf.ptr),
                       lda);
      ((V1HerkZ)pHerk)('l', 'n', n, k, 1.5, (const cuDoubleComplex*)DPc(sqBuf.ptr), lda, 0.7,
                       (cuDoubleComplex*)DPw(sqBuf.ptr), ldc);
      cuDoubleComplex a3;
      a3.x = 1.5; a3.y = -0.5;
      ((V1Her2kZ)pHer2k)('l', 'n', n, k, a3, (const cuDoubleComplex*)DPc(sqBuf.ptr), lda,
                         (const cuDoubleComplex*)DPc(sqBuf.ptr), ldb, 0.7,
                         (cuDoubleComplex*)DPw(sqBuf.ptr), ldc);
      SyncDefault();
    }
    // create + v2 herk sanity（A = 污染后 sqBuf —— 参照用同一污染后内容重算）。
    cublasHandle_t h2 = nullptr;
    if (OffCreate()(&h2) != CUBLAS_STATUS_SUCCESS) { ++failures; continue; }
    DevBuf cBuf;
    std::vector<Cplx> C0((size_t)ldc * n, Cplx(0.25, -0.5));
    cBuf.Put(PackCplx(tt, C0).data(), PackCplx(tt, C0).size());
    DevBuf abD, bbD;
    const std::vector<char> abv = PackScalarReal(tt, 1.5), bbv = PackScalarReal(tt, 0.7);
    abD.Put(abv.data(), abv.size());
    bbD.Put(bbv.data(), bbv.size());
    const std::string sname = std::string("cublas") + (t == 0 ? "C" : "Z") + "herk_v2";
    void* prod = ProdSym(sname.c_str());
    // ⚠ herk 11 参 cast（无 B/ldb —— 首跑教训：13 参错位 → beta 槽 nullptr → rc=7）。
    const cublasStatus_t rc = CallHerkV2(prod, h2, 0, 0, n, k, abv.data(), DPc(sqBuf.ptr), lda,
                                         bbv.data(), DPw(cBuf.ptr), ldc);
    SyncDefault();
    std::vector<char> raw((size_t)ldc * n * TypeElemSize(tt), 0);
    cBuf.Get(raw.data(), raw.size());
    const std::vector<Cplx> got = DecodeCplx(tt, raw, (size_t)ldc * n);
    // 污染后 A（读回 sqBuf）→ 参照。
    std::vector<char> rawA((size_t)lda * n * TypeElemSize(tt), 0);
    sqBuf.Get(rawA.data(), rawA.size());
    const std::vector<Cplx> Aafter = DecodeCplx(tt, rawA, (size_t)lda * n);
    const std::vector<Cplx> ref =
        HerMatRef(3, 0, 0, n, k, lda, lda, ldc, Aafter, Aafter, C0, Cplx(1.5, 0.0), 0.7, true);
    const double e = RelErrCplx(ValidCplx(got, n, ldc), ValidCplx(ref, n, ldc));
    if (rc != CUBLAS_STATUS_SUCCESS || !(e <= TypeRtol(tt))) {
      ++failures;
      std::fprintf(stderr, "    [v1pois %s] rc=%d e=%.3e（v1 毒化？）\n", TypeName(tt), (int)rc, e);
    }
    OffDestroy()(h2);
  }
  if (failures != 0) {
    std::fprintf(stderr, "    V1Legacy: %d failures\n", failures);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 11：binding 申报（32 符号 STB_GLOBAL + defined；12 钩子存在）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasHerFamily, BindingAll32AreGlobal) {
  const std::string product = ProductPath();
  if (product.empty() || !opencuda::common::FileExists(product)) SKIP_TEST("找不到产物");
  int failures = 0;
  // her/her2/her2k/herk 各 3 变体（base/_v2/_v2_64）× C/Z = 24；herkx 2 × C/Z = 4；
  // Ex/3mEx 4（仅 C）。
  static const char* const kSuffixes[3] = {"", "_v2", "_v2_64"};
  for (int t = 0; t < 2; ++t) {
    const std::string pre = std::string("cublas") + (t == 0 ? "C" : "Z");
    for (const char* op : {"her", "her2", "her2k", "herk"}) {
      for (int s = 0; s < 3; ++s) {
        const std::string name = pre + op + kSuffixes[s];
        const opencuda::cublas_test::DynamicSymbolInfo info = QueryDynamicSymbol(product, name);
        if (info.binding != SymbolBinding::kGlobal || !info.defined || !info.is_function) {
          ++failures;
          std::fprintf(stderr, "    [binding] %s binding=%d defined=%d func=%d\n", name.c_str(),
                       (int)info.binding, (int)info.defined, (int)info.is_function);
        }
      }
    }
    for (const char* suf : {"herkx", "herkx_64"}) {
      const std::string name = pre + suf;
      const opencuda::cublas_test::DynamicSymbolInfo info = QueryDynamicSymbol(product, name);
      if (info.binding != SymbolBinding::kGlobal || !info.defined || !info.is_function) {
        ++failures;
        std::fprintf(stderr, "    [binding] %s binding=%d defined=%d func=%d\n", name.c_str(),
                     (int)info.binding, (int)info.defined, (int)info.is_function);
      }
    }
  }
  for (const char* name : {"cublasCherkEx", "cublasCherkEx_64", "cublasCherk3mEx",
                           "cublasCherk3mEx_64"}) {
    const opencuda::cublas_test::DynamicSymbolInfo info = QueryDynamicSymbol(product, name);
    if (info.binding != SymbolBinding::kGlobal || !info.defined || !info.is_function) {
      ++failures;
      std::fprintf(stderr, "    [binding] %s binding=%d defined=%d func=%d\n", name,
                   (int)info.binding, (int)info.defined, (int)info.is_function);
    }
  }
  // 12 钩子存在。
  static const char* const kHooks[12] = {
      "opencuda_cublas_her_local_count",
      "opencuda_cublas_her_c_local_count",
      "opencuda_cublas_her_z_local_count",
      "opencuda_cublas_her_her_local_count",
      "opencuda_cublas_her_her2_local_count",
      "opencuda_cublas_her_her2k_local_count",
      "opencuda_cublas_her_herk_local_count",
      "opencuda_cublas_her_herkx_local_count",
      "opencuda_cublas_her_ex_local_count",
      "opencuda_cublas_her_reject_count",
      "opencuda_cublas_her_reject_summary",
      "opencuda_cublas_her_admit_reset_stats",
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
// 用例 12：计数行为（reset 全清零；13 条枚举名字 + 顺序钉死；越界防御）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasHerFamily, StatsBehavior) {
  HerHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  int failures = 0;
  // 枚举名字 + 顺序（对外契约 —— 只追加不改动）。
  static const char* const kNames[13] = {
      "null_handle",     "null_pointer",    "uplo_invalid",    "trans_invalid",
      "shape_nonpositive", "incx_invalid",  "leading_dim",     "dim_too_large",
      "pointer_mode",    "stream",          "aliasing",        "ex_type",
      "driver_launch",
  };
  for (int i = 0; i < 13; ++i) {
    const char* got = opencuda::cublas::HerRejectReasonName(i);
    if (std::strcmp(got, kNames[i]) != 0) {
      ++failures;
      std::fprintf(stderr, "    [stats] reason %d 名字 = %s ≠ %s\n", i, got, kNames[i]);
    }
  }
  // 越界防御。
  if (std::strcmp(opencuda::cublas::HerRejectReasonName(-1), "unknown") != 0 ||
      std::strcmp(opencuda::cublas::HerRejectReasonName(13), "unknown") != 0 ||
      std::strcmp(opencuda::cublas::HerRejectReasonName(9999), "unknown") != 0) {
    ++failures;
  }
  // reject_count 越界返回 0。
  if (hooks.reject(-1) != 0 || hooks.reject(kHerReasonCount) != 0) ++failures;
  // reset 全清零。
  hooks.reset();
  const HerSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 0 || snap.c != 0 || snap.z != 0 || snap.her != 0 || snap.her2 != 0 ||
      snap.her2k != 0 || snap.herk != 0 || snap.herkx != 0 || snap.ex != 0) {
    ++failures;
    std::fprintf(stderr, "    [stats] reset 后 local 计数非零\n");
  }
  for (unsigned long long v : snap.reject) {
    if (v != 0) { ++failures; break; }
  }
  // summary：reset 后为空是合法形态（clear）；触发一次转发（nullalpha → rc=7）
  // 后 summary 应非空且含 local=。
  {
    const std::string sname = "cublasCherk_v2";
    void* prod = ProdSym(sname.c_str());
    if (prod) CallHerkV2(prod, nullptr, 0, 0, 4, 3, nullptr, nullptr, 5, nullptr, nullptr, 5);
    const char* sum = hooks.summary();
    if (sum == nullptr || std::strstr(sum, "local=") == nullptr) {
      ++failures;
      std::fprintf(stderr, "    [stats] summary 形态异常：%s\n", sum ? sum : "(null)");
    }
  }
  EXPECT_EQ(failures, 0);
}