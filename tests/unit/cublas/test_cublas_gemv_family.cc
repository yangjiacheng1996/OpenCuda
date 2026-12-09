// OpenCuda · 单元测试 · V1 L2 gemv 族（SA-0118）
//
// 任务：T-cublas-v1-l2-gemv-family · SA-0118（类 (iii) 爬坡第九 batch）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   SA-0118 给 27 个 W 符号加强定义（本地 = 复用 n=1 GEMM 映射，SA-0021 先例；
//   cublasSgemv_v2 已是 T —— SA-0021，本批不碰，binding 用例里验证「未变」）：
//   → v2 容差矩阵：D/C/Z × trans{N,T} × 形状 {(3,5,lda=4),(8,16,lda=8),
//     (33,65,lda=34)}：产物 vs CPU 高精度参考（容差）+ 产物 vs 官方（容差）+
//     跨运行逐位自洽 + 钩子 Δ。容差档位：fp32（S/C）rtol=1e-5 / fp64（D/Z）
//     rtol=1e-10（探针实测裕量 S 8.7e-8 / D 1.5e-16 / C 1.2e-7 / Z 1.9e-16）。
//     ⚠ 官方 C 族有跨进程 1-ulp 抖动（det 探针双峰 3/5 vs 2/5）→ 复数对照
//     **必须容差**（逐位对官方本身都不 sound）。
//   → _v2_64：S/D/C/Z × trans{N,T}（int64 维度）容差 + 自洽 + 钩子 Δ。
//   → batched：S/D/C/Z（设备指针数组 = 真设备内存）vs 官方容差 + 钩子 Δ
//     （每次调用 +1，非每批）；strided：S/D/C/Z（stride 元素数；含 stride=0
//     共享矩阵子 case）vs 官方容差 + 钩子 Δ。
//   → v1 legacy：S/D/C/Z × 'n'/'t' + S × 'N'/'T' vs CPU 参考（容差）+ 自洽 +
//     钩子 Δ。**不调官方 v1**（毒化共享堆 —— SA-0111~0117 纪律；v1 'c' =
//     共轭转置 → 转发路径无单测，诚实标注）。
//   → 退化路由（全部探针实证官方健康 → 可进共享套件）：m=0/n=0（rc=0 no-op）/
//     incx=2、incy=2（rc=0）/trans=C 实数与复数（rc=0）/trans=2 非法枚举（rc=0，
//     不钉 y quirk）/lda<m（rc=7）/batch0（rc=0）/batchNeg（rc=7）→ 转发 +
//     对应计数 + rc 与官方一致 + local 不动。
//   → NULL handle：rc=1 一致 + null_handle 计数（SA-0021 先例）。
//   → DEVICE 指针模式：**设备标量缓冲**（SA-0117 坑#2 纪律）→ 转发 + device_mode
//     计数 + 恢复 HOST（自清理）+ HOST sanity（local 路径恢复）。
//   → alpha/beta 短状态机复刻：S 2×2×{none,anan,xnan,ynan} 全矩阵 + C 代表 6 ——
//     产物 observable == 官方 observable（clean 值逐位；NaN → 两侧皆 NaN 即语义
//     一致，payload 不钉 —— SA-0117 hpmv 同款）。官方 gemv 状态机（探针钉死）：
//     alpha==0 → 不读 A/B；beta==0 → 不读 C；alpha==0∧beta==0 → y:=0 无 NaN
//     传播（**与 hpmv 的 beta==0 恒读 A/x 不同！**）；本实现 GEMM 内核同约定。
//   → binding：27 符号在产物 .dynsym 全部 STB_GLOBAL + defined（W→T 证明）+
//     cublasSgemv_v2 仍 T（未变）。
//   → 计数行为：reset 全清零；13 条枚举名字 + 顺序钉死（含越界防御）。
//
// ── 排除出共享套件的路径（§9.2.1#3 + 红线 D；探针证据在 ~/sa0118/out/）────────
//   * NULL 数据指针（官方 rc=7 但沿 SA-0117 纪律不进套件）；
//   * incx<0 / incy<0 / stride<0（官方越界读/写 UB —— 没崩是运气）；
//   * batched 数组含 NULL 条目（官方 rc=0 但毒化后续 cublasCreate）；
//   * v2_64 超位维度（官方行为不透明：rc=0 无写入无崩溃）；
//   * 官方 v1 调用（毒化共享堆 → CPU 参照替代）；
//   * trans=2 的 y 值断言（官方按 T 处理是 quirk，只断言 rc + 计数）；
//   * incx=0（官方 rc=0 步长 0 广播 quirk —— 路由证明由 incx=2 承担）。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁（第 2 条自清理）；DEVICE 模式
//     用例跑完**恢复 HOST**；官方与产物独立缓冲同输入；
//   * BLAS 向量永远设备缓冲（SA-0117 坑#4）；DEVICE 标量永远设备缓冲（坑#2）；
//   * 读回缓冲 ≤ 分配宽度（DevBuf::Get 拒绝超量 —— 探针首跑教训）。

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
#include "libcudart/cublas/cublas_gemv_stats.h"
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

constexpr int kGemvReasonCount = opencuda::cublas::kGemvRejectReasonCount;
using opencuda::cublas::kGemvRejectNullHandle;
using opencuda::cublas::kGemvRejectNullPointer;
using opencuda::cublas::kGemvRejectTransUnsupported;
using opencuda::cublas::kGemvRejectShapeNonPositive;
using opencuda::cublas::kGemvRejectIncNotOne;
using opencuda::cublas::kGemvRejectLeadingDim;
using opencuda::cublas::kGemvRejectDimTooLarge;
using opencuda::cublas::kGemvRejectBatchCount;
using opencuda::cublas::kGemvRejectStride;
using opencuda::cublas::kGemvRejectDeviceMode;
using opencuda::cublas::kGemvRejectStream;
using opencuda::cublas::kGemvRejectDeviceArray;
using opencuda::cublas::kGemvRejectDriverLaunch;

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

struct GemvHooks {
  CountFn reject = nullptr;
  TotalFn local = nullptr, s = nullptr, d = nullptr, c = nullptr, z = nullptr;
  ResetFn reset = nullptr;
};
struct GemvSnapshot {
  unsigned long long local = 0, s = 0, d = 0, c = 0, z = 0;
  std::vector<unsigned long long> reject;
};

bool ResolveGemvHooks(GemvHooks* h, std::string* err) {
  h->reject = (CountFn)ProdSym("opencuda_cublas_gemv_reject_count");
  h->local = (TotalFn)ProdSym("opencuda_cublas_gemv_local_count");
  h->s = (TotalFn)ProdSym("opencuda_cublas_gemv_s_local_count");
  h->d = (TotalFn)ProdSym("opencuda_cublas_gemv_d_local_count");
  h->c = (TotalFn)ProdSym("opencuda_cublas_gemv_c_local_count");
  h->z = (TotalFn)ProdSym("opencuda_cublas_gemv_z_local_count");
  h->reset = (ResetFn)ProdSym("opencuda_cublas_gemv_admit_reset_stats");
  if (!h->reject || !h->local || !h->s || !h->d || !h->c || !h->z || !h->reset) {
    *err = "产物里缺少 gemv 强定义或钩子";
    return false;
  }
  return true;
}

GemvSnapshot SnapshotHooks(const GemvHooks& h) {
  GemvSnapshot snap;
  snap.local = h.local();
  snap.s = h.s();
  snap.d = h.d();
  snap.c = h.c();
  snap.z = h.z();
  snap.reject.resize(static_cast<size_t>(kGemvReasonCount), 0);
  for (int i = 0; i < kGemvReasonCount; ++i) {
    snap.reject[static_cast<size_t>(i)] = h.reject(i);
  }
  return snap;
}

bool GpuPrerequisites(GemvHooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveGemvHooks(h, err);
}

// ── 设备缓冲 RAII（DriverApi；Get 拒绝超量读回）────────────────────────────────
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
  bool Upload(const void* host, size_t n) {  // 重传（自洽用例重置 y）
    return n <= bytes && GetDriver().memcpy_htod_v2(ptr, host, n) == CUDA_SUCCESS;
  }
  bool Get(void* host, size_t n) const {
    const DriverApi& api = GetDriver();
    return n <= bytes && api.memcpy_dtoh_v2(host, ptr, n) == CUDA_SUCCESS;
  }
  void Free() {
    if (ptr) { GetDriver().mem_free_v2(ptr); ptr = 0; }
    bytes = 0;
  }
  ~DevBuf() { Free(); }
};

void SyncDefault() { GetDriver().stream_synchronize(nullptr); }

// ── FP 工具（全尾数熵有限值；SA-0117 同款）────────────────────────────────────
float GenF32(uint32_t h) {
  const uint32_t sign = (h & 1u) << 31;
  const uint32_t exp = 100u + ((h >> 1) % 31u);
  const uint32_t mant = (h >> 6) & 0x7FFFFFu;
  float f;
  const uint32_t b = sign | (exp << 23) | mant;
  std::memcpy(&f, &b, 4);
  return f;
}
double GenF64(uint64_t h) {
  const uint64_t sign = (h & 1ull) << 63;
  const uint64_t exp = 1000ull + ((h >> 1) % 200ull);
  const uint64_t mant = (h >> 9) & 0xFFFFFFFFFFFFFull;
  double d;
  const uint64_t b = sign | (exp << 52) | mant;
  std::memcpy(&d, &b, 8);
  return d;
}

// ── RefOps：每 (T, 复数?) 的输入生成 / CPU 参考 / 相对误差 / 状态机等价 ─────────
// 参考一律高精度累加（fp32/复数 fp32 → double；fp64 → double 即自身）。
// trans：0=N 1=T 2=C（共轭）。A 列主序 m×n（lda ≥ m）：A(i,j) = A[j*lda+i]。
template <typename T, bool Cplx>
struct RefOps;

template <>
struct RefOps<float, false> {
  static float Zero() { return 0.0f; }
  static float One() { return 1.0f; }
  static float FromInt(int v) { return (float)v; }
  static float Nan() { float f = 0.0f; uint32_t b = 0x7fc00000u; std::memcpy(&f, &b, 4); return f; }
  static float Sentinel() { return -12345.0f; }
  static void Gen(std::vector<float>* A, std::vector<float>* x, std::vector<float>* y0,
                  uint64_t seed, float* alpha, float* beta) {
    for (size_t q = 0; q < A->size(); ++q) (*A)[q] = GenF32((uint32_t)(q * 2654435761u + seed));
    for (size_t i = 0; i < x->size(); ++i) (*x)[i] = GenF32((uint32_t)(i * 40503u + seed + 7u));
    for (size_t i = 0; i < y0->size(); ++i) (*y0)[i] = GenF32((uint32_t)(i * 31337u + seed + 9u));
    *alpha = GenF32((uint32_t)(seed * 1103515245u + 12345u));
    *beta = GenF32((uint32_t)(seed * 69069u + 54321u));
  }
  static void Ref(int m, int n, const float* A, int lda, int trans, const float* x, float alpha,
                  float* y, float beta) {
    const int out = (trans == 0) ? m : n;
    for (int t = 0; t < out; ++t) {
      double acc = 0;
      if (trans == 0) {
        for (int j = 0; j < n; ++j) acc += (double)A[(size_t)j * lda + t] * x[j];
      } else {
        for (int i = 0; i < m; ++i) acc += (double)A[(size_t)t * lda + i] * x[i];
      }
      y[t] = (float)(alpha * acc + beta * y[t]);
    }
  }
  static double RelErr(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      num += (double)((a[i] - b[i]) * (a[i] - b[i]));
      den += (double)(b[i] * b[i]);
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
  }
  static bool SmEqual(float p, float o) {
    const bool np = std::isnan(p), no = std::isnan(o);
    if (np || no) return np == no;  // NaN → 两侧皆 NaN 即语义一致（payload 不钉）
    uint32_t pb, ob;
    std::memcpy(&pb, &p, 4);
    std::memcpy(&ob, &o, 4);
    return pb == ob;
  }
};

template <>
struct RefOps<double, false> {
  static double Zero() { return 0.0; }
  static double One() { return 1.0; }
  static double FromInt(int v) { return (double)v; }
  static double Nan() {
    double d = 0.0;
    uint64_t b = 0x7ff8000000000000ull;
    std::memcpy(&d, &b, 8);
    return d;
  }
  static double Sentinel() { return -12345.0; }
  static void Gen(std::vector<double>* A, std::vector<double>* x, std::vector<double>* y0,
                  uint64_t seed, double* alpha, double* beta) {
    for (size_t q = 0; q < A->size(); ++q) (*A)[q] = GenF64((uint64_t)(q * 2862933555777777ull + seed));
    for (size_t i = 0; i < x->size(); ++i) (*x)[i] = GenF64((uint64_t)(i * 2222277777777777ull + seed + 7u));
    for (size_t i = 0; i < y0->size(); ++i) (*y0)[i] = GenF64((uint64_t)(i * 31337ull + seed + 9u));
    *alpha = GenF64((uint64_t)(seed * 1103515245ull + 12345u));
    *beta = GenF64((uint64_t)(seed * 69069ull + 54321u));
  }
  static void Ref(int m, int n, const double* A, int lda, int trans, const double* x, double alpha,
                  double* y, double beta) {
    const int out = (trans == 0) ? m : n;
    for (int t = 0; t < out; ++t) {
      double acc = 0;
      if (trans == 0) {
        for (int j = 0; j < n; ++j) acc += A[(size_t)j * lda + t] * x[j];
      } else {
        for (int i = 0; i < m; ++i) acc += A[(size_t)t * lda + i] * x[i];
      }
      y[t] = alpha * acc + beta * y[t];
    }
  }
  static double RelErr(const std::vector<double>& a, const std::vector<double>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      num += (a[i] - b[i]) * (a[i] - b[i]);
      den += b[i] * b[i];
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
  }
  static bool SmEqual(double p, double o) {
    const bool np = std::isnan(p), no = std::isnan(o);
    if (np || no) return np == no;
    uint64_t pb, ob;
    std::memcpy(&pb, &p, 8);
    std::memcpy(&ob, &o, 8);
    return pb == ob;
  }
};

// ── 复数公共骨架（分量 double 累加；输出落回 T）────────────────────────────────
struct DCplx { double x = 0, y = 0; };

template <typename T>
struct CplxRefBase {
  static void RefCore(int m, int n, const T* A, int lda, int trans, const T* x, T alpha, T* y,
                      T beta) {
    const int out = (trans == 0) ? m : n;
    const int cnt = (trans == 0) ? n : m;
    for (int t = 0; t < out; ++t) {
      DCplx acc;
      for (int p = 0; p < cnt; ++p) {
        const T& a = A[(size_t)((trans == 0) ? p : t) * lda + ((trans == 0) ? t : p)];
        const T& xv = x[p];
        const double ar = (double)a.x, ai = (double)a.y;
        const double xr = (double)xv.x, xi = (double)xv.y;
        if (trans == 2) {  // 共轭转置
          acc.x += ar * xr + ai * xi;
          acc.y += ai * xr - ar * xi;
        } else {
          acc.x += ar * xr - ai * xi;
          acc.y += ar * xi + ai * xr;
        }
      }
      const T& yv = y[t];
      const double yr = (double)alpha.x, yi = (double)alpha.y;
      const double br = (double)beta.x, bi = (double)beta.y;
      const double ox = (double)yv.x, oy = (double)yv.y;
      T o;
      o.x = (decltype(o.x))(yr * acc.x - yi * acc.y + br * ox - bi * oy);
      o.y = (decltype(o.y))(yr * acc.y + yi * acc.x + br * oy + bi * ox);
      y[t] = o;
    }
  }
  static double RelErrCore(const std::vector<T>& a, const std::vector<T>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      num += (double)((a[i].x - b[i].x) * (a[i].x - b[i].x) + (a[i].y - b[i].y) * (a[i].y - b[i].y));
      den += (double)(b[i].x * b[i].x + b[i].y * b[i].y);
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
  }
};

template <>
struct RefOps<cuComplex, true> : CplxRefBase<cuComplex> {
  static cuComplex Zero() { cuComplex v; v.x = 0.0f; v.y = 0.0f; return v; }
  static cuComplex One() { cuComplex v; v.x = 1.0f; v.y = 0.0f; return v; }
  static cuComplex FromInt(int v) { cuComplex r; r.x = (float)v; r.y = 0.0f; return r; }
  static cuComplex Nan() {
    cuComplex v;
    uint32_t b = 0x7fc00000u;
    std::memcpy(&v.x, &b, 4);
    std::memcpy(&v.y, &b, 4);
    return v;
  }
  static cuComplex Sentinel() { cuComplex v; v.x = -12345.0f; v.y = 54321.0f; return v; }
  static void Gen(std::vector<cuComplex>* A, std::vector<cuComplex>* x, std::vector<cuComplex>* y0,
                  uint64_t seed, cuComplex* alpha, cuComplex* beta) {
    for (size_t q = 0; q < A->size(); ++q) {
      (*A)[q].x = GenF32((uint32_t)(q * 2654435761u + seed));
      (*A)[q].y = GenF32((uint32_t)(q * 2246822519u + seed + 3u));
    }
    for (size_t i = 0; i < x->size(); ++i) {
      (*x)[i].x = GenF32((uint32_t)(i * 40503u + seed + 7u));
      (*x)[i].y = GenF32((uint32_t)(i * 668265263u + seed + 5u));
    }
    for (size_t i = 0; i < y0->size(); ++i) {
      (*y0)[i].x = GenF32((uint32_t)(i * 31337u + seed + 9u));
      (*y0)[i].y = GenF32((uint32_t)(i * 131071u + seed + 11u));
    }
    alpha->x = GenF32((uint32_t)(seed * 1103515245u + 12345u));
    alpha->y = GenF32((uint32_t)(seed * 69069u + 54321u));
    beta->x = GenF32((uint32_t)(seed * 51719u + 99u));
    beta->y = GenF32((uint32_t)(seed * 37u + 77u));
  }
  static void Ref(int m, int n, const cuComplex* A, int lda, int trans, const cuComplex* x,
                  cuComplex alpha, cuComplex* y, cuComplex beta) {
    RefCore(m, n, A, lda, trans, x, alpha, y, beta);
  }
  static double RelErr(const std::vector<cuComplex>& a, const std::vector<cuComplex>& b) {
    return RelErrCore(a, b);
  }
  static bool SmEqual(cuComplex p, cuComplex o) {
    auto comp = [](float pv, float ov) {
      const bool np = std::isnan(pv), no = std::isnan(ov);
      if (np || no) return np == no;
      uint32_t pb, ob;
      std::memcpy(&pb, &pv, 4);
      std::memcpy(&ob, &ov, 4);
      return pb == ob;
    };
    return comp(p.x, o.x) && comp(p.y, o.y);
  }
};

template <>
struct RefOps<cuDoubleComplex, true> : CplxRefBase<cuDoubleComplex> {
  static cuDoubleComplex Zero() { cuDoubleComplex v; v.x = 0.0; v.y = 0.0; return v; }
  static cuDoubleComplex One() { cuDoubleComplex v; v.x = 1.0; v.y = 0.0; return v; }
  static cuDoubleComplex FromInt(int v) { cuDoubleComplex r; r.x = (double)v; r.y = 0.0; return r; }
  static cuDoubleComplex Nan() {
    cuDoubleComplex v;
    uint64_t b = 0x7ff8000000000000ull;
    std::memcpy(&v.x, &b, 8);
    std::memcpy(&v.y, &b, 8);
    return v;
  }
  static cuDoubleComplex Sentinel() { cuDoubleComplex v; v.x = -12345.0; v.y = 54321.0; return v; }
  static void Gen(std::vector<cuDoubleComplex>* A, std::vector<cuDoubleComplex>* x,
                  std::vector<cuDoubleComplex>* y0, uint64_t seed, cuDoubleComplex* alpha,
                  cuDoubleComplex* beta) {
    for (size_t q = 0; q < A->size(); ++q) {
      (*A)[q].x = GenF64((uint64_t)(q * 2862933555777777ull + seed));
      (*A)[q].y = GenF64((uint64_t)(q * 1103515245ull + seed + 3u));
    }
    for (size_t i = 0; i < x->size(); ++i) {
      (*x)[i].x = GenF64((uint64_t)(i * 2222277777777777ull + seed + 7u));
      (*x)[i].y = GenF64((uint64_t)(i * 668265263ull + seed + 5u));
    }
    for (size_t i = 0; i < y0->size(); ++i) {
      (*y0)[i].x = GenF64((uint64_t)(i * 31337ull + seed + 9u));
      (*y0)[i].y = GenF64((uint64_t)(i * 131071ull + seed + 11u));
    }
    alpha->x = GenF64((uint64_t)(seed * 1103515245ull + 12345u));
    alpha->y = GenF64((uint64_t)(seed * 69069ull + 54321u));
    beta->x = GenF64((uint64_t)(seed * 51719ull + 99u));
    beta->y = GenF64((uint64_t)(seed * 37ull + 77u));
  }
  static void Ref(int m, int n, const cuDoubleComplex* A, int lda, int trans,
                  const cuDoubleComplex* x, cuDoubleComplex alpha, cuDoubleComplex* y,
                  cuDoubleComplex beta) {
    RefCore(m, n, A, lda, trans, x, alpha, y, beta);
  }
  static double RelErr(const std::vector<cuDoubleComplex>& a,
                       const std::vector<cuDoubleComplex>& b) {
    return RelErrCore(a, b);
  }
  static bool SmEqual(cuDoubleComplex p, cuDoubleComplex o) {
    auto comp = [](double pv, double ov) {
      const bool np = std::isnan(pv), no = std::isnan(ov);
      if (np || no) return np == no;
      uint64_t pb, ob;
      std::memcpy(&pb, &pv, 8);
      std::memcpy(&ob, &ov, 8);
      return pb == ob;
    };
    return comp(p.x, o.x) && comp(p.y, o.y);
  }
};

// ── 变体函数指针别名（全类型统一形态）──────────────────────────────────────────
template <typename T>
using V2Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const T*, const T*,
                                int, const T*, int, const T*, T*, int);
template <typename T>
using V264Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int64_t, int64_t, const T*,
                                  const T*, int64_t, const T*, int64_t, const T*, T*, int64_t);
template <typename T>
using BatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const T*,
                                     const T* const*, int, const T* const*, int, const T*,
                                     T* const*, int, int);
template <typename T>
using StridedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, int, int, const T*,
                                     const T*, int, long long, const T*, int, long long, const T*,
                                     T*, int, long long, int);
template <typename T>
using V1Fn = void (*)(char, int, int, T, const T*, int, const T*, int, T, T*, int);

// ── 公共小工具 ────────────────────────────────────────────────────────────────
template <typename T>
std::vector<T> Slice(const std::vector<T>& v, int n) {
  return std::vector<T>(v.begin(), v.begin() + n);
}
cublasOperation_t OpOf(int trans) { return trans == 0 ? CUBLAS_OP_N : CUBLAS_OP_T; }
char TypeLetter(int type) { return type == 0 ? 'S' : type == 1 ? 'D' : type == 2 ? 'C' : 'Z'; }
double TolOf(int type) { return (type == 0 || type == 2) ? 1e-5 : 1e-10; }

// ════════════════════════════════════════════════════════════════════════════
// 运行器 1：v2（int 维度）—— 产物 vs CPU 参考 + vs 官方（容差）+ 自洽
// ════════════════════════════════════════════════════════════════════════════
template <typename T, bool Cplx>
void RunV2One(cublasHandle_t h, V2Fn<T> fn_prod, V2Fn<T> fn_off, const char* tag, int m, int n,
              int lda, int trans, uint64_t seed, double rtol, int* failures) {
  using Ops = RefOps<T, Cplx>;
  const int xlen = (trans == 0) ? n : m;
  const int ylen = (trans == 0) ? m : n;
  const size_t es = sizeof(T);
  std::vector<T> A((size_t)lda * n), x(xlen + 2, Ops::Zero()), y0(ylen + 2, Ops::Zero());
  T alpha{}, beta{};
  Ops::Gen(&A, &x, &y0, seed, &alpha, &beta);
  std::vector<T> ref = y0;
  Ops::Ref(m, n, A.data(), lda, trans, x.data(), alpha, ref.data(), beta);

  DevBuf ab, xb, ypb, yob;
  if (!ab.Put(A.data(), A.size() * es) || !xb.Put(x.data(), x.size() * es) ||
      !ypb.Put(y0.data(), y0.size() * es) || !yob.Put(y0.data(), y0.size() * es)) {
    ++*failures;
    std::fprintf(stderr, "    [%s] 设备缓冲建败\n", tag);
    return;
  }
  if (fn_prod == nullptr) {
    ++*failures;
    std::fprintf(stderr, "    [%s] 产物符号缺失\n", tag);
    return;
  }
  const cublasStatus_t rc_p = fn_prod(h, OpOf(trans), m, n, &alpha,
                                      reinterpret_cast<const T*>(ab.ptr), lda,
                                      reinterpret_cast<const T*>(xb.ptr), 1, &beta,
                                      reinterpret_cast<T*>(ypb.ptr), 1);
  SyncDefault();
  std::vector<T> got(ylen + 2, Ops::Sentinel());
  if (!ypb.Get(got.data(), got.size() * es)) {
    ++*failures;
    std::fprintf(stderr, "    [%s] 读回失败\n", tag);
    return;
  }
  const std::vector<T> gp = Slice(got, ylen), gr = Slice(ref, ylen);
  const double e_ref = Ops::RelErr(gp, gr);
  if (rc_p != CUBLAS_STATUS_SUCCESS || !(e_ref <= rtol)) {
    ++*failures;
    std::fprintf(stderr, "    [%s vs ref] rc=%d e=%.3e rtol=%.0e\n", tag, (int)rc_p, e_ref, rtol);
  }
  if (fn_off != nullptr) {
    const cublasStatus_t rc_o = fn_off(h, OpOf(trans), m, n, &alpha,
                                       reinterpret_cast<const T*>(ab.ptr), lda,
                                       reinterpret_cast<const T*>(xb.ptr), 1, &beta,
                                       reinterpret_cast<T*>(yob.ptr), 1);
    SyncDefault();
    std::vector<T> got_off(ylen + 2, Ops::Sentinel());
    yob.Get(got_off.data(), got_off.size() * es);
    const std::vector<T> go = Slice(got_off, ylen);
    const double e_off = Ops::RelErr(gp, go);
    if (rc_o != CUBLAS_STATUS_SUCCESS || !(e_off <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s vs off] rc_o=%d e=%.3e rtol=%.0e\n", tag, (int)rc_o, e_off,
                   rtol);
    }
  }
  // 跨运行逐位自洽（重传 y0 → 再跑 → 逐位一致）。
  ypb.Upload(y0.data(), y0.size() * es);
  fn_prod(h, OpOf(trans), m, n, &alpha, reinterpret_cast<const T*>(ab.ptr), lda,
          reinterpret_cast<const T*>(xb.ptr), 1, &beta, reinterpret_cast<T*>(ypb.ptr), 1);
  SyncDefault();
  std::vector<T> got2(ylen + 2, Ops::Sentinel());
  ypb.Get(got2.data(), got2.size() * es);
  for (int i = 0; i < ylen; ++i) {
    if (!Ops::SmEqual(gp[static_cast<size_t>(i)], got2[static_cast<size_t>(i)])) {
      ++*failures;
      std::fprintf(stderr, "    [%s] 自洽失败 y[%d]\n", tag, i);
      break;
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 运行器 2：_v2_64（int64 维度）
// ════════════════════════════════════════════════════════════════════════════
template <typename T, bool Cplx>
void RunV264One(cublasHandle_t h, V264Fn<T> fn_prod, V264Fn<T> fn_off, const char* tag, int64_t m,
                int64_t n, int64_t lda, int trans, uint64_t seed, double rtol, int* failures) {
  using Ops = RefOps<T, Cplx>;
  const int64_t xlen = (trans == 0) ? n : m;
  const int64_t ylen = (trans == 0) ? m : n;
  const size_t es = sizeof(T);
  std::vector<T> A((size_t)(lda * n)), x((size_t)xlen + 2, Ops::Zero()),
      y0((size_t)ylen + 2, Ops::Zero());
  T alpha{}, beta{};
  Ops::Gen(&A, &x, &y0, seed, &alpha, &beta);
  std::vector<T> ref = y0;
  Ops::Ref((int)m, (int)n, A.data(), (int)lda, trans, x.data(), alpha, ref.data(), beta);

  DevBuf ab, xb, ypb, yob;
  if (!ab.Put(A.data(), A.size() * es) || !xb.Put(x.data(), x.size() * es) ||
      !ypb.Put(y0.data(), y0.size() * es) || !yob.Put(y0.data(), y0.size() * es)) {
    ++*failures;
    std::fprintf(stderr, "    [%s] 设备缓冲建败\n", tag);
    return;
  }
  if (fn_prod == nullptr) {
    ++*failures;
    std::fprintf(stderr, "    [%s] 产物符号缺失\n", tag);
    return;
  }
  const cublasStatus_t rc_p = fn_prod(h, OpOf(trans), m, n, &alpha,
                                      reinterpret_cast<const T*>(ab.ptr), lda,
                                      reinterpret_cast<const T*>(xb.ptr), 1, &beta,
                                      reinterpret_cast<T*>(ypb.ptr), 1);
  SyncDefault();
  std::vector<T> got((size_t)ylen + 2, Ops::Sentinel());
  if (!ypb.Get(got.data(), got.size() * es)) {
    ++*failures;
    std::fprintf(stderr, "    [%s] 读回失败\n", tag);
    return;
  }
  const std::vector<T> gp = Slice(got, (int)ylen), gr = Slice(ref, (int)ylen);
  const double e_ref = Ops::RelErr(gp, gr);
  if (rc_p != CUBLAS_STATUS_SUCCESS || !(e_ref <= rtol)) {
    ++*failures;
    std::fprintf(stderr, "    [%s vs ref] rc=%d e=%.3e rtol=%.0e\n", tag, (int)rc_p, e_ref, rtol);
  }
  if (fn_off != nullptr) {
    const cublasStatus_t rc_o = fn_off(h, OpOf(trans), m, n, &alpha,
                                       reinterpret_cast<const T*>(ab.ptr), lda,
                                       reinterpret_cast<const T*>(xb.ptr), 1, &beta,
                                       reinterpret_cast<T*>(yob.ptr), 1);
    SyncDefault();
    std::vector<T> got_off((size_t)ylen + 2, Ops::Sentinel());
    yob.Get(got_off.data(), got_off.size() * es);
    const std::vector<T> go = Slice(got_off, (int)ylen);
    const double e_off = Ops::RelErr(gp, go);
    if (rc_o != CUBLAS_STATUS_SUCCESS || !(e_off <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s vs off] rc_o=%d e=%.3e rtol=%.0e\n", tag, (int)rc_o, e_off,
                   rtol);
    }
  }
  ypb.Upload(y0.data(), y0.size() * es);
  fn_prod(h, OpOf(trans), m, n, &alpha, reinterpret_cast<const T*>(ab.ptr), lda,
          reinterpret_cast<const T*>(xb.ptr), 1, &beta, reinterpret_cast<T*>(ypb.ptr), 1);
  SyncDefault();
  std::vector<T> got2((size_t)ylen + 2, Ops::Sentinel());
  ypb.Get(got2.data(), got2.size() * es);
  for (int64_t i = 0; i < ylen; ++i) {
    if (!Ops::SmEqual(gp[static_cast<size_t>(i)], got2[static_cast<size_t>(i)])) {
      ++*failures;
      std::fprintf(stderr, "    [%s] 自洽失败 y[%lld]\n", tag, (long long)i);
      break;
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 运行器 3：Batched（设备指针数组 = 真设备内存）
// ════════════════════════════════════════════════════════════════════════════
template <typename T, bool Cplx>
void RunBatchedOne(cublasHandle_t h, BatchedFn<T> fn_prod, BatchedFn<T> fn_off, const char* tag,
                   int m, int n, int lda, int batch, int trans, uint64_t seed, double rtol,
                   int* failures) {
  using Ops = RefOps<T, Cplx>;
  const int xlen = (trans == 0) ? n : m;
  const int ylen = (trans == 0) ? m : n;
  const size_t es = sizeof(T);
  std::vector<std::vector<T>> hA(batch, std::vector<T>((size_t)lda * n));
  std::vector<std::vector<T>> hx(batch, std::vector<T>(xlen + 2, Ops::Zero()));
  std::vector<std::vector<T>> hy0(batch, std::vector<T>(ylen + 2, Ops::Zero()));
  std::vector<std::vector<T>> href(batch);
  T alpha{}, beta{}, alpha0{}, beta0{};
  for (int b = 0; b < batch; ++b) {
    Ops::Gen(&hA[b], &hx[b], &hy0[b], seed + 1000u * (uint64_t)(b + 1), &alpha, &beta);
    if (b == 0) {
      alpha0 = alpha;
      beta0 = beta;
    } else {
      alpha = alpha0;  // batched：单一标量（全批共享）
      beta = beta0;
    }
    href[b] = hy0[b];
    Ops::Ref(m, n, hA[b].data(), lda, trans, hx[b].data(), alpha, href[b].data(), beta);
  }
  // 设备缓冲 + 指针数组。
  std::vector<DevBuf> adb(batch), xdb(batch), ypdb(batch), yodb(batch);
  std::vector<uint64_t> aarr(batch, 0), xarr(batch, 0), yarr(batch, 0), yarroff(batch, 0);
  for (int b = 0; b < batch; ++b) {
    if (!adb[b].Put(hA[b].data(), hA[b].size() * es) ||
        !xdb[b].Put(hx[b].data(), hx[b].size() * es) ||
        !ypdb[b].Put(hy0[b].data(), hy0[b].size() * es) ||
        !yodb[b].Put(hy0[b].data(), hy0[b].size() * es)) {
      ++*failures;
      std::fprintf(stderr, "    [%s] 设备缓冲建败 b=%d\n", tag, b);
      return;
    }
    aarr[static_cast<size_t>(b)] = adb[static_cast<size_t>(b)].ptr;
    xarr[static_cast<size_t>(b)] = xdb[static_cast<size_t>(b)].ptr;
    yarr[static_cast<size_t>(b)] = ypdb[static_cast<size_t>(b)].ptr;
    yarroff[static_cast<size_t>(b)] = yodb[static_cast<size_t>(b)].ptr;
  }
  DevBuf aar, xar, yar, yaroff;
  if (!aar.Put(aarr.data(), aarr.size() * 8) || !xar.Put(xarr.data(), xarr.size() * 8) ||
      !yar.Put(yarr.data(), yarr.size() * 8) ||
      !yaroff.Put(yarroff.data(), yarroff.size() * 8)) {
    ++*failures;
    std::fprintf(stderr, "    [%s] 指针数组上传败\n", tag);
    return;
  }
  if (fn_prod == nullptr) {
    ++*failures;
    std::fprintf(stderr, "    [%s] 产物符号缺失\n", tag);
    return;
  }
  const cublasStatus_t rc_p = fn_prod(
      h, OpOf(trans), m, n, &alpha, reinterpret_cast<const T* const*>(aar.ptr), lda,
      reinterpret_cast<const T* const*>(xar.ptr), 1, &beta,
      reinterpret_cast<T* const*>(yar.ptr), 1, batch);
  SyncDefault();
  for (int b = 0; b < batch; ++b) {
    std::vector<T> got(ylen + 2, Ops::Sentinel());
    if (!ypdb[static_cast<size_t>(b)].Get(got.data(), got.size() * es)) continue;
    const std::vector<T> gp = Slice(got, ylen), gr = Slice(href[static_cast<size_t>(b)], ylen);
    const double e = Ops::RelErr(gp, gr);
    if (rc_p != CUBLAS_STATUS_SUCCESS || !(e <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s b=%d] rc=%d e=%.3e rtol=%.0e\n", tag, b, (int)rc_p, e, rtol);
    }
  }
  if (fn_off != nullptr) {
    const cublasStatus_t rc_o = fn_off(h, OpOf(trans), m, n, &alpha,
                                       reinterpret_cast<const T* const*>(aar.ptr), lda,
                                       reinterpret_cast<const T* const*>(xar.ptr), 1, &beta,
                                       reinterpret_cast<T* const*>(yaroff.ptr), 1, batch);
    SyncDefault();
    for (int b = 0; b < batch; ++b) {
      std::vector<T> got_p(ylen + 2, Ops::Sentinel()), got_o(ylen + 2, Ops::Sentinel());
      ypdb[static_cast<size_t>(b)].Get(got_p.data(), got_p.size() * es);
      yodb[static_cast<size_t>(b)].Get(got_o.data(), got_o.size() * es);
      const double e = Ops::RelErr(Slice(got_p, ylen), Slice(got_o, ylen));
      if (rc_o != CUBLAS_STATUS_SUCCESS || !(e <= rtol)) {
        ++*failures;
        std::fprintf(stderr, "    [%s off b=%d] rc_o=%d e=%.3e\n", tag, b, (int)rc_o, e);
      }
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 运行器 4：StridedBatched（基址 + stride 元素数）
// ════════════════════════════════════════════════════════════════════════════
template <typename T, bool Cplx>
void RunStridedOne(cublasHandle_t h, StridedFn<T> fn_prod, StridedFn<T> fn_off, const char* tag,
                   int m, int n, int lda, long long strideA, long long stridex, long long stridey,
                   int batch, int trans, uint64_t seed, double rtol, int* failures) {
  using Ops = RefOps<T, Cplx>;
  const int xlen = (trans == 0) ? n : m;
  const int ylen = (trans == 0) ? m : n;
  const size_t es = sizeof(T);
  const size_t a_n = (size_t)((batch > 1 ? (batch - 1) * (strideA > 0 ? strideA : 0) : 0)) +
                     (size_t)lda * n + 8;
  const size_t x_n = (size_t)((batch - 1) * (stridex > 0 ? stridex : 0)) + (size_t)xlen + 8;
  const size_t y_n = (size_t)((batch - 1) * (stridey > 0 ? stridey : 0)) + (size_t)ylen + 8;
  std::vector<T> hA(a_n), hx(x_n, Ops::Zero()), hy0(y_n, Ops::Zero());
  T alpha{}, beta{};
  Ops::Gen(&hA, &hx, &hy0, seed, &alpha, &beta);
  std::vector<T> href = hy0;  // ⚠ Gen 之后再拷（参考的 y0 初值 = 设备上传的同一份）
  // 逐批参考（第 b 批 = 基址 + b*stride 切片；inc=1）。
  for (int b = 0; b < batch; ++b) {
    Ops::Ref(m, n, hA.data() + (size_t)(b * strideA), lda, trans,
            hx.data() + (size_t)(b * stridex), alpha, href.data() + (size_t)(b * stridey), beta);
  }
  DevBuf ab, xb, ypb, yob;
  if (!ab.Put(hA.data(), hA.size() * es) || !xb.Put(hx.data(), hx.size() * es) ||
      !ypb.Put(hy0.data(), hy0.size() * es) || !yob.Put(hy0.data(), hy0.size() * es)) {
    ++*failures;
    std::fprintf(stderr, "    [%s] 设备缓冲建败\n", tag);
    return;
  }
  if (fn_prod == nullptr) {
    ++*failures;
    std::fprintf(stderr, "    [%s] 产物符号缺失\n", tag);
    return;
  }
  const cublasStatus_t rc_p = fn_prod(h, OpOf(trans), m, n, &alpha,
                                      reinterpret_cast<const T*>(ab.ptr), lda, strideA,
                                      reinterpret_cast<const T*>(xb.ptr), 1, stridex, &beta,
                                      reinterpret_cast<T*>(ypb.ptr), 1, stridey, batch);
  SyncDefault();
  std::vector<T> got(y_n, Ops::Sentinel());
  if (!ypb.Get(got.data(), got.size() * es)) {
    ++*failures;
    std::fprintf(stderr, "    [%s] 读回失败\n", tag);
    return;
  }
  for (int b = 0; b < batch; ++b) {
    const size_t off = static_cast<size_t>(b * stridey);
    const std::vector<T> gp(got.begin() + off, got.begin() + off + ylen);
    const std::vector<T> gr(href.begin() + off, href.begin() + off + ylen);
    const double e = Ops::RelErr(gp, gr);
    if (rc_p != CUBLAS_STATUS_SUCCESS || !(e <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s b=%d] rc=%d e=%.3e rtol=%.0e\n", tag, b, (int)rc_p, e, rtol);
    }
  }
  if (fn_off != nullptr) {
    const cublasStatus_t rc_o = fn_off(h, OpOf(trans), m, n, &alpha,
                                       reinterpret_cast<const T*>(ab.ptr), lda, strideA,
                                       reinterpret_cast<const T*>(xb.ptr), 1, stridex, &beta,
                                       reinterpret_cast<T*>(yob.ptr), 1, stridey, batch);
    SyncDefault();
    std::vector<T> got_o(y_n, Ops::Sentinel());
    yob.Get(got_o.data(), got_o.size() * es);
    for (int b = 0; b < batch; ++b) {
      const size_t off = static_cast<size_t>(b * stridey);
      const std::vector<T> gp(got.begin() + off, got.begin() + off + ylen);
      const std::vector<T> go(got_o.begin() + off, got_o.begin() + off + ylen);
      const double e = Ops::RelErr(gp, go);
      if (rc_o != CUBLAS_STATUS_SUCCESS || !(e <= rtol)) {
        ++*failures;
        std::fprintf(stderr, "    [%s off b=%d] rc_o=%d e=%.3e\n", tag, b, (int)rc_o, e);
      }
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 运行器 5：v1 legacy（仅产物；官方 v1 毒化共享堆 → CPU 参照）
// ════════════════════════════════════════════════════════════════════════════
template <typename T, bool Cplx>
void RunV1One(cublasHandle_t h, V1Fn<T> fn_prod, const char* tag, char trans_char, int m, int n,
              int lda, uint64_t seed, double rtol, int* failures) {
  using Ops = RefOps<T, Cplx>;
  const int trans = (trans_char == 'n' || trans_char == 'N') ? 0 : 1;
  const int xlen = (trans == 0) ? n : m;
  const int ylen = (trans == 0) ? m : n;
  const size_t es = sizeof(T);
  std::vector<T> A((size_t)lda * n), x(xlen + 2, Ops::Zero()), y0(ylen + 2, Ops::Zero());
  T alpha{}, beta{};
  Ops::Gen(&A, &x, &y0, seed, &alpha, &beta);
  std::vector<T> ref = y0;
  Ops::Ref(m, n, A.data(), lda, trans, x.data(), alpha, ref.data(), beta);

  DevBuf ab, xb, ypb;
  if (!ab.Put(A.data(), A.size() * es) || !xb.Put(x.data(), x.size() * es) ||
      !ypb.Put(y0.data(), y0.size() * es)) {
    ++*failures;
    std::fprintf(stderr, "    [%s] 设备缓冲建败\n", tag);
    return;
  }
  if (fn_prod == nullptr) {
    ++*failures;
    std::fprintf(stderr, "    [%s] 产物符号缺失\n", tag);
    return;
  }
  // v1：alpha/beta 传值、char trans、void 返回、默认流。
  fn_prod(trans_char, m, n, alpha, reinterpret_cast<const T*>(ab.ptr), lda,
          reinterpret_cast<const T*>(xb.ptr), 1, beta, reinterpret_cast<T*>(ypb.ptr), 1);
  SyncDefault();
  std::vector<T> got(ylen + 2, Ops::Sentinel());
  if (!ypb.Get(got.data(), got.size() * es)) {
    ++*failures;
    std::fprintf(stderr, "    [%s] 读回失败\n", tag);
    return;
  }
  const std::vector<T> gp = Slice(got, ylen), gr = Slice(ref, ylen);
  const double e_ref = Ops::RelErr(gp, gr);
  if (!(e_ref <= rtol)) {
    ++*failures;
    std::fprintf(stderr, "    [%s vs ref] e=%.3e rtol=%.0e\n", tag, e_ref, rtol);
  }
  // 跨运行逐位自洽。
  ypb.Upload(y0.data(), y0.size() * es);
  fn_prod(trans_char, m, n, alpha, reinterpret_cast<const T*>(ab.ptr), lda,
          reinterpret_cast<const T*>(xb.ptr), 1, beta, reinterpret_cast<T*>(ypb.ptr), 1);
  SyncDefault();
  std::vector<T> got2(ylen + 2, Ops::Sentinel());
  ypb.Get(got2.data(), got2.size() * es);
  for (int i = 0; i < ylen; ++i) {
    if (!Ops::SmEqual(gp[static_cast<size_t>(i)], got2[static_cast<size_t>(i)])) {
      ++*failures;
      std::fprintf(stderr, "    [%s] 自洽失败 y[%d]\n", tag, i);
      break;
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 运行器 6：alpha/beta 短状态机（产物 vs 官方 observable 逐组合）
// ⚠ 用 _v2_64 符号（本批实现）—— cublasSgemv_v2 是 SA-0021 的符号（不走本批
//   钩子，测了等于没测）。m=2 n=2 lda=2：A=[1,2,3,4]（列主序），x=[1,1]，
//   y0=[7,7]；alpha/beta ∈ {0,1}（复数 (0,0)/(1,0)）；poison ∈ {none,anan,xnan,ynan}。
// ════════════════════════════════════════════════════════════════════════════
template <typename T, bool Cplx>
void RunSmOne(cublasHandle_t h, V264Fn<T> fn_prod, V264Fn<T> fn_off, const char* tag, int ai,
              int bi, const char* poison, int* failures) {
  using Ops = RefOps<T, Cplx>;
  const int64_t m = 2, n = 2, lda = 2;
  const size_t es = sizeof(T);
  std::vector<T> A = {Ops::FromInt(1), Ops::FromInt(2), Ops::FromInt(3), Ops::FromInt(4)};
  std::vector<T> x = {Ops::One(), Ops::One()};
  std::vector<T> y0 = {Ops::FromInt(7), Ops::FromInt(7)};
  const bool a_nan = std::strcmp(poison, "anan") == 0;
  const bool x_nan = std::strcmp(poison, "xnan") == 0;
  const bool y_nan = std::strcmp(poison, "ynan") == 0;
  if (a_nan) { A[0] = Ops::Nan(); A[2] = Ops::Nan(); }
  if (x_nan) { x[0] = Ops::Nan(); }
  if (y_nan) { y0[0] = Ops::Nan(); y0[1] = Ops::Nan(); }
  const T alpha = ai ? Ops::One() : Ops::Zero();
  const T beta = bi ? Ops::One() : Ops::Zero();

  DevBuf ab, xb, ypb, yob;
  if (!ab.Put(A.data(), A.size() * es) || !xb.Put(x.data(), x.size() * es) ||
      !ypb.Put(y0.data(), y0.size() * es) || !yob.Put(y0.data(), y0.size() * es)) {
    ++*failures;
    std::fprintf(stderr, "    [%s] 设备缓冲建败\n", tag);
    return;
  }
  if (fn_prod == nullptr || fn_off == nullptr) {
    ++*failures;
    std::fprintf(stderr, "    [%s] 符号缺失\n", tag);
    return;
  }
  fn_prod(h, CUBLAS_OP_N, m, n, &alpha, reinterpret_cast<const T*>(ab.ptr), lda,
          reinterpret_cast<const T*>(xb.ptr), 1, &beta, reinterpret_cast<T*>(ypb.ptr), 1);
  fn_off(h, CUBLAS_OP_N, m, n, &alpha, reinterpret_cast<const T*>(ab.ptr), lda,
         reinterpret_cast<const T*>(xb.ptr), 1, &beta, reinterpret_cast<T*>(yob.ptr), 1);
  SyncDefault();
  // ⚠ gp/go 宽度 = y0 分配宽度（m 元素；Get 拒绝超量 —— 超量会让两侧都读回
  //   哨兵 → SmEqual 空洞通过，本批首跑就踩了这个）。
  std::vector<T> gp(static_cast<size_t>(m), Ops::Sentinel()),
      go(static_cast<size_t>(m), Ops::Sentinel());
  const bool ok_p = ypb.Get(gp.data(), gp.size() * es);
  const bool ok_o = yob.Get(go.data(), go.size() * es);
  if (!ok_p || !ok_o) {
    ++*failures;
    std::fprintf(stderr, "    [%s] 读回失败\n", tag);
    return;
  }
  for (int64_t i = 0; i < m; ++i) {
    if (!Ops::SmEqual(gp[static_cast<size_t>(i)], go[static_cast<size_t>(i)])) {
      ++*failures;
      std::fprintf(stderr, "    [%s] observable 不一致 y[%lld]（产物 != 官方）\n", tag,
                   (long long)i);
    }
  }
}

// ── 退化路由小工具：产物/官方同输入 → rc 一致 + 指定原因计数 +1 + local 不动 ────
void RunRouteCase(const GemvHooks& hooks, const char* name, int reason,
                  const std::function<cublasStatus_t()>& prod_call,
                  const std::function<cublasStatus_t()>& off_call, int* failures) {
  const GemvSnapshot before = SnapshotHooks(hooks);
  const cublasStatus_t rc_p = prod_call();
  const cublasStatus_t rc_o = off_call();
  const GemvSnapshot after = SnapshotHooks(hooks);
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
  if (after.local != before.local) {
    ++*failures;
    std::fprintf(stderr, "    [route %s] local 动了（%llu → %llu）\n", name, before.local,
                 after.local);
  }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 用例 1：v2 容差矩阵（D/C/Z × trans{N,T} × 形状；S _v2 = SA-0021 不在本批）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasGemvFamily, V2ToleranceMatrix) {
  GemvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  struct Shape { int m, n, lda; };
  const Shape shapes[3] = {{3, 5, 4}, {8, 16, 8}, {33, 65, 34}};
  uint64_t seed = 1;
  for (int type = 1; type < 4; ++type) {  // D/C/Z（S _v2 = SA-0021）
    const double rtol = TolOf(type);
    for (int trans = 0; trans < 2; ++trans) {
      for (const Shape& sh : shapes) {
        char tag[64];
        std::snprintf(tag, sizeof(tag), "%c/%s/(%d,%d,lda=%d)", TypeLetter(type),
                      trans ? "T" : "N", sh.m, sh.n, sh.lda);
        switch (type) {
          case 1:
            RunV2One<double, false>(h, (V2Fn<double>)ProdSym("cublasDgemv_v2"),
                                    (V2Fn<double>)OffSym("cublasDgemv_v2"), tag, sh.m, sh.n, sh.lda,
                                    trans, seed++, rtol, &failures);
            break;
          case 2:
            RunV2One<cuComplex, true>(h, (V2Fn<cuComplex>)ProdSym("cublasCgemv_v2"),
                                      (V2Fn<cuComplex>)OffSym("cublasCgemv_v2"), tag, sh.m, sh.n,
                                      sh.lda, trans, seed++, rtol, &failures);
            break;
          default:
            RunV2One<cuDoubleComplex, true>(
                h, (V2Fn<cuDoubleComplex>)ProdSym("cublasZgemv_v2"),
                (V2Fn<cuDoubleComplex>)OffSym("cublasZgemv_v2"), tag, sh.m, sh.n, sh.lda, trans,
                seed++, rtol, &failures);
            break;
        }
      }
    }
  }

  // 钩子 Δ：18 case × 2 产物调用（容差 + 自洽）= 36 local；D/C/Z 各 12。
  const GemvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 36 || snap.d != 12 || snap.c != 12 || snap.z != 12 || snap.s != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 36/0/12/12/12）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 2：_v2_64（S/D/C/Z × trans{N,T}）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasGemvFamily, V2_64Representative) {
  GemvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int m = 8, n = 16, lda = 8;
  uint64_t seed = 100;
  for (int trans = 0; trans < 2; ++trans) {
    char tag[64];
    std::snprintf(tag, sizeof(tag), "v2_64/%s", trans ? "T" : "N");
    RunV264One<float, false>(h, (V264Fn<float>)ProdSym("cublasSgemv_v2_64"),
                             (V264Fn<float>)OffSym("cublasSgemv_v2_64"), tag, m, n, lda, trans,
                             seed++, 1e-5, &failures);
    RunV264One<double, false>(h, (V264Fn<double>)ProdSym("cublasDgemv_v2_64"),
                              (V264Fn<double>)OffSym("cublasDgemv_v2_64"), tag, m, n, lda, trans,
                              seed++, 1e-10, &failures);
    RunV264One<cuComplex, true>(h, (V264Fn<cuComplex>)ProdSym("cublasCgemv_v2_64"),
                                (V264Fn<cuComplex>)OffSym("cublasCgemv_v2_64"), tag, m, n, lda,
                                trans, seed++, 1e-5, &failures);
    RunV264One<cuDoubleComplex, true>(
        h, (V264Fn<cuDoubleComplex>)ProdSym("cublasZgemv_v2_64"),
        (V264Fn<cuDoubleComplex>)OffSym("cublasZgemv_v2_64"), tag, m, n, lda, trans, seed++, 1e-10,
        &failures);
  }

  // 钩子 Δ：8 case × 2 调用 = 16 local；每族 4。
  const GemvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 16 || snap.s != 4 || snap.d != 4 || snap.c != 4 || snap.z != 4) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 16/4/4/4/4）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 3：Batched（设备指针数组；S/D/C/Z × N + S × T）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasGemvFamily, BatchedTolerance) {
  GemvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int m = 3, n = 5, lda = 4, batch = 3;
  uint64_t seed = 200;
  RunBatchedOne<float, false>(h, (BatchedFn<float>)ProdSym("cublasSgemvBatched"),
                              (BatchedFn<float>)OffSym("cublasSgemvBatched"), "batched/S/N", m, n,
                              lda, batch, 0, seed++, 1e-5, &failures);
  RunBatchedOne<float, false>(h, (BatchedFn<float>)ProdSym("cublasSgemvBatched"),
                              (BatchedFn<float>)OffSym("cublasSgemvBatched"), "batched/S/T", m, n,
                              lda, batch, 1, seed++, 1e-5, &failures);
  RunBatchedOne<double, false>(h, (BatchedFn<double>)ProdSym("cublasDgemvBatched"),
                               (BatchedFn<double>)OffSym("cublasDgemvBatched"), "batched/D/N", m,
                               n, lda, batch, 0, seed++, 1e-10, &failures);
  RunBatchedOne<cuComplex, true>(h, (BatchedFn<cuComplex>)ProdSym("cublasCgemvBatched"),
                                 (BatchedFn<cuComplex>)OffSym("cublasCgemvBatched"), "batched/C/N",
                                 m, n, lda, batch, 0, seed++, 1e-5, &failures);
  RunBatchedOne<cuDoubleComplex, true>(
      h, (BatchedFn<cuDoubleComplex>)ProdSym("cublasZgemvBatched"),
      (BatchedFn<cuDoubleComplex>)OffSym("cublasZgemvBatched"), "batched/Z/N", m, n, lda, batch, 0,
      seed++, 1e-10, &failures);

  // 钩子 Δ：5 次产物调用 → local=5；s=2、d/c/z=1（每次调用 +1，非每批）。
  const GemvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 5 || snap.s != 2 || snap.d != 1 || snap.c != 1 || snap.z != 1) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 5/2/1/1/1）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 4：StridedBatched（S/D/C/Z × N + S strideA=0 共享矩阵）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasGemvFamily, StridedTolerance) {
  GemvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int m = 3, n = 5, lda = 4, batch = 3;
  const long long strideA = 16, stridex = 8, stridey = 8;  // 元素数（探针对 CPU 参考核对）
  uint64_t seed = 300;
  RunStridedOne<float, false>(h, (StridedFn<float>)ProdSym("cublasSgemvStridedBatched"),
                              (StridedFn<float>)OffSym("cublasSgemvStridedBatched"), "strided/S/N",
                              m, n, lda, strideA, stridex, stridey, batch, 0, seed++, 1e-5,
                              &failures);
  RunStridedOne<double, false>(h, (StridedFn<double>)ProdSym("cublasDgemvStridedBatched"),
                               (StridedFn<double>)OffSym("cublasDgemvStridedBatched"),
                               "strided/D/N", m, n, lda, strideA, stridex, stridey, batch, 0,
                               seed++, 1e-10, &failures);
  RunStridedOne<cuComplex, true>(
      h, (StridedFn<cuComplex>)ProdSym("cublasCgemvStridedBatched"),
      (StridedFn<cuComplex>)OffSym("cublasCgemvStridedBatched"), "strided/C/N", m, n, lda, strideA,
      stridex, stridey, batch, 0, seed++, 1e-5, &failures);
  RunStridedOne<cuDoubleComplex, true>(
      h, (StridedFn<cuDoubleComplex>)ProdSym("cublasZgemvStridedBatched"),
      (StridedFn<cuDoubleComplex>)OffSym("cublasZgemvStridedBatched"), "strided/Z/N", m, n, lda,
      strideA, stridex, stridey, batch, 0, seed++, 1e-10, &failures);
  // strideA=0：全批共享同一块 A（strided_zero 探针健康）。
  RunStridedOne<float, false>(h, (StridedFn<float>)ProdSym("cublasSgemvStridedBatched"),
                              (StridedFn<float>)OffSym("cublasSgemvStridedBatched"),
                              "strided/S/zeroA", m, n, lda, 0, stridex, stridey, batch, 0, seed++,
                              1e-5, &failures);

  const GemvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 5 || snap.s != 2 || snap.d != 1 || snap.c != 1 || snap.z != 1) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 5/2/1/1/1）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 5：v1 legacy（S/D/C/Z × 'n'/'t' + S × 'N'/'T'；仅产物 vs CPU 参考）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasGemvFamily, V1CpuRef) {
  GemvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int m = 5, n = 8, lda = 6;
  uint64_t seed = 400;
  // 'n'/'t'（小写 —— BLAS 惯例）。
  RunV1One<float, false>(h, (V1Fn<float>)ProdSym("cublasSgemv"), "v1/S/n", 'n', m, n, lda, seed++,
                         1e-5, &failures);
  RunV1One<float, false>(h, (V1Fn<float>)ProdSym("cublasSgemv"), "v1/S/t", 't', m, n, lda, seed++,
                         1e-5, &failures);
  RunV1One<double, false>(h, (V1Fn<double>)ProdSym("cublasDgemv"), "v1/D/n", 'n', m, n, lda,
                          seed++, 1e-10, &failures);
  RunV1One<double, false>(h, (V1Fn<double>)ProdSym("cublasDgemv"), "v1/D/t", 't', m, n, lda,
                          seed++, 1e-10, &failures);
  RunV1One<cuComplex, true>(h, (V1Fn<cuComplex>)ProdSym("cublasCgemv"), "v1/C/n", 'n', m, n, lda,
                            seed++, 1e-5, &failures);
  RunV1One<cuComplex, true>(h, (V1Fn<cuComplex>)ProdSym("cublasCgemv"), "v1/C/t", 't', m, n, lda,
                            seed++, 1e-5, &failures);
  RunV1One<cuDoubleComplex, true>(h, (V1Fn<cuDoubleComplex>)ProdSym("cublasZgemv"), "v1/Z/n", 'n',
                                  m, n, lda, seed++, 1e-10, &failures);
  RunV1One<cuDoubleComplex, true>(h, (V1Fn<cuDoubleComplex>)ProdSym("cublasZgemv"), "v1/Z/t", 't',
                                  m, n, lda, seed++, 1e-10, &failures);
  // 'N'/'T'（大写 —— v1_sN/sT 探针实证官方也工作）。
  RunV1One<float, false>(h, (V1Fn<float>)ProdSym("cublasSgemv"), "v1/S/N", 'N', m, n, lda, seed++,
                         1e-5, &failures);
  RunV1One<float, false>(h, (V1Fn<float>)ProdSym("cublasSgemv"), "v1/S/T", 'T', m, n, lda, seed++,
                         1e-5, &failures);

  // 钩子 Δ：10 case × 2 调用（容差 + 自洽）= 20 local；s=8、d/c/z=4。
  const GemvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 20 || snap.s != 8 || snap.d != 4 || snap.c != 4 || snap.z != 4) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu d=%llu c=%llu z=%llu（期望 20/8/4/4/4）\n",
                 snap.local, snap.s, snap.d, snap.c, snap.z);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 6：alpha/beta 短状态机复刻（S 全矩阵 16 + C 代表 6）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasGemvFamily, StateMachineReplication) {
  GemvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  static const char* kPoison[4] = {"none", "anan", "xnan", "ynan"};
  // S 全矩阵：2×2 × 4 毒化 = 16（⚠ _v2_64 = 本批符号；cublasSgemv_v2 是
  //   SA-0021 的 —— 不走本批钩子）。
  for (int ai = 0; ai < 2; ++ai) {
    for (int bi = 0; bi < 2; ++bi) {
      for (const char* poison : kPoison) {
        char tag[64];
        std::snprintf(tag, sizeof(tag), "sm/S/a%db%d_%s", ai, bi, poison);
        RunSmOne<float, false>(h, (V264Fn<float>)ProdSym("cublasSgemv_v2_64"),
                               (V264Fn<float>)OffSym("cublasSgemv_v2_64"), tag, ai, bi, poison,
                               &failures);
      }
    }
  }
  // C 代表 6：a0b0_none（y:=0 无传播）/a0b0_anan/a0b1_anan（短路）/a1b0_ynan
  //（beta=0 不读 y）/a1b1_anan（全读）/a0b1_ynan（读 y）。
  static const struct { int ai, bi; const char* poison; } kCcases[6] = {
      {0, 0, "none"}, {0, 0, "anan"}, {0, 1, "anan"},
      {1, 0, "ynan"}, {1, 1, "anan"}, {0, 1, "ynan"},
  };
  for (const auto& cc : kCcases) {
    char tag[64];
    std::snprintf(tag, sizeof(tag), "sm/C/a%db%d_%s", cc.ai, cc.bi, cc.poison);
    RunSmOne<cuComplex, true>(h, (V264Fn<cuComplex>)ProdSym("cublasCgemv_v2_64"),
                              (V264Fn<cuComplex>)OffSym("cublasCgemv_v2_64"), tag, cc.ai, cc.bi,
                              cc.poison, &failures);
  }

  // 钩子 Δ：22 次产物调用（官方调用不计数）→ local=22；s=16、c=6。
  const GemvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 22 || snap.s != 16 || snap.c != 6) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu s=%llu c=%llu（期望 22/16/6）\n", snap.local,
                 snap.s, snap.c);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 7：退化路由（全部探针实证官方健康 → 转发 + 计数 + rc 一致）
// ⚠ S 用例走 cublasSgemv_v2_64（本批符号）—— cublasSgemv_v2 是 SA-0021 的
//   （不走本批钩子）。官方 v2_64 退化行为与 v2 一致（deg64_* 探针逐一实证：
//   m0/n0 → rc=0、inc2/transC/trans2 → rc=0、ldaBad → rc=7、nullhandle → rc=1、
//   devmode → rc=0 正确）。batchNeg 用 NULL 数组（官方 rc=7 —— deg_batch_neg；
//   有效数组 + batchCount=-1 官方 rc=13 反常 —— batched_valid_bneg 探针，避开）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasGemvFamily, ForwardDegenerateRouting) {
  GemvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  if (OffSym("cublasSgemv_v2_64") == nullptr) SKIP_TEST("官方 Sgemv_v2_64 缺失");
  hooks.reset();
  int failures = 0;

  // 小缓冲（A 4×4、x/y 16 元素；退化输入官方都不读或读得动）。
  const int64_t m = 3, n = 5, lda = 4;
  std::vector<float> hA((size_t)lda * n + 8, 1.0f), hx(16, 1.0f), hy(16, 0.0f);
  DevBuf ab, xb, ypb, yob;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(xb.Put(hx.data(), hx.size() * 4));
  ASSERT_TRUE(ypb.Put(hy.data(), hy.size() * 4));
  ASSERT_TRUE(yob.Put(hy.data(), hy.size() * 4));
  const float alpha = 1.0f, beta = 0.0f;
  auto S = (V264Fn<float>)ProdSym("cublasSgemv_v2_64");
  auto S_off = (V264Fn<float>)OffSym("cublasSgemv_v2_64");
  auto C = (V2Fn<cuComplex>)ProdSym("cublasCgemv_v2");
  auto C_off = (V2Fn<cuComplex>)OffSym("cublasCgemv_v2");
  auto S_batched = (BatchedFn<float>)ProdSym("cublasSgemvBatched");
  auto S_batched_off = (BatchedFn<float>)OffSym("cublasSgemvBatched");
  ASSERT_TRUE(S != nullptr && S_off != nullptr && C != nullptr && C_off != nullptr);
  ASSERT_TRUE(S_batched != nullptr && S_batched_off != nullptr);
  const cuComplex calpha{1.0f, 0.0f}, cbeta{0.0f, 0.0f};
  DevBuf cab, cxb, cyb;
  ASSERT_TRUE(cab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(cxb.Put(hx.data(), hx.size() * 4));
  ASSERT_TRUE(cyb.Put(hy.data(), hy.size() * 4));
  // batch0 用的「有效」指针数组（1 条目；batchCount=0 → 官方不读 —— 探针实证 rc=0）。
  std::vector<uint64_t> dummy_arr(1, 0);
  DevBuf dummy;
  ASSERT_TRUE(dummy.Put(dummy_arr.data(), dummy_arr.size() * 8));
  const uint64_t* dummy_ptr = reinterpret_cast<const uint64_t*>(dummy.ptr);

  const float* A = reinterpret_cast<const float*>(ab.ptr);
  const float* X = reinterpret_cast<const float*>(xb.ptr);
  float* YP = reinterpret_cast<float*>(ypb.ptr);
  float* YO = reinterpret_cast<float*>(yob.ptr);

  // ① m=0（官方 rc=0 no-op —— deg64_m0）。
  RunRouteCase(hooks, "m0", kGemvRejectShapeNonPositive,
               [&] { return S(h, CUBLAS_OP_N, 0, n, &alpha, A, lda, X, 1, &beta, YP, 1); },
               [&] { return S_off(h, CUBLAS_OP_N, 0, n, &alpha, A, lda, X, 1, &beta, YO, 1); },
               &failures);
  // ② n=0（deg64_n0）。
  RunRouteCase(hooks, "n0", kGemvRejectShapeNonPositive,
               [&] { return S(h, CUBLAS_OP_N, m, 0, &alpha, A, lda, X, 1, &beta, YP, 1); },
               [&] { return S_off(h, CUBLAS_OP_N, m, 0, &alpha, A, lda, X, 1, &beta, YO, 1); },
               &failures);
  // ③ incx=2（官方 rc=0 正确按步长读 —— deg64_inc2）。
  RunRouteCase(hooks, "incx2", kGemvRejectIncNotOne,
               [&] { return S(h, CUBLAS_OP_N, m, n, &alpha, A, lda, X, 2, &beta, YP, 1); },
               [&] { return S_off(h, CUBLAS_OP_N, m, n, &alpha, A, lda, X, 2, &beta, YO, 1); },
               &failures);
  // ④ trans=C（实数；官方按 T 处理 rc=0 —— deg64_transC）。
  RunRouteCase(hooks, "transC_real", kGemvRejectTransUnsupported,
               [&] { return S(h, CUBLAS_OP_C, m, n, &alpha, A, lda, X, 1, &beta, YP, 1); },
               [&] { return S_off(h, CUBLAS_OP_C, m, n, &alpha, A, lda, X, 1, &beta, YO, 1); },
               &failures);
  // ⑤ trans=C（复数；共轭转置 —— 表达不了 → 转发；sem_c_c 探针 rc=0）。
  const cuComplex* CA = reinterpret_cast<const cuComplex*>(cab.ptr);
  const cuComplex* CX = reinterpret_cast<const cuComplex*>(cxb.ptr);
  cuComplex* CY = reinterpret_cast<cuComplex*>(cyb.ptr);
  RunRouteCase(hooks, "transC_cplx", kGemvRejectTransUnsupported,
               [&] { return C(h, CUBLAS_OP_C, (int)m, (int)n, &calpha, CA, (int)lda, CX, 1, &cbeta, CY, 1); },
               [&] { return C_off(h, CUBLAS_OP_C, (int)m, (int)n, &calpha, CA, (int)lda, CX, 1, &cbeta, CY, 1); },
               &failures);
  // ⑥ trans=2（非法枚举；官方不校验按 T —— deg64_trans2；只断言 rc + 计数）。
  RunRouteCase(hooks, "trans2", kGemvRejectTransUnsupported,
               [&] { return S(h, static_cast<cublasOperation_t>(2), m, n, &alpha, A, lda, X, 1,
                              &beta, YP, 1); },
               [&] { return S_off(h, static_cast<cublasOperation_t>(2), m, n, &alpha, A, lda, X, 1,
                                  &beta, YO, 1); },
               &failures);
  // ⑦ lda < m（trans=T；官方 rc=7 —— deg64_ldaBad）。
  RunRouteCase(hooks, "lda_bad", kGemvRejectLeadingDim,
               [&] { return S(h, CUBLAS_OP_T, 4, 3, &alpha, A, 3, X, 1, &beta, YP, 1); },
               [&] { return S_off(h, CUBLAS_OP_T, 4, 3, &alpha, A, 3, X, 1, &beta, YO, 1); },
               &failures);
  // ⑧ batchCount=0 + 有效数组（官方 rc=0 no-op —— batched_valid_b0；准入
  //    batch_count 计数 —— 数组非空，不会先撞 null_pointer）。
  RunRouteCase(hooks, "batch0", kGemvRejectBatchCount,
               [&] {
                 return S_batched(h, CUBLAS_OP_N, (int)m, (int)n, &alpha,
                                  reinterpret_cast<const float* const*>(dummy_ptr), (int)lda,
                                  reinterpret_cast<const float* const*>(dummy_ptr), 1, &beta,
                                  reinterpret_cast<float* const*>(dummy_ptr), 1, 0);
               },
               [&] {
                 return S_batched_off(h, CUBLAS_OP_N, (int)m, (int)n, &alpha,
                                      reinterpret_cast<const float* const*>(dummy_ptr), (int)lda,
                                      reinterpret_cast<const float* const*>(dummy_ptr), 1, &beta,
                                      reinterpret_cast<float* const*>(dummy_ptr), 1, 0);
               },
               &failures);
  // ⑨ batchCount=-1 + NULL 数组（官方 rc=7 —— deg_batch_neg；准入先撞
  //    null_pointer —— 计数归 null_pointer）。
  RunRouteCase(hooks, "batchNeg", kGemvRejectNullPointer,
               [&] { return S_batched(h, CUBLAS_OP_N, (int)m, (int)n, &alpha, nullptr, (int)lda,
                                      nullptr, 1, &beta, nullptr, 1, -1); },
               [&] { return S_batched_off(h, CUBLAS_OP_N, (int)m, (int)n, &alpha, nullptr,
                                          (int)lda, nullptr, 1, &beta, nullptr, 1, -1); },
               &failures);

  // 钩子 Δ：local 不动；null_pointer×1 + trans×3 + shape×2 + inc×1 + lda×1 +
  // batch×1 = 9 拒绝。
  const GemvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu（期望 0 —— 全部转发）\n", snap.local);
  }
  const unsigned long long expect_reject[kGemvReasonCount] = {
      0, 1, 3, 2, 1, 1, 0, 1, 0, 0, 0, 0, 0};
  for (int i = 0; i < kGemvReasonCount; ++i) {
    if (snap.reject[static_cast<size_t>(i)] != expect_reject[i]) {
      ++failures;
      std::fprintf(stderr, "    [hooks] reject[%s]=%llu（期望 %llu）\n",
                   opencuda::cublas::GemvRejectReasonName(i), snap.reject[static_cast<size_t>(i)],
                   expect_reject[i]);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 8：NULL handle（官方 rc=1 不崩 —— deg64_nullhandle；SA-0021 先例）
// ⚠ 走 cublasSgemv_v2_64（本批符号）。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasGemvFamily, NullHandleForward) {
  GemvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  if (OffSym("cublasSgemv_v2_64") == nullptr) SKIP_TEST("官方 Sgemv_v2_64 缺失");
  hooks.reset();
  int failures = 0;

  const int64_t m = 3, n = 5, lda = 4;
  std::vector<float> hA((size_t)lda * n + 8, 1.0f), hx(n, 1.0f), hy(m, 0.0f);
  DevBuf ab, xb, ypb;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(xb.Put(hx.data(), hx.size() * 4));
  ASSERT_TRUE(ypb.Put(hy.data(), hy.size() * 4));
  const float alpha = 1.0f, beta = 0.0f;
  auto S = (V264Fn<float>)ProdSym("cublasSgemv_v2_64");
  auto S_off = (V264Fn<float>)OffSym("cublasSgemv_v2_64");
  ASSERT_TRUE(S != nullptr && S_off != nullptr);

  RunRouteCase(
      hooks, "null_handle", kGemvRejectNullHandle,
      [&] {
        return S(nullptr, CUBLAS_OP_N, m, n, &alpha,
                 reinterpret_cast<const float*>(ab.ptr), lda,
                 reinterpret_cast<const float*>(xb.ptr), 1, &beta,
                 reinterpret_cast<float*>(ypb.ptr), 1);
      },
      [&] {
        return S_off(nullptr, CUBLAS_OP_N, m, n, &alpha,
                     reinterpret_cast<const float*>(ab.ptr), lda,
                     reinterpret_cast<const float*>(xb.ptr), 1, &beta,
                     reinterpret_cast<float*>(ypb.ptr), 1);
      },
      &failures);
  const GemvSnapshot snap = SnapshotHooks(hooks);
  if (snap.reject[kGemvRejectNullHandle] != 1 || snap.local != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] null_handle=%llu local=%llu（期望 1/0）\n",
                 snap.reject[kGemvRejectNullHandle], snap.local);
  }
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 9：DEVICE 指针模式（设备标量缓冲 —— SA-0117 坑#2）→ 转发 + 恢复 HOST
// ⚠ 走 cublasSgemv_v2_64（本批符号）；官方 DEVICE 模式工作正确
//   （deg64_devmode 探针 rc=0 + y 正确）→ d3 政策转发。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasGemvFamily, DeviceModeForward) {
  GemvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  if (OffSym("cublasSgemv_v2_64") == nullptr) SKIP_TEST("官方 Sgemv_v2_64 缺失");
  hooks.reset();
  int failures = 0;

  const int64_t m = 3, n = 5, lda = 4;
  std::vector<float> hA((size_t)lda * n + 8, 0.0f);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) hA[(size_t)j * lda + i] = (float)(j * m + i + 1);
  std::vector<float> hx(n, 1.0f), hy0(m, 7.0f);
  std::vector<float> href = hy0;
  RefOps<float, false>::Ref((int)m, (int)n, hA.data(), (int)lda, 0, hx.data(), 2.0f, href.data(),
                            3.0f);
  DevBuf ab, xb, ypb, yob, al, be;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(xb.Put(hx.data(), hx.size() * 4));
  ASSERT_TRUE(ypb.Put(hy0.data(), hy0.size() * 4));
  ASSERT_TRUE(yob.Put(hy0.data(), hy0.size() * 4));
  // ⚠ DEVICE 模式标量**必须设备缓冲**（host stack 污染同进程后续 create ——
  //   SA-0117 坑#2）。
  std::vector<float> halpha(1, 2.0f), hbeta(1, 3.0f);
  ASSERT_TRUE(al.Put(halpha.data(), 4));
  ASSERT_TRUE(be.Put(hbeta.data(), 4));
  auto S = (V264Fn<float>)ProdSym("cublasSgemv_v2_64");
  auto S_off = (V264Fn<float>)OffSym("cublasSgemv_v2_64");
  ASSERT_TRUE(S != nullptr && S_off != nullptr);
  const float* AD = reinterpret_cast<const float*>(ab.ptr);
  const float* XD = reinterpret_cast<const float*>(xb.ptr);
  const float* aD = reinterpret_cast<const float*>(al.ptr);
  const float* bD = reinterpret_cast<const float*>(be.ptr);
  float* YP = reinterpret_cast<float*>(ypb.ptr);
  float* YO = reinterpret_cast<float*>(yob.ptr);

  ASSERT_EQ(OffSetPointerMode()(h, CUBLAS_POINTER_MODE_DEVICE), CUBLAS_STATUS_SUCCESS);
  const GemvSnapshot before = SnapshotHooks(hooks);
  const cublasStatus_t rc_p = S(h, CUBLAS_OP_N, m, n, aD, AD, lda, XD, 1, bD, YP, 1);
  SyncDefault();
  const cublasStatus_t rc_o = S_off(h, CUBLAS_OP_N, m, n, aD, AD, lda, XD, 1, bD, YO, 1);
  SyncDefault();
  ASSERT_EQ(OffSetPointerMode()(h, CUBLAS_POINTER_MODE_HOST), CUBLAS_STATUS_SUCCESS);

  if (rc_p != rc_o || rc_p != CUBLAS_STATUS_SUCCESS) {
    ++failures;
    std::fprintf(stderr, "    [devmode] rc 产物=%d 官方=%d（期望都 0 —— deg64_devmode）\n",
                 (int)rc_p, (int)rc_o);
  }
  const GemvSnapshot after = SnapshotHooks(hooks);
  if (after.reject[kGemvRejectDeviceMode] - before.reject[kGemvRejectDeviceMode] != 1 ||
      after.local != before.local) {
    ++failures;
    std::fprintf(stderr, "    [devmode] device_mode Δ=%llu local Δ=%llu（期望 1/0）\n",
                 after.reject[kGemvRejectDeviceMode] - before.reject[kGemvRejectDeviceMode],
                 after.local - before.local);
  }
  // 恢复 HOST 后 sanity：local 路径恢复（⚠ 重传 y0 —— in-place 语义下旧 y 会
  //   经 beta 混入；自清理验证）。⚠ got 宽度 = ypb 分配宽度（Get 拒绝超量）。
  ASSERT_TRUE(ypb.Upload(hy0.data(), hy0.size() * 4));
  const float alpha = 2.0f, beta = 3.0f;
  const cublasStatus_t rc_s = S(h, CUBLAS_OP_N, m, n, &alpha, AD, lda, XD, 1, &beta, YP, 1);
  SyncDefault();
  std::vector<float> got(m, -1.0f);
  ypb.Get(got.data(), got.size() * 4);
  const double e = RefOps<float, false>::RelErr(Slice(got, (int)m), href);
  if (rc_s != CUBLAS_STATUS_SUCCESS || !(e <= 1e-5)) {
    ++failures;
    std::fprintf(stderr, "    [devmode sanity] rc=%d e=%.3e\n", (int)rc_s, e);
  }
  const GemvSnapshot final_snap = SnapshotHooks(hooks);
  if (final_snap.local != before.local + 1) {
    ++failures;
    std::fprintf(stderr, "    [devmode sanity] local 没动\n");
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 10：binding（27 符号 STB_GLOBAL + defined；Sgemv_v2 未变）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasGemvFamily, BindingAll27AreGlobal) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  const std::string path = ProductPath();
  static const char* const kNames[28] = {
      // v1 base（4）。
      "cublasSgemv", "cublasDgemv", "cublasCgemv", "cublasZgemv",
      // _v2（D/C/Z = 本批 3；S = SA-0021 验证「未变」）。
      "cublasSgemv_v2", "cublasDgemv_v2", "cublasCgemv_v2", "cublasZgemv_v2",
      // _v2_64（4）。
      "cublasSgemv_v2_64", "cublasDgemv_v2_64", "cublasCgemv_v2_64", "cublasZgemv_v2_64",
      // Batched（4）。
      "cublasSgemvBatched", "cublasDgemvBatched", "cublasCgemvBatched", "cublasZgemvBatched",
      // Batched_64（4）。
      "cublasSgemvBatched_64", "cublasDgemvBatched_64", "cublasCgemvBatched_64",
      "cublasZgemvBatched_64",
      // StridedBatched（4）。
      "cublasSgemvStridedBatched", "cublasDgemvStridedBatched", "cublasCgemvStridedBatched",
      "cublasZgemvStridedBatched",
      // StridedBatched_64（4）。
      "cublasSgemvStridedBatched_64", "cublasDgemvStridedBatched_64",
      "cublasCgemvStridedBatched_64", "cublasZgemvStridedBatched_64",
  };
  int global_defined = 0;
  for (const char* name : kNames) {
    const auto info = QueryDynamicSymbol(path, name);
    if (info.binding == SymbolBinding::kGlobal && info.defined) ++global_defined;
  }
  EXPECT_EQ(global_defined, 28);  // 27 本批 + Sgemv_v2（SA-0021，未变）
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 11：reset 全清零
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasGemvFamily, ResetZeroesAllCounters) {
  GemvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  // 制造计数：1 次 local（S _v2_64 = 本批符号合法调用）+ 1 次拒绝（m=0）。
  const int64_t m = 3, n = 5, lda = 4;
  std::vector<float> hA((size_t)lda * n + 8, 1.0f), hx(n, 1.0f), hy(m, 0.0f);
  DevBuf ab, xb, yb;
  ASSERT_TRUE(ab.Put(hA.data(), hA.size() * 4));
  ASSERT_TRUE(xb.Put(hx.data(), hx.size() * 4));
  ASSERT_TRUE(yb.Put(hy.data(), hy.size() * 4));
  const float alpha = 1.0f, beta = 0.0f;
  auto S = (V264Fn<float>)ProdSym("cublasSgemv_v2_64");
  ASSERT_TRUE(S != nullptr);
  S(h, CUBLAS_OP_N, m, n, &alpha, reinterpret_cast<const float*>(ab.ptr), lda,
    reinterpret_cast<const float*>(xb.ptr), 1, &beta, reinterpret_cast<float*>(yb.ptr), 1);
  SyncDefault();
  S(h, CUBLAS_OP_N, 0, n, &alpha, reinterpret_cast<const float*>(ab.ptr), lda,
    reinterpret_cast<const float*>(xb.ptr), 1, &beta, reinterpret_cast<float*>(yb.ptr), 1);
  SyncDefault();
  GemvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 1 || snap.s != 1 || snap.reject[kGemvRejectShapeNonPositive] != 1) {
    ++failures;
    std::fprintf(stderr, "    [reset 前] local=%llu s=%llu shape=%llu（期望 1/1/1）\n", snap.local,
                 snap.s, snap.reject[kGemvRejectShapeNonPositive]);
  }

  hooks.reset();
  snap = SnapshotHooks(hooks);
  bool all_zero = (snap.local == 0 && snap.s == 0 && snap.d == 0 && snap.c == 0 && snap.z == 0);
  for (int i = 0; i < kGemvReasonCount; ++i) {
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
// 用例 12：枚举契约（13 条名字 + 顺序钉死；越界防御）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasGemvFamily, ReasonEnumLayoutIsStable) {
  GemvHooks hooks;
  std::string err;
  if (!ResolveGemvHooks(&hooks, &err)) SKIP_TEST(err);
  static const char* const kExpect[kGemvReasonCount] = {
      "null_handle",      "null_pointer",     "trans_unsupported", "shape_nonpositive",
      "inc_not_one",      "leading_dim",      "dim_too_large",     "batch_count",
      "stride",           "device_mode",      "stream",            "device_array",
      "driver_launch",
  };
  int failures = 0;
  for (int i = 0; i < kGemvReasonCount; ++i) {
    if (std::strcmp(opencuda::cublas::GemvRejectReasonName(i), kExpect[i]) != 0) {
      ++failures;
      std::fprintf(stderr, "    [enum] #%d = %s（期望 %s）\n", i,
                   opencuda::cublas::GemvRejectReasonName(i), kExpect[i]);
    }
  }
  // 越界防御：reject_count(-1) / reject_count(count) == 0。
  if (hooks.reject(-1) != 0 || hooks.reject(kGemvReasonCount) != 0) {
    ++failures;
    std::fprintf(stderr, "    [enum] 越界计数非 0\n");
  }
  EXPECT_EQ(failures, 0);
}