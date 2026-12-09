// OpenCuda · 单元测试 · axpy/scal 家族的路由矩阵与逐位差分（SA-0112）
//
// 任务：T-cublas-axpy-scal-family · SA-0112（类 (iii) 首批真内核）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分）────────────────────────────
//   SA-0112 给 (S|D|C|Z)(axpy|scal) 及 _v2/_v2_64/v1/Ex 变体（34 个）加强定义：
//   本地路径 = 元素级小内核（四数值域 × 两种 alpha 投递），其余转发官方。
//
//   → 逐位差分（红线 A 核心断言：产物与官方**独立缓冲同输入**，读回 memcmp）：
//     1. HOST 指针模式（默认）：10 op × n∈{1,17,1024} × inc∈{1,2,-1} × alpha∈{1.5,-1,0}。
//     2. DEVICE 指针模式：代表 op（alpha 设备指针）。
//     3. _v2_64 变体：代表 op。
//     4. Ex 同构：与官方 Ex 逐位一致；Ex 混合：转发（rc=15，无 local 计数）。
//   → v1 legacy（官方 v1 毒化共享进程堆 —— SA-0111 坑#2）：**不调官方 v1**，
//     用 **CPU 参照**（host 按探针钉死的结构算期望值）对照产物 v1。
//   → 路由（转发 + 拒绝计数）：NULL handle（rc=1）/ n=0 / inc=0（官方实测安全才进测；
//     NULL 指针 / NULL alpha 毒化 → 探针记录，**不进共享套件**，§9.2.1#3）。
//   → 计数行为：reset 全清零；枚举契约（9 原因名字 + 顺序钉死）。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 3 条：官方会崩/毒化的路径（NULL 指针 / NULL alpha / 官方 v1）不进用例；
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁（第 2 条自清理）；
//   * 逐位对照 = 官方与产物独立缓冲同输入读回 memcmp。

#include <cublas_api.h>
#include <cuda.h>

#include <dlfcn.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "common/common_path.h"
#include "cublaslt/cublas_test_support.h"
#include "kernels/cuda_driver_test_support.h"
#include "libcudart/cublas/cublas_axpy_scal_stats.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::kCublasSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::cublas_test::OpenRenamedCopy;
using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;
constexpr int kReasonCount = opencuda::cublas::kAxpyScalRejectReasonCount;

// ── op 枚举（10 个 (op,type) 组合）+ 元数据 ───────────────────────────────────
enum ASOp {
  kSaxpy = 0, kDaxpy, kCaxpy, kZaxpy,
  kSscal, kDscal, kCscal, kCsscal, kZscal, kZdscal,
  kOpCount
};
struct OpMeta {
  bool is_double;    // 基类型 T：false=float, true=double
  bool cpx_x;        // x/y 是复数
  bool cpx_alpha;    // alpha 是复数（否则实数）
  bool is_axpy;
};
constexpr OpMeta kMeta[kOpCount] = {
    {false, false, false, true},   // Saxpy
    {true, false, false, true},    // Daxpy
    {false, true, true, true},     // Caxpy
    {true, true, true, true},      // Zaxpy
    {false, false, false, false},  // Sscal
    {true, false, false, false},   // Dscal
    {false, true, true, false},    // Cscal
    {false, true, false, false},   // Csscal（float alpha × cuComplex）
    {true, true, true, false},     // Zscal
    {true, true, false, false},    // Zdscal（double alpha × cuDoubleComplex）
};
size_t AlphaBytes(int op) { return (kMeta[op].cpx_alpha ? 2 : 1) * (kMeta[op].is_double ? 8 : 4); }
size_t ElemBytes(int op) { return (kMeta[op].cpx_x ? 2 : 1) * (kMeta[op].is_double ? 8 : 4); }
const char* AsaSymbolName(int op, int variant) {
  static const char* kV2[kOpCount] = {
      "cublasSaxpy_v2", "cublasDaxpy_v2", "cublasCaxpy_v2", "cublasZaxpy_v2",
      "cublasSscal_v2", "cublasDscal_v2", "cublasCscal_v2", "cublasCsscal_v2",
      "cublasZscal_v2", "cublasZdscal_v2"};
  static const char* kV64[kOpCount] = {
      "cublasSaxpy_v2_64", "cublasDaxpy_v2_64", "cublasCaxpy_v2_64", "cublasZaxpy_v2_64",
      "cublasSscal_v2_64", "cublasDscal_v2_64", "cublasCscal_v2_64", "cublasCsscal_v2_64",
      "cublasZscal_v2_64", "cublasZdscal_v2_64"};
  static const char* kV1[kOpCount] = {
      "cublasSaxpy", "cublasDaxpy", "cublasCaxpy", "cublasZaxpy",
      "cublasSscal", "cublasDscal", "cublasCscal", "cublasCsscal",
      "cublasZscal", "cublasZdscal"};
  if (variant == 1) return kV64[op];
  if (variant == 2) return kV1[op];
  return kV2[op];
}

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
void* ProductHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    const std::string dir = ExecutableDir();
    if (!dir.empty()) {
      const std::string path = dir + "/libcublas.so.13";
      if (opencuda::common::FileExists(path)) handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
  }
  return handle;
}
void* ProdSym(const char* name) { void* h = ProductHandle(); return h ? dlsym(h, name) : nullptr; }
void* OffSym(const char* name) {
  void* h = OpenRenamedCopy(kCublasSoname);
  return h ? dlsym(h, name) : nullptr;
}
void* RawSym(const char* name, bool is_prod) { return is_prod ? ProdSym(name) : OffSym(name); }

// ── handle 管理 + 指针模式 ────────────────────────────────────────────────────
using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);
using SetPointerModeFn = decltype(&::cublasSetPointerMode_v2);
CreateFn OffCreate() { return OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2"); }
DestroyFn OffDestroy() { return OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2"); }
SetPointerModeFn OffSetPointerMode() {
  return OfficialSymbol<SetPointerModeFn>(kCublasSoname, "cublasSetPointerMode_v2");
}

// ── 钩子 + 快照 ───────────────────────────────────────────────────────────────
using RejectCountFn = unsigned long long (*)(int);
using TotalLocalFn = unsigned long long (*)(void);
using AxpyLocalFn = unsigned long long (*)(void);
using ScalLocalFn = unsigned long long (*)(void);
using ResetStatsFn = void (*)(void);
RejectCountFn HookRejectCount() { return (RejectCountFn)ProdSym("opencuda_cublas_axpy_scal_reject_count"); }
TotalLocalFn HookTotalLocal() { return (TotalLocalFn)ProdSym("opencuda_cublas_axpy_scal_admit_local_count"); }
AxpyLocalFn HookAxpyLocal() { return (AxpyLocalFn)ProdSym("opencuda_cublas_axpy_local_count"); }
ScalLocalFn HookScalLocal() { return (ScalLocalFn)ProdSym("opencuda_cublas_scal_local_count"); }
ResetStatsFn HookReset() { return (ResetStatsFn)ProdSym("opencuda_cublas_axpy_scal_admit_reset_stats"); }

struct Snapshot {
  unsigned long long reject[kReasonCount] = {};
  unsigned long long local = 0, axpy_local = 0, scal_local = 0;
};
struct Hooks {
  RejectCountFn reject_count = nullptr;
  TotalLocalFn total_local = nullptr;
  AxpyLocalFn axpy_local = nullptr;
  ScalLocalFn scal_local = nullptr;
};
bool ResolveHooks(Hooks* h, std::string* err) {
  h->reject_count = HookRejectCount();
  h->total_local = HookTotalLocal();
  h->axpy_local = HookAxpyLocal();
  h->scal_local = HookScalLocal();
  if (!h->reject_count || !h->total_local || !h->axpy_local || !h->scal_local) {
    *err = "产物里缺少 axpy/scal 强定义或 opencuda_cublas_axpy_scal_* 钩子";
    return false;
  }
  return true;
}
Snapshot TakeSnapshot(const Hooks& h) {
  Snapshot s;
  for (int r = 0; r < kReasonCount; ++r) s.reject[r] = h.reject_count(r);
  s.local = h.total_local();
  s.axpy_local = h.axpy_local();
  s.scal_local = h.scal_local();
  return s;
}
bool GpuPrerequisites(Hooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveHooks(h, err);
}

// ── 全尾数熵有限值生成（FMA/mul+add 可判别；避 NaN/Inf/denormal）──────────────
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
// 填 alpha / x / y 字节缓冲（全尾数熵有限值）。alpha_val 为实数 alpha 值（复数 alpha 取 im=-val）。
void FillInputs(int op, long long n, double alpha_val, std::vector<uint8_t>* alpha,
                std::vector<uint8_t>* x, std::vector<uint8_t>* y) {
  const bool is_d = kMeta[op].is_double;
  alpha->assign(AlphaBytes(op), 0);
  x->assign((size_t)(n > 0 ? n : 0) * ElemBytes(op), 0);
  y->assign((size_t)(n > 0 ? n : 0) * ElemBytes(op), 0);
  if (is_d) {
    double a = alpha_val;
    std::memcpy(alpha->data(), &a, 8);
    if (kMeta[op].cpx_alpha) { double im = -alpha_val; std::memcpy(alpha->data() + 8, &im, 8); }
  } else {
    float a = (float)alpha_val;
    std::memcpy(alpha->data(), &a, 4);
    if (kMeta[op].cpx_alpha) { float im = (float)-alpha_val; std::memcpy(alpha->data() + 4, &im, 4); }
  }
  const int comps = kMeta[op].cpx_x ? 2 : 1;
  for (long long i = 0; i < n; ++i) {
    for (int c = 0; c < comps; ++c) {
      if (is_d) {
        const double vx = GenF64((uint64_t)(i * 2654435761u + c * 40503u + 11u) * 2654435761ull + c);
        const double vy = GenF64((uint64_t)(i * 2246822519u + c * 97u + 7u) * 2246822519ull + c + 99);
        std::memcpy(x->data() + ((size_t)i * comps + c) * 8, &vx, 8);
        std::memcpy(y->data() + ((size_t)i * comps + c) * 8, &vy, 8);
      } else {
        const float vx = GenF32((uint32_t)(i * 2654435761u + c * 40503u + 11u));
        const float vy = GenF32((uint32_t)(i * 2246822519u + c * 97u + 7u));
        std::memcpy(x->data() + ((size_t)i * comps + c) * 4, &vx, 4);
        std::memcpy(y->data() + ((size_t)i * comps + c) * 4, &vy, 4);
      }
    }
  }
}

// ── v2 / v2_64 分派调用（官方 / 产物同签名；显式 typedef，dlsym 模式无跨函数指针转换）──
// variant: 0=_v2(int), 1=_v2_64(int64)。alpha_ptr 已按指针模式备好（主机或设备）。
int CallAsa(int op, int variant, bool is_prod, cublasHandle_t h, const void* alpha, const void* x,
            void* y, long long n, long long incx, long long incy) {
  void* fn = RawSym(AsaSymbolName(op, variant), is_prod);
  if (fn == nullptr) return -999;
  const bool axpy = kMeta[op].is_axpy;
  const bool is_d = kMeta[op].is_double;
  const bool cpx = kMeta[op].cpx_x;
  const bool cpx_a = kMeta[op].cpx_alpha;
  // 指针类型按 op 选（alpha 可能与 x 异型：Csscal float×cfloat、Zdscal double×cdouble）。
  if (variant == 0) {  // int n/inc
    if (axpy) {
      if (!is_d && !cpx) {  // Saxpy
        using F = cublasStatus_t (*)(cublasHandle_t, int, const float*, const float*, int, float*, int);
        return (int)((F)fn)(h, (int)n, (const float*)alpha, (const float*)x, (int)incx, (float*)y, (int)incy);
      }
      if (is_d && !cpx) {  // Daxpy
        using F = cublasStatus_t (*)(cublasHandle_t, int, const double*, const double*, int, double*, int);
        return (int)((F)fn)(h, (int)n, (const double*)alpha, (const double*)x, (int)incx, (double*)y, (int)incy);
      }
      if (!is_d && cpx && cpx_a) {  // Caxpy
        using F = cublasStatus_t (*)(cublasHandle_t, int, const cuComplex*, const cuComplex*, int, cuComplex*, int);
        return (int)((F)fn)(h, (int)n, (const cuComplex*)alpha, (const cuComplex*)x, (int)incx, (cuComplex*)y, (int)incy);
      }
      // Zaxpy
      using F = cublasStatus_t (*)(cublasHandle_t, int, const cuDoubleComplex*, const cuDoubleComplex*, int, cuDoubleComplex*, int);
      return (int)((F)fn)(h, (int)n, (const cuDoubleComplex*)alpha, (const cuDoubleComplex*)x, (int)incx, (cuDoubleComplex*)y, (int)incy);
    }
    // scal
    if (!is_d && !cpx) {  // Sscal
      using F = cublasStatus_t (*)(cublasHandle_t, int, const float*, float*, int);
      return (int)((F)fn)(h, (int)n, (const float*)alpha, (float*)x, (int)incx);
    }
    if (is_d && !cpx) {  // Dscal
      using F = cublasStatus_t (*)(cublasHandle_t, int, const double*, double*, int);
      return (int)((F)fn)(h, (int)n, (const double*)alpha, (double*)x, (int)incx);
    }
    if (!is_d && cpx && cpx_a) {  // Cscal
      using F = cublasStatus_t (*)(cublasHandle_t, int, const cuComplex*, cuComplex*, int);
      return (int)((F)fn)(h, (int)n, (const cuComplex*)alpha, (cuComplex*)x, (int)incx);
    }
    if (!is_d && cpx && !cpx_a) {  // Csscal
      using F = cublasStatus_t (*)(cublasHandle_t, int, const float*, cuComplex*, int);
      return (int)((F)fn)(h, (int)n, (const float*)alpha, (cuComplex*)x, (int)incx);
    }
    if (is_d && cpx && cpx_a) {  // Zscal
      using F = cublasStatus_t (*)(cublasHandle_t, int, const cuDoubleComplex*, cuDoubleComplex*, int);
      return (int)((F)fn)(h, (int)n, (const cuDoubleComplex*)alpha, (cuDoubleComplex*)x, (int)incx);
    }
    // Zdscal
    using F = cublasStatus_t (*)(cublasHandle_t, int, const double*, cuDoubleComplex*, int);
    return (int)((F)fn)(h, (int)n, (const double*)alpha, (cuDoubleComplex*)x, (int)incx);
  }
  // variant == 1：int64 n/inc（签名同型，仅整型宽度不同）。
  if (axpy) {
    if (!is_d && !cpx) {
      using F = cublasStatus_t (*)(cublasHandle_t, int64_t, const float*, const float*, int64_t, float*, int64_t);
      return (int)((F)fn)(h, n, (const float*)alpha, (const float*)x, incx, (float*)y, incy);
    }
    if (is_d && !cpx) {
      using F = cublasStatus_t (*)(cublasHandle_t, int64_t, const double*, const double*, int64_t, double*, int64_t);
      return (int)((F)fn)(h, n, (const double*)alpha, (const double*)x, incx, (double*)y, incy);
    }
    if (!is_d && cpx && cpx_a) {
      using F = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuComplex*, const cuComplex*, int64_t, cuComplex*, int64_t);
      return (int)((F)fn)(h, n, (const cuComplex*)alpha, (const cuComplex*)x, incx, (cuComplex*)y, incy);
    }
    using F = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuDoubleComplex*, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
    return (int)((F)fn)(h, n, (const cuDoubleComplex*)alpha, (const cuDoubleComplex*)x, incx, (cuDoubleComplex*)y, incy);
  }
  if (!is_d && !cpx) {
    using F = cublasStatus_t (*)(cublasHandle_t, int64_t, const float*, float*, int64_t);
    return (int)((F)fn)(h, n, (const float*)alpha, (float*)x, incx);
  }
  if (is_d && !cpx) {
    using F = cublasStatus_t (*)(cublasHandle_t, int64_t, const double*, double*, int64_t);
    return (int)((F)fn)(h, n, (const double*)alpha, (double*)x, incx);
  }
  if (!is_d && cpx && cpx_a) {
    using F = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuComplex*, cuComplex*, int64_t);
    return (int)((F)fn)(h, n, (const cuComplex*)alpha, (cuComplex*)x, incx);
  }
  if (!is_d && cpx && !cpx_a) {
    using F = cublasStatus_t (*)(cublasHandle_t, int64_t, const float*, cuComplex*, int64_t);
    return (int)((F)fn)(h, n, (const float*)alpha, (cuComplex*)x, incx);
  }
  if (is_d && cpx && cpx_a) {
    using F = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuDoubleComplex*, cuDoubleComplex*, int64_t);
    return (int)((F)fn)(h, n, (const cuDoubleComplex*)alpha, (cuDoubleComplex*)x, incx);
  }
  using F = cublasStatus_t (*)(cublasHandle_t, int64_t, const double*, cuDoubleComplex*, int64_t);
  return (int)((F)fn)(h, n, (const double*)alpha, (cuDoubleComplex*)x, incx);
}

// ── v1 产物分派（alpha 传值；官方 v1 毒化 → 只调产物）──────────────────────────
void CallAsaV1Prod(int op, double alpha_val, const void* x, void* y, long long n, long long incx,
                   long long incy) {
  const bool axpy = kMeta[op].is_axpy;
  const bool is_d = kMeta[op].is_double;
  const bool cpx = kMeta[op].cpx_x;
  const bool cpx_a = kMeta[op].cpx_alpha;
  void* fn = ProdSym(AsaSymbolName(op, 2));
  if (fn == nullptr) return;
  if (axpy) {
    if (!is_d && !cpx) {
      using F = void (*)(int, float, const float*, int, float*, int);
      ((F)fn)((int)n, (float)alpha_val, (const float*)x, (int)incx, (float*)y, (int)incy);
    } else if (is_d && !cpx) {
      using F = void (*)(int, double, const double*, int, double*, int);
      ((F)fn)((int)n, alpha_val, (const double*)x, (int)incx, (double*)y, (int)incy);
    } else if (!is_d && cpx) {
      cuComplex a{}; a.x = (float)alpha_val; a.y = cpx_a ? (float)-alpha_val : 0.0f;
      using F = void (*)(int, cuComplex, const cuComplex*, int, cuComplex*, int);
      ((F)fn)((int)n, a, (const cuComplex*)x, (int)incx, (cuComplex*)y, (int)incy);
    } else {
      cuDoubleComplex a{}; a.x = alpha_val; a.y = cpx_a ? -alpha_val : 0.0;
      using F = void (*)(int, cuDoubleComplex, const cuDoubleComplex*, int, cuDoubleComplex*, int);
      ((F)fn)((int)n, a, (const cuDoubleComplex*)x, (int)incx, (cuDoubleComplex*)y, (int)incy);
    }
    return;
  }
  // scal v1
  if (!is_d && !cpx) {
    using F = void (*)(int, float, float*, int);
    ((F)fn)((int)n, (float)alpha_val, (float*)x, (int)incx);
  } else if (is_d && !cpx) {
    using F = void (*)(int, double, double*, int);
    ((F)fn)((int)n, alpha_val, (double*)x, (int)incx);
  } else if (!is_d && cpx && cpx_a) {
    cuComplex a{}; a.x = (float)alpha_val; a.y = (float)-alpha_val;
    using F = void (*)(int, cuComplex, cuComplex*, int);
    ((F)fn)((int)n, a, (cuComplex*)x, (int)incx);
  } else if (!is_d && cpx && !cpx_a) {
    using F = void (*)(int, float, cuComplex*, int);
    ((F)fn)((int)n, (float)alpha_val, (cuComplex*)x, (int)incx);
  } else if (is_d && cpx && cpx_a) {
    cuDoubleComplex a{}; a.x = alpha_val; a.y = -alpha_val;
    using F = void (*)(int, cuDoubleComplex, cuDoubleComplex*, int);
    ((F)fn)((int)n, a, (cuDoubleComplex*)x, (int)incx);
  } else {
    using F = void (*)(int, double, cuDoubleComplex*, int);
    ((F)fn)((int)n, alpha_val, (cuDoubleComplex*)x, (int)incx);
  }
}

// ── CPU 参照（host 按探针钉死的结构算期望；用于 v1）────────────────────────────
// out = 整个 span 的期望结果：先把对应输入（axpy→y，scal→x）拷进 out（gap 槽位保持
// 输入原样——产物只改被触及的槽位），再对每个 i 算出触及槽位的期望值覆写。
// x/y 都是 span 大小的输入缓冲；out 是 span 大小。
template <typename T>
void CpuRefCompute(int op, const uint8_t* alpha, const uint8_t* x, const uint8_t* y, long long n,
                   long long incx, long long incy, long long span, std::vector<uint8_t>* out) {
  const OpMeta& m = kMeta[op];
  const int comps = m.cpx_x ? 2 : 1;
  const size_t ssize = sizeof(T);
  const size_t eb = (size_t)comps * ssize;
  out->assign((size_t)span * eb, 0);
  if (m.is_axpy) std::memcpy(out->data(), y, (size_t)span * eb);
  else std::memcpy(out->data(), x, (size_t)span * eb);
  T ar, ai;
  if (m.is_double) {
    std::memcpy(&ar, alpha, 8);
    ai = 0;
    if (m.cpx_alpha) std::memcpy(&ai, alpha + 8, 8);
  } else {
    std::memcpy(&ar, alpha, 4);
    ai = 0;
    if (m.cpx_alpha) std::memcpy(&ai, alpha + 4, 4);
  }
  auto slot = [&](long long i, long long inc) -> long long {
    return inc > 0 ? i * inc : (n - 1 - i) * (-inc);
  };
  auto getx = [&](long long s, int c) -> T { T v; std::memcpy(&v, x + ((size_t)s * comps + c) * ssize, ssize); return v; };
  auto gety = [&](long long s, int c) -> T { T v; std::memcpy(&v, y + ((size_t)s * comps + c) * ssize, ssize); return v; };
  auto setout = [&](long long s, int c, T v) { std::memcpy(out->data() + ((size_t)s * comps + c) * ssize, &v, ssize); };
  const bool axpy_zero = m.is_axpy && (ar == (T)0) && (!m.cpx_alpha || ai == (T)0);
  // 官方 quirk：scal 负步长 = no-op（产物内核已复刻）→ 期望 = 输入拷贝。
  // out 已是 x 的拷贝（scal 读回 x）→ 跳过计算即得正确期望。
  if (!m.is_axpy && incx < 0) {
    return;
  }
  for (long long i = 0; i < n; ++i) {
    const long long sx = slot(i, incx);
    const long long sy = m.is_axpy ? slot(i, incy) : sx;
    if (m.is_axpy) {
      if (axpy_zero) {
        // alpha==0 短路：y 不变（out 已是 y 的拷贝，gap 与触及槽位都保持 y 原样）。
        continue;
      }
      if (!m.cpx_x) {
        setout(sy, 0, std::fma(ar, getx(sx, 0), gety(sy, 0)));
      } else {
        const T xr = getx(sx, 0), xi = getx(sx, 1), yr = gety(sy, 0), yi = gety(sy, 1);
        setout(sy, 0, std::fma(-ai, xi, std::fma(ar, xr, yr)));
        setout(sy, 1, std::fma(ai, xr, std::fma(ar, xi, yi)));
      }
    } else {
      if (!m.cpx_x) {
        setout(sx, 0, ar * getx(sx, 0));
      } else if (!m.cpx_alpha) {
        // Csscal/Zdscal：官方 = 复数 scal（alpha 提升为 alpha+0i）→
        //   实 = fma(ar, re, -(0*im))、虚 = fma(ar, im, 0*re)（alpha=0 给符号零；
        //   alpha≠0 且 re/im 非零 == alpha*re / alpha*im）。probe_alpha0 全符号组合实证。
        setout(sx, 0, std::fma(ar, getx(sx, 0), -((T)0 * getx(sx, 1))));
        setout(sx, 1, std::fma(ar, getx(sx, 1), (T)0 * getx(sx, 0)));
      } else {
        const T xr = getx(sx, 0), xi = getx(sx, 1);
        setout(sx, 0, std::fma(ar, xr, -(ai * xi)));
        setout(sx, 1, std::fma(ar, xi, ai * xr));
      }
    }
  }
}

// ── 逐位差分用例（官方 vs 产物，独立缓冲，HOST/DEVICE 指针模式）────────────────
struct BitwiseOutcome {
  bool ready = false;
  std::string skip_reason;
  int official_rc = 0, product_rc = 0;
  Snapshot before, after;
  bool bitwise = false;
  std::string diff_detail;
};

BitwiseOutcome RunBitwise(const Hooks& h, int op, int variant, bool device_alpha, long long n,
                          long long incx, long long incy, double alpha_val) {
  BitwiseOutcome out;
  const DriverApi& api = GetDriver();
  if (!api.ok) { out.skip_reason = "CUDA 驱动不可用"; return out; }
  const size_t ab = AlphaBytes(op), eb = ElemBytes(op);
  // 跨度（覆盖最大槽位 (n-1)·|inc| + 余量）——**整段填充**，避免 gap 槽位未初始化
  // 导致官方/产物读回假性不一致（gap 两侧同模式 → 逐位对照仍有效）。
  const long long magx = incx < 0 ? -incx : incx;
  const long long magy = incy < 0 ? -incy : incy;
  const long long mag = magx > magy ? magx : magy;
  const long long span = (n > 0 ? n : 1) * (mag > 0 ? mag : 1) + 4;
  const size_t bytes = (size_t)span * eb;
  std::vector<uint8_t> alpha_h, x_h, y_h;
  FillInputs(op, span, alpha_val, &alpha_h, &x_h, &y_h);
  CUdeviceptr x_off = 0, y_off = 0, x_our = 0, y_our = 0, a_off = 0, a_our = 0;
  if (api.mem_alloc_v2(&x_off, bytes) != CUDA_SUCCESS || api.mem_alloc_v2(&y_off, bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&x_our, bytes) != CUDA_SUCCESS || api.mem_alloc_v2(&y_our, bytes) != CUDA_SUCCESS) {
    out.skip_reason = "设备缓冲分配失败"; return out;
  }
  api.memcpy_htod_v2(x_off, x_h.data(), bytes);
  api.memcpy_htod_v2(y_off, y_h.data(), bytes);
  api.memcpy_htod_v2(x_our, x_h.data(), bytes);
  api.memcpy_htod_v2(y_our, y_h.data(), bytes);
  // alpha：HOST 模式用主机指针；DEVICE 模式上传到设备（官方/产物各一份独立设备缓冲）。
  const void* alpha_off = alpha_h.data();
  const void* alpha_our = alpha_h.data();
  if (device_alpha) {
    if (api.mem_alloc_v2(&a_off, ab) != CUDA_SUCCESS || api.mem_alloc_v2(&a_our, ab) != CUDA_SUCCESS) {
      out.skip_reason = "alpha 设备缓冲分配失败"; return out;
    }
    api.memcpy_htod_v2(a_off, alpha_h.data(), ab);
    api.memcpy_htod_v2(a_our, alpha_h.data(), ab);
    alpha_off = (const void*)a_off;
    alpha_our = (const void*)a_our;
  }
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
    out.skip_reason = "cublasCreate_v2 失败"; return out;
  }
  if (device_alpha) {
    if (OffSetPointerMode() == nullptr ||
        OffSetPointerMode()(handle, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS) {
      out.skip_reason = "set_pointer_mode(DEVICE) 失败"; OffDestroy()(handle); return out;
    }
  }
  out.official_rc = CallAsa(op, variant, false, handle, alpha_off, (const void*)x_off, (void*)y_off, n, incx, incy);
  api.stream_synchronize(nullptr);
  out.before = TakeSnapshot(h);
  out.product_rc = CallAsa(op, variant, true, handle, alpha_our, (const void*)x_our, (void*)y_our, n, incx, incy);
  api.stream_synchronize(nullptr);
  out.after = TakeSnapshot(h);
  // 读回 + 逐位对照（y；scal 的结果在 x）。
  std::vector<uint8_t> y_off_a(bytes), y_our_a(bytes), x_off_a(bytes), x_our_a(bytes);
  api.memcpy_dtoh_v2(y_off_a.data(), y_off, bytes);
  api.memcpy_dtoh_v2(y_our_a.data(), y_our, bytes);
  api.memcpy_dtoh_v2(x_off_a.data(), x_off, bytes);
  api.memcpy_dtoh_v2(x_our_a.data(), x_our, bytes);
  const bool cmp_y = kMeta[op].is_axpy;
  out.bitwise = cmp_y ? (y_off_a == y_our_a) : (x_off_a == x_our_a);
  if (!out.bitwise) {
    const std::vector<uint8_t>& a = cmp_y ? y_off_a : x_off_a;
    const std::vector<uint8_t>& b = cmp_y ? y_our_a : x_our_a;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
      if (a[i] != b[i]) { out.diff_detail = std::string(cmp_y ? "y" : "x") + " byte " + std::to_string(i); break; }
    }
  }
  if (handle) OffDestroy()(handle);
  api.mem_free_v2(x_off); api.mem_free_v2(y_off); api.mem_free_v2(x_our); api.mem_free_v2(y_our);
  if (a_off) api.mem_free_v2(a_off);
  if (a_our) api.mem_free_v2(a_our);
  out.ready = true;
  return out;
}

// ── Ex 分派（类型参数化；HOST 模式 alpha 主机指针）──────────────────────────────
using AxpyExFn = cublasStatus_t (*)(cublasHandle_t, int, const void*, cudaDataType, const void*,
                                    cudaDataType, int, void*, cudaDataType, int, cudaDataType);
using ScalExFn = cublasStatus_t (*)(cublasHandle_t, int, const void*, cudaDataType, void*,
                                    cudaDataType, int, cudaDataType);
int CallAxpyEx(bool is_prod, cublasHandle_t h, int n, const void* alpha, cudaDataType at,
               const void* x, cudaDataType xt, int incx, void* y, cudaDataType yt, int incy,
               cudaDataType et) {
  void* fn = RawSym("cublasAxpyEx", is_prod);
  if (!fn) return -999;
  return (int)((AxpyExFn)fn)(h, n, alpha, at, x, xt, incx, y, yt, incy, et);
}
int CallScalEx(bool is_prod, cublasHandle_t h, int n, const void* alpha, cudaDataType at,
               const void* x, cudaDataType xt, int incx, cudaDataType et) {
  void* fn = RawSym("cublasScalEx", is_prod);
  if (!fn) return -999;
  return (int)((ScalExFn)fn)(h, n, alpha, at, (void*)x, xt, incx, et);
}

// Ex 同构逐位用例：官方 Ex 与产物 Ex 独立缓冲同输入，读回 memcmp（HOST 模式）。
// dt = cudaDataType；esz = 元素字节；is_axpy。alpha/x/y 用确定值填充。
struct ExOutcome {
  bool ready = false;
  std::string skip_reason;
  int official_rc = 0, product_rc = 0;
  Snapshot before, after;
  bool bitwise = false;
};
ExOutcome RunExBitwise(const Hooks& h, bool is_axpy, cudaDataType dt, size_t esz, long long n) {
  ExOutcome out;
  const DriverApi& api = GetDriver();
  if (!api.ok) { out.skip_reason = "驱动不可用"; return out; }
  // alpha 填非零（0x3F 逐字节 → 各 dt 解释下都是正规格非零值，避免 axpy α==0 短路
  // 而走不到算术路径）；x/y 用确定字节模式（官方 vs 产物逐位对照与值无关）。
  std::vector<uint8_t> alpha_h(esz, 0x3F), x_h((size_t)n * esz, 0), y_h((size_t)n * esz, 0);
  for (size_t i = 0; i < (size_t)n * esz; ++i) {
    x_h[i] = (uint8_t)(i * 7 + 1);
    y_h[i] = (uint8_t)(i * 13 + 3);
  }
  CUdeviceptr x_off = 0, y_off = 0, x_our = 0, y_our = 0;
  if (api.mem_alloc_v2(&x_off, (size_t)n * esz) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&y_off, (size_t)n * esz) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&x_our, (size_t)n * esz) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&y_our, (size_t)n * esz) != CUDA_SUCCESS) {
    out.skip_reason = "缓冲分配失败"; return out;
  }
  api.memcpy_htod_v2(x_off, x_h.data(), (size_t)n * esz);
  api.memcpy_htod_v2(y_off, y_h.data(), (size_t)n * esz);
  api.memcpy_htod_v2(x_our, x_h.data(), (size_t)n * esz);
  api.memcpy_htod_v2(y_our, y_h.data(), (size_t)n * esz);
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) { out.skip_reason = "create 失败"; return out; }
  // alpha 主机值（esz 字节，非零）；官方与产物同输入。
  out.official_rc = is_axpy
      ? CallAxpyEx(false, handle, (int)n, alpha_h.data(), dt, (const void*)x_off, dt, 1, (void*)y_off, dt, 1, dt)
      : CallScalEx(false, handle, (int)n, alpha_h.data(), dt, (const void*)x_off, dt, 1, dt);
  api.stream_synchronize(nullptr);
  out.before = TakeSnapshot(h);
  out.product_rc = is_axpy
      ? CallAxpyEx(true, handle, (int)n, alpha_h.data(), dt, (const void*)x_our, dt, 1, (void*)y_our, dt, 1, dt)
      : CallScalEx(true, handle, (int)n, alpha_h.data(), dt, (const void*)x_our, dt, 1, dt);
  api.stream_synchronize(nullptr);
  out.after = TakeSnapshot(h);
  std::vector<uint8_t> ro((size_t)n * esz), rp((size_t)n * esz);
  if (is_axpy) {
    api.memcpy_dtoh_v2(ro.data(), y_off, (size_t)n * esz);
    api.memcpy_dtoh_v2(rp.data(), y_our, (size_t)n * esz);
  } else {
    api.memcpy_dtoh_v2(ro.data(), x_off, (size_t)n * esz);
    api.memcpy_dtoh_v2(rp.data(), x_our, (size_t)n * esz);
  }
  out.bitwise = (ro == rp);
  if (handle) OffDestroy()(handle);
  api.mem_free_v2(x_off); api.mem_free_v2(y_off); api.mem_free_v2(x_our); api.mem_free_v2(y_our);
  out.ready = true;
  return out;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. HOST 模式逐位差分：10 op × n×inc×alpha 矩阵（内部循环）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasAxpyScalFamily, HostModeBitwiseMatrix) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const long long ns[] = {1, 17, 1024};
  const long long incs[] = {1, 2, -1};
  const double alphas[] = {1.5, -1.0, 0.0};
  int checked = 0;
  for (int op = 0; op < kOpCount; ++op) {
    for (long long n : ns) {
      for (long long inc : incs) {
        for (double a : alphas) {
          const long long incy = kMeta[op].is_axpy ? inc : 1;
          BitwiseOutcome r = RunBitwise(h, op, 0, /*device_alpha=*/false, n, inc, incy, a);
          if (!r.ready) { SKIP_TEST(r.skip_reason); }
          EXPECT_EQ(r.product_rc, r.official_rc);
          EXPECT_TRUE(r.bitwise);
          if (!r.bitwise) {
            std::fprintf(stderr, "    [mismatch op=%d n=%lld inc=%lld a=%g: %s]\n", op, n, inc, a,
                         r.diff_detail.c_str());
          }
          EXPECT_EQ(r.after.local - r.before.local, 1ULL);
          ++checked;
        }
      }
    }
  }
  std::printf("    [HostModeBitwiseMatrix: %d cases bitwise-checked]\n", checked);
  EXPECT_EQ(checked, kOpCount * 3 * 3 * 3);
}

TEST(CublasAxpyScalFamily, DeviceModeBitwiseRepresentative) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  // 代表 op：每类一个（实 axpy / 复 axpy / 实 scal / 复 scal / 混合 scal）。
  const int ops[] = {kSaxpy, kZaxpy, kCaxpy, kSscal, kZdscal, kCsscal, kZscal};
  for (int op : ops) {
    const long long incy = kMeta[op].is_axpy ? 2 : 1;
    BitwiseOutcome r = RunBitwise(h, op, 0, /*device_alpha=*/true, 17, 2, incy, 1.5);
    if (!r.ready) { SKIP_TEST(r.skip_reason); }
    EXPECT_EQ(r.product_rc, r.official_rc);
    EXPECT_TRUE(r.bitwise);
    if (!r.bitwise) std::fprintf(stderr, "    [device mismatch op=%d: %s]\n", op, r.diff_detail.c_str());
    EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  }
}

TEST(CublasAxpyScalFamily, V2_64RepresentativeBitwise) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const int ops[] = {kSaxpy, kDaxpy, kCaxpy, kZaxpy, kSscal, kZscal, kZdscal};
  for (int op : ops) {
    const long long incy = kMeta[op].is_axpy ? -1 : 1;
    BitwiseOutcome r = RunBitwise(h, op, 1, /*device_alpha=*/false, 17, -1, incy, 0.5);
    if (!r.ready) { SKIP_TEST(r.skip_reason); }
    EXPECT_EQ(r.product_rc, r.official_rc);
    EXPECT_TRUE(r.bitwise);
    if (!r.bitwise) std::fprintf(stderr, "    [v2_64 mismatch op=%d: %s]\n", op, r.diff_detail.c_str());
    EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 2. v1 legacy：CPU 参照（官方 v1 毒化共享进程 → 不调官方）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasAxpyScalFamily, V1CpuRefAllOps) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  for (int op = 0; op < kOpCount; ++op) {
    const long long n = 17, incx = -1, incy = kMeta[op].is_axpy ? 2 : 1;
    const double alpha_val = 1.5;
    const long long magx = incx < 0 ? -incx : incx;
    const long long magy = incy < 0 ? -incy : incy;
    const long long mag = magx > magy ? magx : magy;
    const long long span = n * (mag > 0 ? mag : 1) + 4;
    const size_t bytes = (size_t)span * ElemBytes(op);
    std::vector<uint8_t> alpha_h, x_h, y_h, expect;
    FillInputs(op, span, alpha_val, &alpha_h, &x_h, &y_h);
    CUdeviceptr xd = 0, yd = 0;
    if (api.mem_alloc_v2(&xd, bytes) != CUDA_SUCCESS || api.mem_alloc_v2(&yd, bytes) != CUDA_SUCCESS) {
      SKIP_TEST("设备缓冲分配失败");
    }
    api.memcpy_htod_v2(xd, x_h.data(), bytes);
    if (kMeta[op].is_axpy) api.memcpy_htod_v2(yd, y_h.data(), bytes);
    Snapshot before = TakeSnapshot(h);
    // 产物 v1（alpha 传值；就地改 x（scal）或写 y（axpy））。
    CallAsaV1Prod(op, alpha_val, (const void*)xd, (void*)yd, n, incx, incy);
    api.stream_synchronize(nullptr);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(after.local - before.local, 1ULL);
    // CPU 参照（整 span 期望：gap 保持输入，触及槽位为计算值）。
    if (kMeta[op].is_double) CpuRefCompute<double>(op, alpha_h.data(), x_h.data(), y_h.data(), n, incx, incy, span, &expect);
    else CpuRefCompute<float>(op, alpha_h.data(), x_h.data(), y_h.data(), n, incx, incy, span, &expect);
    // 读回产物结果对照（整 span）。
    std::vector<uint8_t> res(bytes);
    if (kMeta[op].is_axpy) api.memcpy_dtoh_v2(res.data(), yd, bytes);
    else api.memcpy_dtoh_v2(res.data(), xd, bytes);
    const bool ok = res == expect;
    EXPECT_TRUE(ok);
    if (!ok) {
      for (size_t i = 0; i < res.size() && i < expect.size(); ++i) {
        if (res[i] != expect[i]) { std::fprintf(stderr, "    [v1 op=%d byte %zu: got %02x want %02x]\n", op, i, res[i], expect[i]); break; }
      }
    }
    api.mem_free_v2(xd); api.mem_free_v2(yd);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 2.5 Ex：同构四型与官方 Ex 逐位一致 + local 计数；混合转发（rc=15，ex_combo 计数）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasAxpyScalFamily, ExHomogeneousBitwiseAndMixedForward) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  struct ExType { cudaDataType dt; size_t esz; };
  const ExType types[] = {{CUDA_R_32F, 4}, {CUDA_R_64F, 8}, {CUDA_C_32F, 8}, {CUDA_C_64F, 16}};
  for (const ExType& t : types) {
    for (int ai = 0; ai < 2; ++ai) {
      const bool is_axpy = (ai == 0);
      ExOutcome r = RunExBitwise(h, is_axpy, t.dt, t.esz, 17);
      if (!r.ready) SKIP_TEST(r.skip_reason);
      EXPECT_EQ(r.product_rc, r.official_rc);
      EXPECT_EQ(r.product_rc, (int)CUBLAS_STATUS_SUCCESS);
      EXPECT_TRUE(r.bitwise);
      EXPECT_EQ(r.after.local - r.before.local, 1ULL);
    }
  }
  // 混合（alphaType=R_32F, xType=R_64F）：转发 + ex_combo 计数 + 无 local。
  {
    const DriverApi& api = GetDriver();
    cublasHandle_t handle = nullptr;
    OffCreate()(&handle);
    float alpha[1] = {1.5f};
    double xd[17], yd[17];
    for (int i = 0; i < 17; ++i) { xd[i] = i + 1; yd[i] = 0; }
    CUdeviceptr dx = 0, dy = 0;
    api.mem_alloc_v2(&dx, sizeof(xd));
    api.mem_alloc_v2(&dy, sizeof(yd));
    api.memcpy_htod_v2(dx, xd, sizeof(xd));
    api.memcpy_htod_v2(dy, yd, sizeof(yd));
    Snapshot before = TakeSnapshot(h);
    int rc = CallAxpyEx(true, handle, 17, alpha, CUDA_R_32F, (const void*)dx, CUDA_R_64F, 1,
                        (void*)dy, CUDA_R_64F, 1, CUDA_R_64F);
    api.stream_synchronize(nullptr);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(rc, (int)CUBLAS_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(after.reject[opencuda::cublas::kAxpyScalRejectExCombo] -
              before.reject[opencuda::cublas::kAxpyScalRejectExCombo], 1ULL);
    EXPECT_EQ(after.local - before.local, 0ULL);
    api.mem_free_v2(dx);
    api.mem_free_v2(dy);
    OffDestroy()(handle);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 3. 路由：转发 + 拒绝计数（只测官方实测安全的路径）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasAxpyScalFamily, ForwardNullHandleAndDegenerate) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  // NULL handle（v2）：官方 rc=1，健康 → 转发 + null_handle 计数。
  {
    Snapshot before = TakeSnapshot(h);
    float a = 1.0f, xv[4] = {1, 2, 3, 4}, yv[4] = {0};
    CUdeviceptr xd = 0, yd = 0;
    api.mem_alloc_v2(&xd, 16); api.mem_alloc_v2(&yd, 16);
    api.memcpy_htod_v2(xd, xv, 16); api.memcpy_htod_v2(yd, yv, 16);
    using F = cublasStatus_t (*)(cublasHandle_t, int, const float*, const float*, int, float*, int);
    int rc = (int)((F)ProdSym("cublasSaxpy_v2"))(nullptr, 4, &a, (const float*)xd, 1, (float*)yd, 1);
    api.stream_synchronize(nullptr);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(rc, (int)CUBLAS_STATUS_NOT_INITIALIZED);
    EXPECT_EQ(after.reject[opencuda::cublas::kAxpyScalRejectNullHandle] - before.reject[opencuda::cublas::kAxpyScalRejectNullHandle], 1ULL);
    EXPECT_EQ(after.local - before.local, 0ULL);
    api.mem_free_v2(xd); api.mem_free_v2(yd);
  }
  // n=0：官方 rc=0 no-op → 转发 + n_nonpositive 计数。
  {
    cublasHandle_t handle = nullptr;
    OffCreate()(&handle);
    Snapshot before = TakeSnapshot(h);
    float a = 1.0f, xv[4] = {1, 2, 3, 4}, yv[4] = {0};
    CUdeviceptr xd = 0, yd = 0;
    api.mem_alloc_v2(&xd, 16); api.mem_alloc_v2(&yd, 16);
    api.memcpy_htod_v2(xd, xv, 16); api.memcpy_htod_v2(yd, yv, 16);
    using F = cublasStatus_t (*)(cublasHandle_t, int, const float*, const float*, int, float*, int);
    int rc = (int)((F)ProdSym("cublasSaxpy_v2"))(handle, 0, &a, (const float*)xd, 1, (float*)yd, 1);
    api.stream_synchronize(nullptr);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(rc, (int)CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(after.reject[opencuda::cublas::kAxpyScalRejectNonPositiveN] - before.reject[opencuda::cublas::kAxpyScalRejectNonPositiveN], 1ULL);
    EXPECT_EQ(after.local - before.local, 0ULL);
    api.mem_free_v2(xd); api.mem_free_v2(yd);
    OffDestroy()(handle);
  }
  // inc=0：官方 rc=0（奇特性）→ 转发 + zero_inc 计数。
  {
    cublasHandle_t handle = nullptr;
    OffCreate()(&handle);
    Snapshot before = TakeSnapshot(h);
    float a = 1.0f, xv[8] = {1, 2, 3, 4, 5, 6, 7, 8}, yv[8] = {0};
    CUdeviceptr xd = 0, yd = 0;
    api.mem_alloc_v2(&xd, 32); api.mem_alloc_v2(&yd, 32);
    api.memcpy_htod_v2(xd, xv, 32); api.memcpy_htod_v2(yd, yv, 32);
    using F = cublasStatus_t (*)(cublasHandle_t, int, const float*, const float*, int, float*, int);
    int rc = (int)((F)ProdSym("cublasSaxpy_v2"))(handle, 4, &a, (const float*)xd, 0, (float*)yd, 1);
    api.stream_synchronize(nullptr);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(after.reject[opencuda::cublas::kAxpyScalRejectZeroInc] - before.reject[opencuda::cublas::kAxpyScalRejectZeroInc], 1ULL);
    EXPECT_EQ(after.local - before.local, 0ULL);
    (void)rc;
    api.mem_free_v2(xd); api.mem_free_v2(yd);
    OffDestroy()(handle);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 4. 计数行为 + 枚举契约。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasAxpyScalFamily, ResetZeroesAllCounters) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  if (HookReset() == nullptr) SKIP_TEST("缺 reset 钩子");
  HookReset()();
  Snapshot s = TakeSnapshot(h);
  EXPECT_EQ(s.local, 0ULL);
  EXPECT_EQ(s.axpy_local, 0ULL);
  EXPECT_EQ(s.scal_local, 0ULL);
  for (int r = 0; r < kReasonCount; ++r) EXPECT_EQ(s.reject[r], 0ULL);
}

TEST(CublasAxpyScalFamily, ReasonEnumLayoutIsStable) {
  // 9 个原因的名字 + 顺序钉死（只追加契约）。
  const char* expected[] = {"null_handle", "null_pointer", "null_alpha", "n_nonpositive",
                            "zero_inc", "stride_overflow", "stream", "ex_combo", "driver_launch"};
  EXPECT_EQ(kReasonCount, 9);
  for (int r = 0; r < kReasonCount; ++r) {
    EXPECT_STR_EQ(opencuda::cublas::AxpyScalRejectReasonName(r), expected[r]);
  }
  EXPECT_STR_EQ(opencuda::cublas::AxpyScalRejectReasonName(-1), "unknown");
  EXPECT_STR_EQ(opencuda::cublas::AxpyScalRejectReasonName(kReasonCount), "unknown");
}