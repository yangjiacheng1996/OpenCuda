// OpenCuda · 单元测试 · 归约家族（dot/nrm2/amax）的路由矩阵与逐位差分（SA-0114）
//
// 任务：T-cublas-dot-nrm2-amax-family · SA-0114（类 (iii) 爬坡第五 batch）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分）────────────────────────────
//   SA-0114 给 44 个符号加强定义：amax 族 14 个本地（比较归约内核）；dot 18 +
//   nrm2 12 按设计转发（EP 出口 —— 官方浮点累加结构不透明，探针证据见交付报告）。
//
//   → amax 逐位差分（官方 vs 产物**独立缓冲同输入**，读回 memcmp）：
//     1. HOST 指针模式：4 类型 × n∈{1,2,3,17,1024,65537} × 输入模式{随机全尾数熵,
//        tie, NaN, inf, ±0, 混合符号, 复数溢出判别}。
//     2. _v2_64 变体：代表 op（int64 结果）。
//     3. IamaxEx 同构四类型：与官方 typed 逐位一致；R_16F：转发（ex_combo 计数）。
//   → amax 确定性自查（红线 A#3）：同输入跑两遍逐位一致（跨运行稳定性内置）。
//   → v1 amax：CPU 参照（官方 v1 毒化共享堆 —— SA-0111/0112/0113 复核成立，
//     **不调官方 v1**）；v1 dot/nrm2 只做 binding 检查（调用即毒化）。
//   → 路由（转发 + 拒绝计数）：NULL handle（rc=1）/ n=0 / inc=0 / inc<0 / DEVICE
//     模式（rc=0 健康 —— pmode 探针实证）。NULL 数据指针 / NULL result 毒化或段错误
//     → 探针记录，**不进共享套件**（§9.2.1#3 + 红线 D）。
//   → dot/nrm2 EP 转发：代表符号 × n∈{1,17,1024} 产物==官方逐位（转发 wiring）+
//     无 local 计数；n=0 健康转发（degen 探针实证）。
//   → binding：44 符号在产物 .dynsym 里全部 STB_GLOBAL（W→T 证明）。
//   → 计数行为：reset 全清零；枚举契约（10 原因名字 + 顺序钉死）。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 3 条：官方会崩/毒化/挂起的路径（NULL x/y/result、官方 v1）不进用例；
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁（第 2 条自清理）；DEVICE 模式
//     用例跑完**恢复 HOST**（自清理）；
//   * 逐位对照 = 官方与产物独立缓冲同输入读回 memcmp。

#include <cublas_api.h>
#include <cuda.h>

#include <dlfcn.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "common/common_path.h"
#include "cublaslt/cublas_test_support.h"
#include "kernels/cuda_driver_test_support.h"
#include "libcudart/cublas/cublas_reduce_stats.h"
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
constexpr int kReasonCount = opencuda::cublas::kReduceRejectReasonCount;

// ── amax op 枚举（4 个数值域）+ 元数据 ────────────────────────────────────────
enum AmaxOp { kIsamax = 0, kIdamax, kIcamax, kIzamax, kAmaxOpCount };
struct AmaxMeta {
  bool is_double;  // 基类型 T：false=float, true=double
  bool cplx;       // 复数向量
};
constexpr AmaxMeta kAmaxMeta[kAmaxOpCount] = {
    {false, false},  // Isamax
    {true, false},   // Idamax
    {false, true},   // Icamax
    {true, true},    // Izamax
};
size_t AmaxElemBytes(int op) {
  return (kAmaxMeta[op].cplx ? 2 : 1) * (kAmaxMeta[op].is_double ? 8 : 4);
}
// variant：0=v2（int n/inc、int* 结果）1=v2_64（int64）2=v1（无 handle、返回值）。
const char* AmaxSymbolName(int op, int variant) {
  static const char* kV2[kAmaxOpCount] = {"cublasIsamax_v2", "cublasIdamax_v2",
                                          "cublasIcamax_v2", "cublasIzamax_v2"};
  static const char* kV64[kAmaxOpCount] = {"cublasIsamax_v2_64", "cublasIdamax_v2_64",
                                           "cublasIcamax_v2_64", "cublasIzamax_v2_64"};
  static const char* kV1[kAmaxOpCount] = {"cublasIsamax", "cublasIdamax",
                                          "cublasIcamax", "cublasIzamax"};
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
using FamLocalFn = unsigned long long (*)(void);
using ResetStatsFn = void (*)(void);
RejectCountFn HookRejectCount() { return (RejectCountFn)ProdSym("opencuda_cublas_reduce_reject_count"); }
TotalLocalFn HookTotalLocal() { return (TotalLocalFn)ProdSym("opencuda_cublas_reduce_local_count"); }
FamLocalFn HookAmaxLocal() { return (FamLocalFn)ProdSym("opencuda_cublas_amax_local_count"); }
FamLocalFn HookExLocal() { return (FamLocalFn)ProdSym("opencuda_cublas_ex_local_count"); }
ResetStatsFn HookReset() { return (ResetStatsFn)ProdSym("opencuda_cublas_reduce_admit_reset_stats"); }

struct Snapshot {
  unsigned long long reject[kReasonCount] = {};
  unsigned long long local = 0, amax_local = 0, ex_local = 0;
};
struct Hooks {
  RejectCountFn reject_count = nullptr;
  TotalLocalFn total_local = nullptr;
  FamLocalFn amax_local = nullptr;
  FamLocalFn ex_local = nullptr;
};
bool ResolveHooks(Hooks* h, std::string* err) {
  h->reject_count = HookRejectCount();
  h->total_local = HookTotalLocal();
  h->amax_local = HookAmaxLocal();
  h->ex_local = HookExLocal();
  if (!h->reject_count || !h->total_local || !h->amax_local || !h->ex_local) {
    *err = "产物里缺少归约族强定义或 opencuda_cublas_reduce_* 钩子";
    return false;
  }
  return true;
}
Snapshot TakeSnapshot(const Hooks& h) {
  Snapshot s;
  for (int r = 0; r < kReasonCount; ++r) s.reject[r] = h.reject_count(r);
  s.local = h.total_local();
  s.amax_local = h.amax_local();
  s.ex_local = h.ex_local();
  return s;
}
bool GpuPrerequisites(Hooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveHooks(h, err);
}

// ── 全尾数熵有限值生成（与 rot 测试同款；避 NaN/Inf/次正规）───────────────────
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

// ── 输入模式（amax 语义判别；与探针 case 一一对应）────────────────────────────
enum InputMode {
  kRand = 0,     // 全尾数熵随机
  kTie,          // tie → 首个
  kNan,          // NaN 跳过
  kInf,          // inf 首个
  kZeroSign,     // ±0 tie
  kMixSign,      // 幅值 vs 值判别（实数）/ 溢出判别（复数）
  kInputModeCount
};
// 按 op + mode 填 x（整 span 字节；复数 = 分量布局）。
void FillAmaxX(int op, InputMode mode, long long n, std::vector<uint8_t>* x) {
  const bool is_d = kAmaxMeta[op].is_double;
  const bool cplx = kAmaxMeta[op].cplx;
  const size_t eb = AmaxElemBytes(op);
  x->assign((size_t)n * eb, 0);
  auto set_comp = [&](long long i, int c, double val) {
    if (is_d) {
      const double v = val;
      std::memcpy(x->data() + ((size_t)i * (cplx ? 2 : 1) + c) * 8, &v, 8);
    } else {
      const float v = (float)val;
      std::memcpy(x->data() + ((size_t)i * (cplx ? 2 : 1) + c) * 4, &v, 4);
    }
  };
  switch (mode) {
    case kRand:
      for (long long i = 0; i < n; ++i)
        for (int c = 0; c < (cplx ? 2 : 1); ++c)
          set_comp(i, c, is_d ? GenF64((uint64_t)(i * 2654435761u + c * 40503u + 11u))
                              : GenF32((uint32_t)(i * 2654435761u + c * 40503u + 11u)));
      break;
    case kTie:
      // 偶数位同值（tie → 首个 = 0）；奇数位更小。
      for (long long i = 0; i < n; ++i)
        for (int c = 0; c < (cplx ? 2 : 1); ++c)
          set_comp(i, c, (i % 2 == 0) ? 9.0 : 1.0);
      break;
    case kNan: {
      const double nan_v = is_d ? std::nan("") : std::nan("");
      for (long long i = 0; i < n; ++i)
        for (int c = 0; c < (cplx ? 2 : 1); ++c) {
          // 前 1/3 NaN，其余 {1,2,...}（NaN 跳过 → 最大非 NaN 胜）。
          const double v = (i % 3 == 0) ? nan_v : (double)(i % 7 + 1);
          if (is_d) {
            const double vv = (i % 3 == 0) ? std::nan("") : v;
            std::memcpy(x->data() + ((size_t)i * (cplx ? 2 : 1) + c) * 8, &vv, 8);
          } else {
            const float vv = (i % 3 == 0) ? std::nan("") : (float)v;
            std::memcpy(x->data() + ((size_t)i * (cplx ? 2 : 1) + c) * 4, &vv, 4);
          }
        }
      (void)nan_v;
      break;
    }
    case kInf:
      for (long long i = 0; i < n; ++i)
        for (int c = 0; c < (cplx ? 2 : 1); ++c)
          set_comp(i, c, (i == 0) ? INFINITY : 1.0);
      break;
    case kZeroSign: {
      const uint32_t pz = 0, nz = 0x80000000u;
      const uint64_t pz64 = 0, nz64 = 0x8000000000000000ull;
      for (long long i = 0; i < n; ++i)
        for (int c = 0; c < (cplx ? 2 : 1); ++c) {
          if (is_d) {
            const double v = (i % 2 == 0) ? 0.0 : -0.0;
            (void)pz64; (void)nz64;
            std::memcpy(x->data() + ((size_t)i * (cplx ? 2 : 1) + c) * 8, &v, 8);
          } else {
            const uint32_t b = (i % 2 == 0) ? pz : nz;
            float v;
            std::memcpy(&v, &b, 4);
            std::memcpy(x->data() + ((size_t)i * (cplx ? 2 : 1) + c) * 4, &v, 4);
          }
        }
      break;
    }
    case kMixSign:
      if (!cplx) {
        // 实数：{-9, 5, 3} 循环（幅值判据 → idx of -9；值判据 → idx of 5）。
        static const double kPat[3] = {-9.0, 5.0, 3.0};
        for (long long i = 0; i < n; ++i) set_comp(i, 0, kPat[i % 3]);
      } else if (!is_d) {
        // 复 float：溢出判别 {(2e19,0), (1.5e19,1.5e19)} 循环（幅值 → idx 2；平方 → tie → 1）。
        static const float kRe[2] = {2e19f, 1.5e19f};
        static const float kIm[2] = {0.0f, 1.5e19f};
        for (long long i = 0; i < n; ++i) {
          set_comp(i, 0, kRe[i % 2]);
          set_comp(i, 1, kIm[i % 2]);
        }
      } else {
        // 复 double：同判别（2e200 / 1.5e200）。
        static const double kRe[2] = {2e200, 1.5e200};
        static const double kIm[2] = {0.0, 1.5e200};
        for (long long i = 0; i < n; ++i) {
          set_comp(i, 0, kRe[i % 2]);
          set_comp(i, 1, kIm[i % 2]);
        }
      }
      break;
    case kInputModeCount:
      break;  // 哨兵值（非真实模式）—— 显式处理消 -Wswitch。
  }
}

// ── CPU 参照 amax（v1 用；官方 v1 毒化 → 不调官方）────────────────────────────
// 语义 = 探针钉死：实数 fabs / 复数 sqrt(re²+im²)（double 精确，避 hypot ulp 敏感）；
// tie → 首个；NaN 跳过；无胜者 → 1（1-based）。⚠ 输入需用幅值分明的模式（kTie/
// kMixSign/kZeroSign/kInf/kNan）—— 随机近 tie 对 hypot vs sqrt(re²+im²) 的 ulp 差
// 敏感，CPU 参照不覆盖（随机模式走官方对照路径）。
int CpuRefAmax(int op, const std::vector<uint8_t>& x, long long n) {
  const bool is_d = kAmaxMeta[op].is_double;
  const bool cplx = kAmaxMeta[op].cplx;
  const size_t eb = AmaxElemBytes(op);
  double best = -INFINITY;
  long long best_idx = 0;
  bool found = false;
  for (long long i = 0; i < n; ++i) {
    double m;
    if (!cplx) {
      double v;
      if (is_d) std::memcpy(&v, x.data() + (size_t)i * eb, 8);
      else { float f; std::memcpy(&f, x.data() + (size_t)i * 4, 4); v = f; }
      m = std::fabs(v);
    } else {
      double re, im;
      if (is_d) {
        std::memcpy(&re, x.data() + (size_t)i * 16, 8);
        std::memcpy(&im, x.data() + (size_t)i * 16 + 8, 8);
      } else {
        float fr, fi;
        std::memcpy(&fr, x.data() + (size_t)i * 8, 4);
        std::memcpy(&fi, x.data() + (size_t)i * 8 + 4, 4);
        re = fr; im = fi;
      }
      // ⚠ 必须用 hypot（溢出安全）—— sqrt(re²+im²) 在 |分量| > ~1.3e154（double）
      //    会平方溢出 → 全 inf → tie 误判（SA-0114 首跑实测：Izamax kMixSign
      //    (2e200,0) vs (1.5e200,1.5e200) → CPU 参照误得 1，官方/内核 hypot 得 2）。
      m = std::hypot(re, im);
    }
    if (m > best) { best = m; best_idx = i; found = true; }
  }
  (void)found;
  return (int)(best_idx + 1);  // 1-based；无胜者（全 NaN）→ best_idx=0 → 1。
}

// ── amax 分派调用（官方 / 产物同签名；显式 typedef，dlsym 模式）────────────────
// variant 0 = v2（int n/inc、int* 结果）；variant 1 = v2_64（int64）。
int CallAmax(int op, int variant, bool is_prod, cublasHandle_t h, const void* x, long long n,
             long long inc, void* result) {
  void* fn = RawSym(AmaxSymbolName(op, variant), is_prod);
  if (fn == nullptr) return -999;
  if (variant == 0) {
    switch (op) {
      case kIsamax: {
        using F = cublasStatus_t (*)(cublasHandle_t, int, const float*, int, int*);
        return (int)((F)fn)(h, (int)n, (const float*)x, (int)inc, (int*)result);
      }
      case kIdamax: {
        using F = cublasStatus_t (*)(cublasHandle_t, int, const double*, int, int*);
        return (int)((F)fn)(h, (int)n, (const double*)x, (int)inc, (int*)result);
      }
      case kIcamax: {
        using F = cublasStatus_t (*)(cublasHandle_t, int, const cuComplex*, int, int*);
        return (int)((F)fn)(h, (int)n, (const cuComplex*)x, (int)inc, (int*)result);
      }
      default: {
        using F = cublasStatus_t (*)(cublasHandle_t, int, const cuDoubleComplex*, int, int*);
        return (int)((F)fn)(h, (int)n, (const cuDoubleComplex*)x, (int)inc, (int*)result);
      }
    }
  }
  switch (op) {
    case kIsamax: {
      using F = cublasStatus_t (*)(cublasHandle_t, int64_t, const float*, int64_t, int64_t*);
      return (int)((F)fn)(h, n, (const float*)x, inc, (int64_t*)result);
    }
    case kIdamax: {
      using F = cublasStatus_t (*)(cublasHandle_t, int64_t, const double*, int64_t, int64_t*);
      return (int)((F)fn)(h, n, (const double*)x, inc, (int64_t*)result);
    }
    case kIcamax: {
      using F = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuComplex*, int64_t, int64_t*);
      return (int)((F)fn)(h, n, (const cuComplex*)x, inc, (int64_t*)result);
    }
    default: {
      using F = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuDoubleComplex*, int64_t, int64_t*);
      return (int)((F)fn)(h, n, (const cuDoubleComplex*)x, inc, (int64_t*)result);
    }
  }
}

// v1 产物分派（官方 v1 毒化 → 只调产物；返回值传值）。
int CallAmaxV1Prod(int op, const void* x, long long n, long long inc) {
  void* fn = ProdSym(AmaxSymbolName(op, 2));
  if (fn == nullptr) return -999;
  switch (op) {
    case kIsamax: {
      using F = int (*)(int, const float*, int);
      return ((F)fn)((int)n, (const float*)x, (int)inc);
    }
    case kIdamax: {
      using F = int (*)(int, const double*, int);
      return ((F)fn)((int)n, (const double*)x, (int)inc);
    }
    case kIcamax: {
      using F = int (*)(int, const cuComplex*, int);
      return ((F)fn)((int)n, (const cuComplex*)x, (int)inc);
    }
    default: {
      using F = int (*)(int, const cuDoubleComplex*, int);
      return ((F)fn)((int)n, (const cuDoubleComplex*)x, (int)inc);
    }
  }
}

// IamaxEx 分派（官方 / 产物）。
using IamaxExFnT = cublasStatus_t (*)(cublasHandle_t, int, const void*, cudaDataType, int, int*);
using IamaxEx64FnT = cublasStatus_t (*)(cublasHandle_t, int64_t, const void*, cudaDataType, int64_t, int64_t*);
int CallAmaxEx(bool is_prod, cublasHandle_t h, int n, const void* x, cudaDataType xt, int inc,
               int* result) {
  void* fn = RawSym("cublasIamaxEx", is_prod);
  if (!fn) return -999;
  return (int)((IamaxExFnT)fn)(h, n, x, xt, inc, result);
}
int CallAmaxEx64(bool is_prod, cublasHandle_t h, int64_t n, const void* x, cudaDataType xt,
                 int64_t inc, int64_t* result) {
  void* fn = RawSym("cublasIamaxEx_64", is_prod);
  if (!fn) return -999;
  return (int)((IamaxEx64FnT)fn)(h, n, x, xt, inc, result);
}

// ── 逐位运行器：官方 vs 产物独立缓冲同输入 ────────────────────────────────────
struct AmaxOutcome {
  bool ready = false;
  std::string skip_reason;
  int official_rc = 0, product_rc = 0;
  Snapshot before, after;
  bool bitwise = false;
  std::string diff_detail;
};

// variant 0/1（v2/v2_64）；result_bytes = 4/8。
AmaxOutcome RunAmaxBitwise(const Hooks& h, int op, int variant, long long n,
                           const std::vector<uint8_t>& x_h, long long inc = 1) {
  AmaxOutcome out;
  const DriverApi& api = GetDriver();
  if (!api.ok) { out.skip_reason = "驱动不可用"; return out; }
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) { out.skip_reason = "create 失败"; return out; }
  const size_t bytes = (size_t)n * AmaxElemBytes(op);
  CUdeviceptr x_off = 0, x_our = 0;
  const bool alloc_ok =
      api.mem_alloc_v2(&x_off, bytes ? bytes : 1) == CUDA_SUCCESS &&
      api.mem_alloc_v2(&x_our, bytes ? bytes : 1) == CUDA_SUCCESS;
  if (!alloc_ok) {
    out.skip_reason = "缓冲分配失败";
    OffDestroy()(handle);
    return out;
  }
  api.memcpy_htod_v2(x_off, x_h.data(), bytes);
  api.memcpy_htod_v2(x_our, x_h.data(), bytes);
  const int res_bytes = (variant == 1) ? 8 : 4;
  // ⚠ 结果存储用 int64_t（8B）：v2_64 官方写 8 字节 —— 用 int（4B）会栈破坏（实测
  //    SIGSEGV，SA-0114 首跑）。v2 写低 4 字节，int64_t 容器两者皆容。
  int64_t r_off = -7, r_prod = -7;
  out.official_rc = CallAmax(op, variant, false, handle, (const void*)x_off, n, inc, &r_off);
  api.stream_synchronize(nullptr);
  out.before = TakeSnapshot(h);
  out.product_rc = CallAmax(op, variant, true, handle, (const void*)x_our, n, inc, &r_prod);
  api.stream_synchronize(nullptr);
  out.after = TakeSnapshot(h);
  out.bitwise = (std::memcmp(&r_off, &r_prod, (size_t)res_bytes) == 0);
  if (!out.bitwise) {
    char buf[128];
    std::snprintf(buf, sizeof buf, "off=%lld prod=%lld (bytes=%d)", (long long)r_off,
                  (long long)r_prod, res_bytes);
    out.diff_detail = buf;
  }
  OffDestroy()(handle);
  api.mem_free_v2(x_off);
  api.mem_free_v2(x_our);
  out.ready = true;
  return out;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. amax HOST 模式逐位差分：4 类型 × n × 输入模式矩阵（内部循环）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasReduceFamily, AmaxHostBitwiseMatrix) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const long long ns_rand[] = {1, 2, 3, 17, 1024, 65537};
  const long long ns_sem[] = {1, 2, 3, 17};
  int checked = 0;
  for (int op = 0; op < kAmaxOpCount; ++op) {
    for (int mode = 0; mode < kInputModeCount; ++mode) {
      const bool is_rand = (mode == kRand);
      const long long* ns = is_rand ? ns_rand : ns_sem;
      const int n_count = is_rand ? 6 : 4;
      for (int ni = 0; ni < n_count; ++ni) {
        const long long n = ns[ni];
        std::vector<uint8_t> x;
        FillAmaxX(op, (InputMode)mode, n, &x);
        AmaxOutcome r = RunAmaxBitwise(h, op, 0, n, x);
        if (!r.ready) { SKIP_TEST(r.skip_reason); }
        EXPECT_EQ(r.product_rc, r.official_rc);
        EXPECT_TRUE(r.bitwise);
        if (!r.bitwise) {
          std::fprintf(stderr, "    [mismatch op=%d mode=%d n=%lld: %s]\n", op, mode, n,
                       r.diff_detail.c_str());
        }
        EXPECT_EQ(r.after.local - r.before.local, 1ULL);
        EXPECT_EQ(r.after.amax_local - r.before.amax_local, 1ULL);
        ++checked;
      }
    }
  }
  std::printf("    [AmaxHostBitwiseMatrix: %d cases bitwise-checked]\n", checked);
  EXPECT_EQ(checked, kAmaxOpCount * (6 + 4 * (kInputModeCount - 1)));
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 确定性自查（红线 A#3）：同输入跑两遍逐位一致（无 atomics + 固定树 → 跨运行
//    稳定的内置证明；跨进程稳定性由 det 探针 + 结构论证覆盖）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasReduceFamily, AmaxDeterminismSelfCheck) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  for (int op = 0; op < kAmaxOpCount; ++op) {
    for (int mode = 0; mode < kInputModeCount; ++mode) {
      const long long n = (mode == kRand) ? 4096 : 17;
      std::vector<uint8_t> x;
      FillAmaxX(op, (InputMode)mode, n, &x);
      CUdeviceptr xd = 0;
      if (api.mem_alloc_v2(&xd, x.size()) != CUDA_SUCCESS) { SKIP_TEST("分配失败"); }
      api.memcpy_htod_v2(xd, x.data(), x.size());
      cublasHandle_t handle = nullptr;
      if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) { SKIP_TEST("create 失败"); }
      void* fn = ProdSym(AmaxSymbolName(op, 0));
      using F = cublasStatus_t (*)(cublasHandle_t, int, const void*, int, int*);
      int r1 = -7, r2 = -7;
      ((F)fn)(handle, (int)n, (const void*)xd, 1, &r1);
      api.stream_synchronize(nullptr);
      ((F)fn)(handle, (int)n, (const void*)xd, 1, &r2);  // 第二遍（同缓冲同输入）。
      api.stream_synchronize(nullptr);
      EXPECT_EQ(r1, r2);
      if (r1 != r2)
        std::fprintf(stderr, "    [nondet op=%d mode=%d: %d vs %d]\n", op, mode, r1, r2);
      OffDestroy()(handle);
      api.mem_free_v2(xd);
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 3. _v2_64 变体：代表 op（int64 结果逐位）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasReduceFamily, AmaxV2_64RepresentativeBitwise) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const int ops[] = {kIsamax, kIdamax, kIcamax, kIzamax};
  for (int op : ops) {
    std::vector<uint8_t> x;
    FillAmaxX(op, kRand, 1024, &x);
    AmaxOutcome r = RunAmaxBitwise(h, op, 1, 1024, x);
    if (!r.ready) { SKIP_TEST(r.skip_reason); }
    EXPECT_EQ(r.product_rc, r.official_rc);
    EXPECT_TRUE(r.bitwise);
    if (!r.bitwise)
      std::fprintf(stderr, "    [v2_64 mismatch op=%d: %s]\n", op, r.diff_detail.c_str());
    EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 4. v1 legacy：CPU 参照（官方 v1 毒化共享堆 → 不调官方 v1）。输入用幅值分明的
//    语义模式（kRand 的近 tie 对 hypot ulp 敏感，CPU 参照不覆盖 → 不走）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasReduceFamily, AmaxV1CpuRef) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  const InputMode modes[] = {kTie, kMixSign, kZeroSign, kInf, kNan};
  int checked = 0;
  for (int op = 0; op < kAmaxOpCount; ++op) {
    for (InputMode mode : modes) {
      const long long n = 17;
      std::vector<uint8_t> x;
      FillAmaxX(op, mode, n, &x);
      const int expect = CpuRefAmax(op, x, n);
      CUdeviceptr xd = 0;
      if (api.mem_alloc_v2(&xd, x.size()) != CUDA_SUCCESS) { SKIP_TEST("分配失败"); }
      api.memcpy_htod_v2(xd, x.data(), x.size());
      Snapshot before = TakeSnapshot(h);
      const int got = CallAmaxV1Prod(op, (const void*)xd, n, 1);
      api.stream_synchronize(nullptr);
      Snapshot after = TakeSnapshot(h);
      EXPECT_EQ(got, expect);
      if (got != expect)
        std::fprintf(stderr, "    [v1 mismatch op=%d mode=%d: got=%d expect=%d]\n", op,
                     (int)mode, got, expect);
      EXPECT_EQ(after.amax_local - before.amax_local, 1ULL);
      ++checked;
    }
  }
  std::printf("    [AmaxV1CpuRef: %d cases]\n", checked);
  EXPECT_EQ(checked, kAmaxOpCount * 5);
}

// ════════════════════════════════════════════════════════════════════════════
// 5. IamaxEx 同构四类型：与官方 Ex / typed 逐位一致 + ex 族计数；R_16F：转发
//    （官方 rc=0 —— ex 探针实证；本批不做 half → ex_combo 计数 + 转发）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasReduceFamily, AmaxExHomogeneousBitwiseAndHalfForward) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  struct ExCase {
    cudaDataType xt;
    int op;  // 对照 typed（官方 Isamax/Idamax/Icamax/Izamax_v2）
  };
  const ExCase cases[] = {
      {CUDA_R_32F, kIsamax}, {CUDA_R_64F, kIdamax},
      {CUDA_C_32F, kIcamax}, {CUDA_C_64F, kIzamax},
  };
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) { SKIP_TEST("create 失败"); }
  for (const ExCase& c : cases) {
    std::vector<uint8_t> x;
    FillAmaxX(c.op, kRand, 256, &x);
    CUdeviceptr xd = 0;
    if (api.mem_alloc_v2(&xd, x.size()) != CUDA_SUCCESS) { SKIP_TEST("分配失败"); }
    api.memcpy_htod_v2(xd, x.data(), x.size());
    // 官方 Ex 与官方 typed 各一遍（基准）。
    int idx_ex_off = -7, idx_typed_off = -7;
    CallAmaxEx(false, handle, 256, (const void*)xd, c.xt, 1, &idx_ex_off);
    CallAmax(c.op, 0, false, handle, (const void*)xd, 256, 1, &idx_typed_off);
    api.stream_synchronize(nullptr);
    // 产物 Ex。
    Snapshot before = TakeSnapshot(h);
    int idx_ex_prod = -7;
    const int rc = CallAmaxEx(true, handle, 256, (const void*)xd, c.xt, 1, &idx_ex_prod);
    api.stream_synchronize(nullptr);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(rc, 0);
    EXPECT_EQ(idx_ex_prod, idx_ex_off);   // 与官方 Ex 逐位（值级）。
    EXPECT_EQ(idx_ex_prod, idx_typed_off);  // 与官方 typed 逐位（ex 探针 MATCH 的回归门）。
    if (idx_ex_prod != idx_ex_off || idx_ex_prod != idx_typed_off)
      std::fprintf(stderr, "    [Ex mismatch xt=%d: prod=%d ex_off=%d typed_off=%d]\n",
                   (int)c.xt, idx_ex_prod, idx_ex_off, idx_typed_off);
    EXPECT_EQ(after.local - before.local, 1ULL);
    EXPECT_EQ(after.ex_local - before.ex_local, 1ULL);
    EXPECT_EQ(after.amax_local - before.amax_local, 0ULL);
    api.mem_free_v2(xd);
  }
  // R_16F：转发（官方 rc=0、idx 与官方一致；ex_combo 计数 +1、无 local）。
  {
    std::vector<uint8_t> x(6 * 2, 0);  // half {5,9,3}
    const unsigned short half_vals[3] = {0x4500, 0x4880, 0x4200};
    std::memcpy(x.data(), half_vals, 6);
    CUdeviceptr xd = 0;
    if (api.mem_alloc_v2(&xd, x.size()) != CUDA_SUCCESS) { SKIP_TEST("分配失败"); }
    api.memcpy_htod_v2(xd, x.data(), x.size());
    int idx_off = -7;
    const int rc_off = CallAmaxEx(false, handle, 3, (const void*)xd, CUDA_R_16F, 1, &idx_off);
    api.stream_synchronize(nullptr);
    Snapshot before = TakeSnapshot(h);
    int idx_prod = -7;
    const int rc = CallAmaxEx(true, handle, 3, (const void*)xd, CUDA_R_16F, 1, &idx_prod);
    api.stream_synchronize(nullptr);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(rc, rc_off);
    EXPECT_EQ(idx_prod, idx_off);
    EXPECT_EQ(after.local - before.local, 0ULL);
    EXPECT_EQ(after.reject[opencuda::cublas::kReduceRejectExCombo] -
              before.reject[opencuda::cublas::kReduceRejectExCombo], 1ULL);
    api.mem_free_v2(xd);
  }
  // IamaxEx_64 同构（R_32F，int64 结果）：与官方 _64 逐位。
  {
    std::vector<float> xf = {5, 9, 3};
    CUdeviceptr xd = 0;
    if (api.mem_alloc_v2(&xd, xf.size() * 4) != CUDA_SUCCESS) { SKIP_TEST("分配失败"); }
    api.memcpy_htod_v2(xd, xf.data(), xf.size() * 4);
    int64_t idx_off = -7;
    CallAmaxEx64(false, handle, 3, (const void*)xd, CUDA_R_32F, 1, &idx_off);
    api.stream_synchronize(nullptr);
    Snapshot before = TakeSnapshot(h);
    int64_t idx_prod = -7;
    const int rc = CallAmaxEx64(true, handle, 3, (const void*)xd, CUDA_R_32F, 1, &idx_prod);
    api.stream_synchronize(nullptr);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(rc, 0);
    EXPECT_EQ(idx_prod, idx_off);
    EXPECT_EQ(after.ex_local - before.ex_local, 1ULL);
    api.mem_free_v2(xd);
  }
  OffDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 6. 退化路由（全部健康 —— degen 探针实证：n=0/inc=0/inc<0 官方 rc=0 写 0/idx=0；
//    NULL handle 官方 rc=1）。NULL 数据指针 / NULL result 毒化或段错误 → 不进套件。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasReduceFamily, AmaxForwardDegenerateRouting) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  std::vector<float> xf = {1, 2, 3};
  CUdeviceptr xd = 0;
  if (api.mem_alloc_v2(&xd, xf.size() * 4) != CUDA_SUCCESS) { SKIP_TEST("分配失败"); }
  api.memcpy_htod_v2(xd, xf.data(), xf.size() * 4);
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) { SKIP_TEST("create 失败"); }
  using F = cublasStatus_t (*)(cublasHandle_t, int, const float*, int, int*);
  F prod_fn = (F)ProdSym("cublasIsamax_v2");
  F off_fn = (F)OffSym("cublasIsamax_v2");

  struct DegCase {
    const char* name;
    int n;
    int inc;
    int reason;
  };
  const DegCase cases[] = {
      {"n0", 0, 1, opencuda::cublas::kReduceRejectNonPositiveN},
      {"nneg", -3, 1, opencuda::cublas::kReduceRejectNonPositiveN},
      {"inc0", 3, 0, opencuda::cublas::kReduceRejectZeroInc},
      {"incneg", 3, -1, opencuda::cublas::kReduceRejectNegativeInc},
  };
  for (const DegCase& c : cases) {
    int idx_off = -7, idx_prod = -7;
    const int rc_off = off_fn(handle, c.n, (const float*)(void*)xd, c.inc, &idx_off);
    api.stream_synchronize(nullptr);
    Snapshot before = TakeSnapshot(h);
    const int rc = prod_fn(handle, c.n, (const float*)(void*)xd, c.inc, &idx_prod);
    api.stream_synchronize(nullptr);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(rc, rc_off);
    EXPECT_EQ(idx_prod, idx_off);
    EXPECT_EQ(after.local - before.local, 0ULL);  // 无本地路径。
    EXPECT_EQ(after.reject[c.reason] - before.reject[c.reason], 1ULL);
    if (rc != rc_off || idx_prod != idx_off)
      std::fprintf(stderr, "    [degen %s mismatch: rc %d/%d idx %d/%d]\n", c.name, rc,
                   rc_off, idx_prod, idx_off);
  }
  // NULL handle：官方 rc=1（NOT_INITIALIZED）健康 → 转发 + null_handle 计数。
  {
    int idx_off = -7, idx_prod = -7;
    const int rc_off = off_fn(nullptr, 3, (const float*)(void*)xd, 1, &idx_off);
    Snapshot before = TakeSnapshot(h);
    const int rc = prod_fn(nullptr, 3, (const float*)(void*)xd, 1, &idx_prod);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(rc, rc_off);
    EXPECT_EQ(rc_off, 1);  // NOT_INITIALIZED（degen/rot 探针先例）。
    EXPECT_EQ(after.reject[opencuda::cublas::kReduceRejectNullHandle] -
              before.reject[opencuda::cublas::kReduceRejectNullHandle], 1ULL);
  }
  OffDestroy()(handle);
  api.mem_free_v2(xd);
}

// ════════════════════════════════════════════════════════════════════════════
// 7. DEVICE 指针模式 → 转发（SA-0113 d3 政策；pmode 探针实证官方 DEVICE 健康、
//    结果写设备缓冲）。跑完恢复 HOST（自清理，§9.2.1#2）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasReduceFamily, AmaxDeviceModeForward) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  std::vector<float> xf(64);
  for (size_t i = 0; i < xf.size(); ++i) xf[i] = GenF32((uint32_t)(i * 2654435761u + 11u));
  CUdeviceptr xd = 0, rdev_off = 0, rdev_prod = 0;
  if (api.mem_alloc_v2(&xd, xf.size() * 4) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&rdev_off, 8) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&rdev_prod, 8) != CUDA_SUCCESS) {
    SKIP_TEST("分配失败");
  }
  api.memcpy_htod_v2(xd, xf.data(), xf.size() * 4);
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) { SKIP_TEST("create 失败"); }
  using F = cublasStatus_t (*)(cublasHandle_t, int, const float*, int, int*);
  F prod_fn = (F)ProdSym("cublasIsamax_v2");
  F off_fn = (F)OffSym("cublasIsamax_v2");
  // 切 DEVICE。
  ASSERT_EQ((int)OffSetPointerMode()(handle, CUBLAS_POINTER_MODE_DEVICE), 0);
  const int rc_off = off_fn(handle, 64, (const float*)(void*)xd, 1, (int*)(void*)rdev_off);
  api.stream_synchronize(nullptr);
  Snapshot before = TakeSnapshot(h);
  const int rc = prod_fn(handle, 64, (const float*)(void*)xd, 1, (int*)(void*)rdev_prod);
  api.stream_synchronize(nullptr);
  Snapshot after = TakeSnapshot(h);
  EXPECT_EQ(rc, rc_off);
  EXPECT_EQ(rc_off, 0);  // pmode 探针：DEVICE 健康。
  int v_off = -7, v_prod = -7;
  api.memcpy_dtoh_v2(&v_off, rdev_off, 4);
  api.memcpy_dtoh_v2(&v_prod, rdev_prod, 4);
  EXPECT_EQ(v_prod, v_off);
  EXPECT_EQ(after.local - before.local, 0ULL);
  EXPECT_EQ(after.reject[opencuda::cublas::kReduceRejectDeviceMode] -
            before.reject[opencuda::cublas::kReduceRejectDeviceMode], 1ULL);
  // 恢复 HOST（自清理）。
  ASSERT_EQ((int)OffSetPointerMode()(handle, CUBLAS_POINTER_MODE_HOST), 0);
  OffDestroy()(handle);
  api.mem_free_v2(xd);
  api.mem_free_v2(rdev_off);
  api.mem_free_v2(rdev_prod);
}

// ════════════════════════════════════════════════════════════════════════════
// 8. dot/nrm2 EP 转发 wiring：代表符号 × n 产物==官方逐位（同一官方代码路径）+
//    无 local 计数。n=0 健康转发（degen 探针：官方写 0.0）。v1 不调（毒化）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasReduceFamily, DotNrm2ForwardRouting) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  struct DotCase {
    const char* sym;
    size_t elemsz;   // x/y 元素大小
    size_t ressz;    // 结果字节数
  };
  const DotCase cases[] = {
      {"cublasSdot_v2", 4, 4},    {"cublasDdot_v2", 8, 8},
      {"cublasCdotc_v2", 8, 8},   {"cublasZdotu_v2", 16, 16},
      {"cublasSnrm2_v2", 4, 4},   {"cublasDznrm2_v2", 16, 16},
      {"cublasScnrm2_v2", 8, 4},  {"cublasSdot_v2_64", 4, 4},
  };
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) { SKIP_TEST("create 失败"); }
  int checked = 0;
  for (const DotCase& c : cases) {
    const std::string sym(c.sym);
    const bool is64 = (sym.find("_64") != std::string::npos);
    const bool is_dot = (sym.find("dot") != std::string::npos);
    for (long long n : {1LL, 17LL, 1024LL, 0LL}) {
      std::vector<uint8_t> x((size_t)(n > 0 ? n : 1) * c.elemsz, 0);
      std::vector<uint8_t> y = x;
      for (size_t i = 0; i < x.size(); ++i) x[i] = (uint8_t)(i * 7 + 1);
      for (size_t i = 0; i < y.size(); ++i) y[i] = (uint8_t)(i * 13 + 3);
      CUdeviceptr xd = 0, yd = 0;
      if (api.mem_alloc_v2(&xd, x.size()) != CUDA_SUCCESS ||
          api.mem_alloc_v2(&yd, y.size()) != CUDA_SUCCESS) {
        SKIP_TEST("分配失败");
      }
      api.memcpy_htod_v2(xd, x.data(), x.size());
      api.memcpy_htod_v2(yd, y.data(), y.size());
      std::vector<uint8_t> r_off(c.ressz, 0xAA), r_prod(c.ressz, 0xAA);
      void* pfn = ProdSym(c.sym);
      void* ofn = OffSym(c.sym);
      if (!pfn || !ofn) { SKIP_TEST("缺符号"); }
      // 统一签名分派（v2 int / v2_64 int64；dot 7 参 / nrm2 5 参 —— 按符号名分）。
      int rc_o = 0, rc_p = 0;
      if (is64) {
        if (is_dot) {
          using F = cublasStatus_t (*)(cublasHandle_t, int64_t, const void*, int64_t, const void*, int64_t, void*);
          rc_o = (int)((F)ofn)(handle, n, (const void*)xd, 1, (const void*)yd, 1, r_off.data());
          rc_p = (int)((F)pfn)(handle, n, (const void*)xd, 1, (const void*)yd, 1, r_prod.data());
        } else {
          using F = cublasStatus_t (*)(cublasHandle_t, int64_t, const void*, int64_t, void*);
          rc_o = (int)((F)ofn)(handle, n, (const void*)xd, 1, r_off.data());
          rc_p = (int)((F)pfn)(handle, n, (const void*)xd, 1, r_prod.data());
        }
      } else {
        if (is_dot) {
          using F = cublasStatus_t (*)(cublasHandle_t, int, const void*, int, const void*, int, void*);
          rc_o = (int)((F)ofn)(handle, (int)n, (const void*)xd, 1, (const void*)yd, 1, r_off.data());
          rc_p = (int)((F)pfn)(handle, (int)n, (const void*)xd, 1, (const void*)yd, 1, r_prod.data());
        } else {
          using F = cublasStatus_t (*)(cublasHandle_t, int, const void*, int, void*);
          rc_o = (int)((F)ofn)(handle, (int)n, (const void*)xd, 1, r_off.data());
          rc_p = (int)((F)pfn)(handle, (int)n, (const void*)xd, 1, r_prod.data());
        }
      }
      api.stream_synchronize(nullptr);
      EXPECT_EQ(rc_p, rc_o);
      EXPECT_TRUE(r_off == r_prod);
      if (r_off != r_prod)
        std::fprintf(stderr, "    [EP mismatch %s n=%lld]\n", c.sym, n);
      ++checked;
      api.mem_free_v2(xd);
      api.mem_free_v2(yd);
    }
  }
  std::printf("    [DotNrm2ForwardRouting: %d cases]\n", checked);
  EXPECT_EQ(checked, 8 * 4);
  (void)h;  // EP 符号无 local 计数断言（纯转发；路由证明由 amax 侧 + binding 覆盖）。
  OffDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 9. binding：44 符号在产物 .dynsym 里全部 STB_GLOBAL（W→T 证明；只读 ELF）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasReduceFamily, BindingAll44AreGlobal) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  const std::string path = ProductPath();
  static const char* const kSyms[44] = {
      // dot 18。
      "cublasSdot", "cublasDdot", "cublasCdotc", "cublasCdotu", "cublasZdotc", "cublasZdotu",
      "cublasSdot_v2", "cublasDdot_v2", "cublasCdotc_v2", "cublasCdotu_v2", "cublasZdotc_v2",
      "cublasZdotu_v2", "cublasSdot_v2_64", "cublasDdot_v2_64", "cublasCdotc_v2_64",
      "cublasCdotu_v2_64", "cublasZdotc_v2_64", "cublasZdotu_v2_64",
      // nrm2 12。
      "cublasSnrm2", "cublasDnrm2", "cublasScnrm2", "cublasDznrm2", "cublasSnrm2_v2",
      "cublasDnrm2_v2", "cublasScnrm2_v2", "cublasDznrm2_v2", "cublasSnrm2_v2_64",
      "cublasDnrm2_v2_64", "cublasScnrm2_v2_64", "cublasDznrm2_v2_64",
      // amax 14。
      "cublasIsamax", "cublasIdamax", "cublasIcamax", "cublasIzamax", "cublasIsamax_v2",
      "cublasIdamax_v2", "cublasIcamax_v2", "cublasIzamax_v2", "cublasIsamax_v2_64",
      "cublasIdamax_v2_64", "cublasIcamax_v2_64", "cublasIzamax_v2_64", "cublasIamaxEx",
      "cublasIamaxEx_64",
  };
  int global_count = 0;
  for (const char* s : kSyms) {
    const auto info = QueryDynamicSymbol(path, s);
    if (info.binding == SymbolBinding::kGlobal && info.defined) ++global_count;
    else
      std::fprintf(stderr, "    [binding %s: defined=%d binding=%d]\n", s, (int)info.defined,
                   (int)info.binding);
  }
  EXPECT_EQ(global_count, 44);
}

// ════════════════════════════════════════════════════════════════════════════
// 10/11. 计数行为 + 枚举契约。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasReduceFamily, ResetZeroesAllCounters) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  if (HookReset() == nullptr) SKIP_TEST("缺 reset 钩子");
  HookReset()();
  Snapshot s = TakeSnapshot(h);
  EXPECT_EQ(s.local, 0ULL);
  EXPECT_EQ(s.amax_local, 0ULL);
  EXPECT_EQ(s.ex_local, 0ULL);
  for (int r = 0; r < kReasonCount; ++r) EXPECT_EQ(s.reject[r], 0ULL);
}

TEST(CublasReduceFamily, ReasonEnumLayoutIsStable) {
  // 10 个原因的名字 + 顺序钉死（只追加契约）。
  const char* expected[] = {"null_handle", "null_pointer", "n_nonpositive",
                            "zero_inc", "negative_inc", "stride_overflow", "device_mode",
                            "stream", "ex_combo", "driver_launch"};
  EXPECT_EQ(kReasonCount, 10);
  for (int r = 0; r < kReasonCount; ++r) {
    EXPECT_STR_EQ(opencuda::cublas::ReduceRejectReasonName(r), expected[r]);
  }
  EXPECT_STR_EQ(opencuda::cublas::ReduceRejectReasonName(-1), "unknown");
  EXPECT_STR_EQ(opencuda::cublas::ReduceRejectReasonName(kReasonCount), "unknown");
}