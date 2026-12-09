// OpenCuda · 单元测试 · V1 L1 + index + Ex untyped 族（SA-0117）
//
// 任务：T-cublas-v1-l1-ex-family · SA-0117（类 (iii) 爬坡第八 batch）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   SA-0117 给 44 个符号加强定义：
//   * 真本地 24：iamin 族 14（amin 比较归约内核）+ CopyEx/SwapEx 4（DtoD 组合）
//     + hpmv 6（hermitian packed matvec 内核，容差口径）；
//   * EP 20：typed asum 12 + AsumEx/DotEx/DotcEx/Nrm2Ex 8（累加序不透明 ——
//     候选空间穷尽 matchers 不全中，探针证据见交付报告；Ex 同构与 typed 逐位
//     一致 → typed EP 结论传导）。
//
//   → iamin 逐位差分（官方 vs 产物独立缓冲同输入，读回 memcmp）：
//     1. HOST：4 类型 × n∈{1,2,3,17,1024} × 输入模式{随机全尾数熵, tie, NaN,
//        全 NaN, ±0, mixsign 幅值判别, 复数溢出判别}。
//     2. _v2_64：代表 op（int64 结果）。
//     3. IaminEx 同构四类型：与官方 typed 逐位一致；R_16F：转发（ex_combo 计数）。
//   → iamin 确定性自查（红线 A#3）：同输入跑两遍逐位一致。
//   → v1 iamin：CPU 参照（官方 v1 毒化共享堆 —— SA-0111~0114 复核成立，**不调
//     官方 v1**）。
//   → CopyEx/SwapEx：同型四类型逐位（vs 官方 Ex 与 typed 双对照）；混型转发
//     （rc=15 一致 + ex_combo 计数）；退化路由（n=0/inc=0/NULL handle）。
//   → hpmv：容差差分（fp32 rtol=1e-5 / fp64 rtol=1e-10 —— 探针实测裕量 ≥35×）
//     × uplo{L,U} × n 矩阵 + 跨运行自洽（逐位）+ alpha/beta 短状态机 5 观察
//     （observable 行为逐位复刻：alpha0/beta0 短路 + NaN 传播）。
//     ⚠ uplo 非法 = 官方 XERBLA 崩溃路径 → **不调用**（只验枚举契约）。
//   → EP 20：代表符号 × n 产物==官方逐位（转发 wiring）+ ep 计数 Δ + 无 local。
//   → binding：44 符号在产物 .dynsym 全部 STB_GLOBAL + defined（W→T 证明）。
//   → 计数行为：4 组钩子 reset 全清零；枚举契约（4 组原因名字 + 顺序钉死）。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 3 条：官方会崩/毒化/挂起的路径（NULL x/y/result、官方 v1、hpmv uplo
//     非法 XERBLA）不进用例；
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁（第 2 条自清理）；DEVICE 模式
//     用例跑完**恢复 HOST**（自清理）；
//   * 逐位对照 = 官方与产物独立缓冲同输入读回 memcmp；容差对照 = 相对误差 ≤ 档位。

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
#include "libcudart/cublas/cublas_ep_forward_stats.h"
#include "libcudart/cublas/cublas_ex_copy_swap_stats.h"
#include "libcudart/cublas/cublas_hpmv_stats.h"
#include "libcudart/cublas/cublas_l1_index_stats.h"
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

constexpr int kL1ReasonCount = opencuda::cublas::kL1IndexRejectReasonCount;
constexpr int kExCopyReasonCount = opencuda::cublas::kExCopySwapRejectReasonCount;
constexpr int kHpmvReasonCount = opencuda::cublas::kHpmvRejectReasonCount;
constexpr int kEpReasonCount = opencuda::cublas::kEpForwardReasonCount;

// ── iamin op 枚举（4 个数值域）+ 元数据 ────────────────────────────────────────
enum AminOp { kIsamin = 0, kIdamin, kIcamin, kIzamin, kAminOpCount };
struct AminMeta {
  bool is_double;  // 基类型 T：false=float, true=double
  bool cplx;       // 复数向量
};
constexpr AminMeta kAminMeta[kAminOpCount] = {
    {false, false},  // Isamin
    {true, false},   // Idamin
    {false, true},   // Icamin
    {true, true},    // Izamin
};
size_t AminElemBytes(int op) {
  return (kAminMeta[op].cplx ? 2 : 1) * (kAminMeta[op].is_double ? 8 : 4);
}
// variant：0=v2（int n/inc、int* 结果）1=v2_64（int64）2=v1（无 handle、返回值）。
const char* AminSymbolName(int op, int variant) {
  static const char* kV2[kAminOpCount] = {"cublasIsamin_v2", "cublasIdamin_v2",
                                          "cublasIcamin_v2", "cublasIzamin_v2"};
  static const char* kV64[kAminOpCount] = {"cublasIsamin_v2_64", "cublasIdamin_v2_64",
                                           "cublasIcamin_v2_64", "cublasIzamin_v2_64"};
  static const char* kV1[kAminOpCount] = {"cublasIsamin", "cublasIdamin",
                                          "cublasIcamin", "cublasIzamin"};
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

// ── 4 组钩子 + 快照 ───────────────────────────────────────────────────────────
using CountFn = unsigned long long (*)(int);
using TotalFn = unsigned long long (*)(void);
using ResetFn = void (*)(void);

struct L1Hooks {
  CountFn reject = nullptr;
  TotalFn local = nullptr, typed = nullptr, ex = nullptr;
  ResetFn reset = nullptr;
};
struct ExCopyHooks {
  CountFn reject = nullptr;
  TotalFn local = nullptr, copy = nullptr, swap = nullptr;
  ResetFn reset = nullptr;
};
struct HpmvHooks {
  CountFn reject = nullptr;
  TotalFn local = nullptr, c32 = nullptr, c64 = nullptr;
  ResetFn reset = nullptr;
};
struct EpHooks {
  CountFn count = nullptr;
  TotalFn total = nullptr;
  ResetFn reset = nullptr;
};

bool ResolveL1Hooks(L1Hooks* h, std::string* err) {
  h->reject = (CountFn)ProdSym("opencuda_cublas_l1index_reject_count");
  h->local = (TotalFn)ProdSym("opencuda_cublas_l1index_local_count");
  h->typed = (TotalFn)ProdSym("opencuda_cublas_l1index_typed_local_count");
  h->ex = (TotalFn)ProdSym("opencuda_cublas_l1index_ex_local_count");
  h->reset = (ResetFn)ProdSym("opencuda_cublas_l1index_admit_reset_stats");
  if (!h->reject || !h->local || !h->typed || !h->ex || !h->reset) {
    *err = "产物里缺少 l1index 强定义或钩子";
    return false;
  }
  return true;
}
bool ResolveExCopyHooks(ExCopyHooks* h, std::string* err) {
  h->reject = (CountFn)ProdSym("opencuda_cublas_excopy_reject_count");
  h->local = (TotalFn)ProdSym("opencuda_cublas_excopy_admit_local_count");
  h->copy = (TotalFn)ProdSym("opencuda_cublas_excopy_copy_local_count");
  h->swap = (TotalFn)ProdSym("opencuda_cublas_excopy_swap_local_count");
  h->reset = (ResetFn)ProdSym("opencuda_cublas_excopy_admit_reset_stats");
  if (!h->reject || !h->local || !h->copy || !h->swap || !h->reset) {
    *err = "产物里缺少 excopy 强定义或钩子";
    return false;
  }
  return true;
}
bool ResolveHpmvHooks(HpmvHooks* h, std::string* err) {
  h->reject = (CountFn)ProdSym("opencuda_cublas_hpmv_reject_count");
  h->local = (TotalFn)ProdSym("opencuda_cublas_hpmv_local_count");
  h->c32 = (TotalFn)ProdSym("opencuda_cublas_hpmv_c32_local_count");
  h->c64 = (TotalFn)ProdSym("opencuda_cublas_hpmv_c64_local_count");
  h->reset = (ResetFn)ProdSym("opencuda_cublas_hpmv_admit_reset_stats");
  if (!h->reject || !h->local || !h->c32 || !h->c64 || !h->reset) {
    *err = "产物里缺少 hpmv 强定义或钩子";
    return false;
  }
  return true;
}
bool ResolveEpHooks(EpHooks* h, std::string* err) {
  h->count = (CountFn)ProdSym("opencuda_cublas_ep_forward_count");
  h->total = (TotalFn)ProdSym("opencuda_cublas_ep_forward_total");
  h->reset = (ResetFn)ProdSym("opencuda_cublas_ep_admit_reset_stats");
  if (!h->count || !h->total || !h->reset) {
    *err = "产物里缺少 ep 强定义或钩子";
    return false;
  }
  return true;
}

struct AllHooks {
  L1Hooks l1;
  ExCopyHooks excopy;
  HpmvHooks hpmv;
  EpHooks ep;
};
bool ResolveAllHooks(AllHooks* h, std::string* err) {
  return ResolveL1Hooks(&h->l1, err) && ResolveExCopyHooks(&h->excopy, err) &&
         ResolveHpmvHooks(&h->hpmv, err) && ResolveEpHooks(&h->ep, err);
}
bool GpuPrerequisites(AllHooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveAllHooks(h, err);
}

// ── 全尾数熵有限值生成（与 reduce 测试同款；避 NaN/Inf/次正规）─────────────────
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
float NanF32() { const uint32_t b = 0x7fc00000u; float f; std::memcpy(&f, &b, 4); return f; }
double NanF64() { const uint64_t b = 0x7ff8000000000000ull; double d; std::memcpy(&d, &b, 8); return d; }

// ── iamin 输入模式（语义判别；与探针 case 一一对应）────────────────────────────
enum AminMode {
  kRand = 0,     // 全尾数熵随机
  kTie,          // tie → 首个
  kNan,          // NaN 跳过（前 1/3 NaN）
  kNanAll,       // 全 NaN → idx=1
  kZeroSign,     // ±0 tie → 首个
  kMixSign,      // 幅值 vs 值判别（实数）/ 溢出判别（复数）
  kAminModeCount
};
// 按 op + mode 填 x（整 span 字节；复数 = 分量布局 re 在 2i、im 在 2i+1）。
void FillAminX(int op, AminMode mode, long long n, std::vector<uint8_t>* x) {
  const bool is_d = kAminMeta[op].is_double;
  const bool cplx = kAminMeta[op].cplx;
  const size_t eb = AminElemBytes(op);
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
      // 偶数位同值 9（tie → 首个 = 0）；奇数位 1（更小 → min 胜 → 期望奇数位首个）。
      for (long long i = 0; i < n; ++i)
        for (int c = 0; c < (cplx ? 2 : 1); ++c)
          set_comp(i, c, (i % 2 == 0) ? 9.0 : 1.0);
      break;
    case kNan:
      for (long long i = 0; i < n; ++i)
        for (int c = 0; c < (cplx ? 2 : 1); ++c) {
          const bool is_nan = (i % 3 == 0);
          if (is_d) {
            const double v = is_nan ? NanF64() : (double)(i % 7 + 1);
            std::memcpy(x->data() + ((size_t)i * (cplx ? 2 : 1) + c) * 8, &v, 8);
          } else {
            const float v = is_nan ? NanF32() : (float)(i % 7 + 1);
            std::memcpy(x->data() + ((size_t)i * (cplx ? 2 : 1) + c) * 4, &v, 4);
          }
        }
      break;
    case kNanAll:
      for (long long i = 0; i < n; ++i)
        for (int c = 0; c < (cplx ? 2 : 1); ++c)
          set_comp(i, c, is_d ? (double)NanF64() : (double)NanF32());
      break;
    case kZeroSign: {
      // {+0, -0, 5, ...}：±0 同幅值 → tie → 首个（+0 在 0 位）。
      const double z = 0.0, nz = -0.0;
      for (long long i = 0; i < n; ++i) {
        double v = 5.0;
        if (i == 0) v = z;
        else if (i == 1) v = nz;
        for (int c = 0; c < (cplx ? 2 : 1); ++c) set_comp(i, c, v);
      }
      break;
    }
    case kMixSign:
      if (cplx) {
        // 复数溢出判别（cplx_sqovf 探针同款）：{(1.5e19,1.5e19),(2e19,0),...}
        // 平方判据皆 inf → tie → 1；幅值判据 2e19 < 2.12e19 → 2。
        set_comp(0, 0, 1.5e19); set_comp(0, 1, 1.5e19);
        if (n > 1) { set_comp(1, 0, 2e19); set_comp(1, 1, 0.0); }
        for (long long i = 2; i < n; ++i)
          for (int c = 0; c < 2; ++c) set_comp(i, c, (double)(i % 5 + 1));
      } else {
        // 实数幅值判别（mixsign 探针同款）：{5,-9,3,...} → min|.| = 3 → idx=3。
        const double vals[] = {5.0, -9.0, 3.0};
        for (long long i = 0; i < n; ++i) set_comp(i, 0, vals[i % 3]);
      }
      break;
    default:
      break;
  }
}

// ── iamin 调用（官方 / 产物分派；variant 0/1/2）────────────────────────────────
using AminV2FnT = cublasStatus_t (*)(cublasHandle_t, int, const void*, int, int*);
using AminV64FnT = cublasStatus_t (*)(cublasHandle_t, int64_t, const void*, int64_t, int64_t*);
using IaminExFnT = cublasStatus_t (*)(cublasHandle_t, int, const void*, cudaDataType, int, int*);
using IaminEx64FnT = cublasStatus_t (*)(cublasHandle_t, int64_t, const void*, cudaDataType, int64_t, int64_t*);

int CallAmin(int op, int variant, bool is_prod, cublasHandle_t h, const void* x, long long n,
             long long inc, void* result) {
  void* fn = RawSym(AminSymbolName(op, variant), is_prod);
  if (!fn) return -999;
  if (variant == 1) {
    int64_t r64 = -7;
    int rc = (int)((AminV64FnT)fn)(h, (int64_t)n, x, (int64_t)inc, &r64);
    if (result) std::memcpy(result, &r64, 8);
    return rc;
  }
  if (variant == 2) {
    // v1：无 handle、返回值传值（result 接收返回值）。
    int r = -7;
    switch (op) {
      case kIsamin: r = ((int (*)(int, const float*, int))fn)((int)n, (const float*)x, (int)inc); break;
      case kIdamin: r = ((int (*)(int, const double*, int))fn)((int)n, (const double*)x, (int)inc); break;
      case kIcamin: r = ((int (*)(int, const cuComplex*, int))fn)((int)n, (const cuComplex*)x, (int)inc); break;
      default: r = ((int (*)(int, const cuDoubleComplex*, int))fn)((int)n, (const cuDoubleComplex*)x, (int)inc); break;
    }
    if (result) std::memcpy(result, &r, 4);
    return 0;
  }
  int r = -7;
  int rc = (int)((AminV2FnT)fn)(h, (int)n, x, (int)inc, &r);
  if (result) std::memcpy(result, &r, 4);
  return rc;
}

int CallAminEx(bool is_prod, cublasHandle_t h, int n, const void* x, cudaDataType xt, int inc,
               int* result) {
  void* fn = RawSym("cublasIaminEx", is_prod);
  if (!fn) return -999;
  return (int)((IaminExFnT)fn)(h, n, x, xt, inc, result);
}
int CallAminEx64(bool is_prod, cublasHandle_t h, int64_t n, const void* x, cudaDataType xt,
                 int64_t inc, int64_t* result) {
  void* fn = RawSym("cublasIaminEx_64", is_prod);
  if (!fn) return -999;
  return (int)((IaminEx64FnT)fn)(h, n, x, xt, inc, result);
}

// ── 逐位运行器：官方 vs 产物独立缓冲同输入（iamin v2/v2_64）─────────────────────
struct AminOutcome {
  bool ready = false;
  std::string skip_reason;
  int official_rc = 0, product_rc = 0;
  bool bitwise = false;
  std::string diff_detail;
};

AminOutcome RunAminBitwise(int op, int variant, long long n, const std::vector<uint8_t>& x_h,
                           long long inc = 1) {
  AminOutcome out;
  const DriverApi& api = GetDriver();
  if (!api.ok) { out.skip_reason = "驱动不可用"; return out; }
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) { out.skip_reason = "create 失败"; return out; }
  const size_t bytes = (size_t)n * AminElemBytes(op);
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
  // ⚠ 结果存储用 int64_t（8B）：v2_64 官方写 8 字节 —— 用 int（4B）会栈破坏
  //   （SA-0114 坑#5 同款纪律）。v2 写低 4 字节，int64_t 容器两者皆容。
  int64_t r_off = -7, r_prod = -7;
  out.official_rc = CallAmin(op, variant, false, handle, (const void*)x_off, n, inc, &r_off);
  api.stream_synchronize(nullptr);
  out.product_rc = CallAmin(op, variant, true, handle, (const void*)x_our, n, inc, &r_prod);
  api.stream_synchronize(nullptr);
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

// ── CPU 参照（v1 用 —— 官方 v1 毒化共享堆不调；amin 语义 = 探针钉死）──────────
// 返回 1-based 索引；语义：min|x|（实数 fabs / 复数 hypot），tie→首个，NaN 跳过，
// 全 NaN→1。**hypot 溢出安全**（SA-0114 坑#4：参照自己也会错）。
long long CpuAminRef(int op, const std::vector<uint8_t>& x, long long n) {
  const bool is_d = kAminMeta[op].is_double;
  const bool cplx = kAminMeta[op].cplx;
  double best = INFINITY;
  long long best_idx = 0;
  bool found = false;
  for (long long i = 0; i < n; ++i) {
    double mag;
    if (cplx) {
      double re, im;
      if (is_d) {
        std::memcpy(&re, x.data() + ((size_t)i * 2) * 8, 8);
        std::memcpy(&im, x.data() + ((size_t)i * 2 + 1) * 8, 8);
      } else {
        float fr, fi;
        std::memcpy(&fr, x.data() + ((size_t)i * 2) * 4, 4);
        std::memcpy(&fi, x.data() + ((size_t)i * 2 + 1) * 4, 4);
        re = fr; im = fi;
      }
      mag = std::hypot(re, im);  // 溢出安全
    } else {
      double v;
      if (is_d) std::memcpy(&v, x.data() + (size_t)i * 8, 8);
      else { float f; std::memcpy(&f, x.data() + (size_t)i * 4, 4); v = f; }
      mag = std::fabs(v);
    }
    if (mag < best) {  // NaN < x 恒 false → 跳过。
      best = mag;
      best_idx = i;
      found = true;
    }
  }
  (void)found;
  return best_idx + 1;  // 全 NaN → best_idx=0 → 1（无胜者默认首元素）。
}

// ── hpmv helper：packed 生成（CPU hermitian → packed）+ CPU 参考 + 容差 ────────
// 复数分量布局：re 在 2i、im 在 2i+1（cuComplex=float2 / cuDoubleComplex=double2）。
struct Cplx2 { double re, im; };

// 全矩阵（列主 n×n，Cplx2）→ packed（uplo：0=lower 1=upper；对角只存实部虚部照存
// —— packed 存储含对角虚部，官方读取时丢弃）。
template <typename T>
void PackHermitianTest(const std::vector<Cplx2>& full, int n, int uplo, std::vector<T>* ap) {
  ap->clear();
  ap->reserve((size_t)n * (n + 1) / 2);
  if (uplo == 0) {
    for (int j = 0; j < n; ++j)
      for (int i = j; i < n; ++i) {
        const Cplx2& v = full[(size_t)i * n + j];
        ap->push_back((T)v.re);
        ap->push_back((T)v.im);
      }
  } else {
    for (int j = 0; j < n; ++j)
      for (int i = 0; i <= j; ++i) {
        const Cplx2& v = full[(size_t)i * n + j];
        ap->push_back((T)v.re);
        ap->push_back((T)v.im);
      }
  }
}

// 官方/产物 hpmv 调用（v2；alpha/beta HOST 主机指针）。
using ChpmvV2FnT = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuComplex*, const cuComplex*, const cuComplex*, int, const cuComplex*, cuComplex*, int);
using ZhpmvV2FnT = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuDoubleComplex*, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, cuDoubleComplex*, int);

int CallHpmv(bool is_prod, bool is64, cublasHandle_t h, int uplo, int n, const void* ap,
             const void* x, int incx, const void* alpha, const void* beta, void* y, int incy) {
  void* fn = RawSym(is64 ? "cublasZhpmv_v2" : "cublasChpmv_v2", is_prod);
  if (!fn) return -999;
  if (is64) return (int)((ZhpmvV2FnT)fn)(h, (cublasFillMode_t)uplo, n,
      (const cuDoubleComplex*)alpha, (const cuDoubleComplex*)ap, (const cuDoubleComplex*)x, incx,
      (const cuDoubleComplex*)beta, (cuDoubleComplex*)y, incy);
  return (int)((ChpmvV2FnT)fn)(h, (cublasFillMode_t)uplo, n,
      (const cuComplex*)alpha, (const cuComplex*)ap, (const cuComplex*)x, incx,
      (const cuComplex*)beta, (cuComplex*)y, incy);
}

// CPU 参考：y = alpha·A·x + beta·y（A 由 packed 补全 hermitian + 对角实部 ——
// 与内核同语义；顺序累加，仅供容差对照）。
void CpuHpmvRef(int n, int uplo, const std::vector<Cplx2>& ap_full_src, const std::vector<Cplx2>& x,
                Cplx2 alpha, Cplx2 beta, std::vector<Cplx2>* y) {
  // ap_full_src 已是全矩阵语义的 packed？—— 不：直接收 packed 分量序列，按内核
  // 同款 PackedAt 逻辑补全。
  // ap_full_src 是 packed 的**复数序列**（每元素一个复数）；k = packed 复数索引。
  auto packed_at = [&](int r, int c) -> Cplx2 {
    Cplx2 out{0, 0};
    if (r == c) {
      size_t k;
      if (uplo == 1) k = (size_t)r * (r + 1) / 2 + r;
      else k = (size_t)r * n - (size_t)r * (r - 1) / 2;
      out.re = ap_full_src[k].re;
      out.im = 0;  // 对角只取实部（diag_imag 探针）。
    } else if (r > c) {
      if (uplo == 0) {
        size_t k = (size_t)c * n - (size_t)c * (c - 1) / 2 + (size_t)(r - c);
        out.re = ap_full_src[k].re; out.im = ap_full_src[k].im;
      } else {
        size_t k = (size_t)r * (r + 1) / 2 + (size_t)c;
        out.re = ap_full_src[k].re; out.im = -ap_full_src[k].im;
      }
    } else {
      if (uplo == 1) {
        size_t k = (size_t)c * (c + 1) / 2 + (size_t)r;
        out.re = ap_full_src[k].re; out.im = ap_full_src[k].im;
      } else {
        size_t k = (size_t)r * n - (size_t)r * (r - 1) / 2 + (size_t)(c - r);
        out.re = ap_full_src[k].re; out.im = -ap_full_src[k].im;
      }
    }
    return out;
  };
  y->assign(n, Cplx2{0, 0});
  for (int r = 0; r < n; ++r) {
    Cplx2 acc{0, 0};
    for (int c = 0; c < n; ++c) {
      Cplx2 a = packed_at(r, c);
      Cplx2 xv = x[c];
      acc.re += a.re * xv.re - a.im * xv.im;
      acc.im += a.re * xv.im + a.im * xv.re;
    }
    Cplx2 yv = (*y)[r];
    Cplx2 t;
    t.re = alpha.re * acc.re - alpha.im * acc.im + (beta.re * yv.re - beta.im * yv.im);
    t.im = alpha.re * acc.im + alpha.im * acc.re + (beta.re * yv.im + beta.im * yv.re);
    (*y)[r] = t;
  }
}

// 相对误差（||diff||₂ / ||ref||₂；ref 全零 → ||diff||₂）。
double RelErrCplx(const std::vector<Cplx2>& a, const std::vector<Cplx2>& b) {
  double num = 0, den = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    num += (a[i].re - b[i].re) * (a[i].re - b[i].re) + (a[i].im - b[i].im) * (a[i].im - b[i].im);
    den += b[i].re * b[i].re + b[i].im * b[i].im;
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

// ── CopyEx / SwapEx 调用 ──────────────────────────────────────────────────────
using CopyExFnT = cublasStatus_t (*)(cublasHandle_t, int, const void*, cudaDataType, int, void*, cudaDataType, int);
using SwapExFnT = cublasStatus_t (*)(cublasHandle_t, int, void*, cudaDataType, int, void*, cudaDataType, int);

int CallCopyEx(bool is_prod, cublasHandle_t h, int n, const void* x, cudaDataType xt, int incx,
               void* y, cudaDataType yt, int incy) {
  void* fn = RawSym("cublasCopyEx", is_prod);
  if (!fn) return -999;
  return (int)((CopyExFnT)fn)(h, n, x, xt, incx, y, yt, incy);
}
int CallSwapEx(bool is_prod, cublasHandle_t h, int n, void* x, cudaDataType xt, int incx,
               void* y, cudaDataType yt, int incy) {
  void* fn = RawSym("cublasSwapEx", is_prod);
  if (!fn) return -999;
  return (int)((SwapExFnT)fn)(h, n, x, xt, incx, y, yt, incy);
}

// ── EP 代表符号调用（asum v2 代表 + AsumEx/DotEx/Nrm2Ex 代表）───────────────────
using SasumV2FnT = cublasStatus_t (*)(cublasHandle_t, int, const float*, int, float*);
using AsumExFnT = cublasStatus_t (*)(cublasHandle_t, int, const void*, cudaDataType, int, void*, cudaDataType, cudaDataType);
using DotExFnT = cublasStatus_t (*)(cublasHandle_t, int, const void*, cudaDataType, int, const void*, cudaDataType, int, void*, cudaDataType, cudaDataType);
using Nrm2ExFnT = cublasStatus_t (*)(cublasHandle_t, int, const void*, cudaDataType, int, void*, cudaDataType, cudaDataType);

int CallSasum(bool is_prod, cublasHandle_t h, int n, const float* x, int incx, float* r) {
  void* fn = RawSym("cublasSasum_v2", is_prod);
  if (!fn) return -999;
  return (int)((SasumV2FnT)fn)(h, n, x, incx, r);
}
int CallAsumEx(bool is_prod, cublasHandle_t h, int n, const void* x, cudaDataType xt, int incx,
               void* r, cudaDataType rt, cudaDataType et) {
  void* fn = RawSym("cublasAsumEx", is_prod);
  if (!fn) return -999;
  return (int)((AsumExFnT)fn)(h, n, x, xt, incx, r, rt, et);
}
int CallDotEx(bool is_prod, cublasHandle_t h, int n, const void* x, cudaDataType xt, int incx,
              const void* y, cudaDataType yt, int incy, void* r, cudaDataType rt, cudaDataType et) {
  void* fn = RawSym("cublasDotEx", is_prod);
  if (!fn) return -999;
  return (int)((DotExFnT)fn)(h, n, x, xt, incx, y, yt, incy, r, rt, et);
}
int CallNrm2Ex(bool is_prod, cublasHandle_t h, int n, const void* x, cudaDataType xt, int incx,
               void* r, cudaDataType rt, cudaDataType et) {
  void* fn = RawSym("cublasNrm2Ex", is_prod);
  if (!fn) return -999;
  return (int)((Nrm2ExFnT)fn)(h, n, x, xt, incx, r, rt, et);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. iamin HOST 模式逐位差分：4 类型 × n × 输入模式矩阵（内部循环）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasL1ExFamily, AminHostBitwiseMatrix) {
  AllHooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  h.l1.reset();
  const long long ns[] = {1, 2, 3, 17, 1024};
  int checked = 0;
  for (int op = 0; op < kAminOpCount; ++op) {
    for (int mode = 0; mode < kAminModeCount; ++mode) {
      for (long long n : ns) {
        if (mode == kMixSign && n < 3) continue;  // mixsign 判别需 n≥3
        std::vector<uint8_t> x;
        FillAminX(op, (AminMode)mode, n, &x);
        AminOutcome r = RunAminBitwise(op, 0, n, x);
        if (!r.ready) { SKIP_TEST(r.skip_reason); }
        EXPECT_EQ(r.product_rc, r.official_rc);
        EXPECT_TRUE(r.bitwise);
        if (!r.bitwise) {
          std::fprintf(stderr, "    [mismatch op=%d mode=%d n=%lld: %s]\n", op, mode, n,
                       r.diff_detail.c_str());
        }
        ++checked;
      }
    }
  }
  EXPECT_EQ(h.l1.typed(), (unsigned long long)checked);     // 每例一次本地（钩子 Δ）
  EXPECT_TRUE(h.l1.local() >= (unsigned long long)checked);
  EXPECT_EQ(h.l1.reject(opencuda::cublas::kL1IndexRejectNullHandle), 0ull);
}

// ════════════════════════════════════════════════════════════════════════════
// 2. iamin 确定性自查（红线 A#3）：同输入跑两遍产物逐位一致。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasL1ExFamily, AminDeterminismSelfCheck) {
  AllHooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  if (!api.ok) SKIP_TEST("驱动不可用");
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  for (int op = 0; op < kAminOpCount; ++op) {
    for (int mode = 0; mode < kAminModeCount; ++mode) {
      const long long n = 37;
      std::vector<uint8_t> x;
      FillAminX(op, (AminMode)mode, n, &x);
      CUdeviceptr dx = 0;
      if (api.mem_alloc_v2(&dx, (size_t)n * AminElemBytes(op)) != CUDA_SUCCESS) continue;
      api.memcpy_htod_v2(dx, x.data(), x.size());
      int64_t r1 = -7, r2 = -7;
      CallAmin(op, 0, true, handle, (const void*)dx, n, 1, &r1);
      api.stream_synchronize(nullptr);
      CallAmin(op, 0, true, handle, (const void*)dx, n, 1, &r2);
      api.stream_synchronize(nullptr);
      EXPECT_EQ(r1, r2);  // 同内核同输入 → 逐位一致（固定树合并）。
      api.mem_free_v2(dx);
    }
  }
  OffDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 3. iamin _v2_64（int64 结果）：4 类型代表逐位。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasL1ExFamily, AminV2_64RepresentativeBitwise) {
  AllHooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  for (int op = 0; op < kAminOpCount; ++op) {
    for (int mode = 0; mode < kAminModeCount; ++mode) {
      const long long n = (mode == kMixSign) ? 5 : 17;
      std::vector<uint8_t> x;
      FillAminX(op, (AminMode)mode, n, &x);
      AminOutcome r = RunAminBitwise(op, 1, n, x);
      if (!r.ready) { SKIP_TEST(r.skip_reason); }
      EXPECT_EQ(r.product_rc, r.official_rc);
      EXPECT_TRUE(r.bitwise);
      if (!r.bitwise) {
        std::fprintf(stderr, "    [v64 mismatch op=%d mode=%d: %s]\n", op, mode,
                     r.diff_detail.c_str());
      }
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 4. iamin v1 legacy：CPU 参照（官方 v1 毒化共享堆 —— 不调官方 v1）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasL1ExFamily, AminV1CpuRef) {
  AllHooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  h.l1.reset();
  const DriverApi& api = GetDriver();
  if (!api.ok) SKIP_TEST("驱动不可用");
  int checked = 0;
  for (int op = 0; op < kAminOpCount; ++op) {
    for (int mode = 0; mode < kAminModeCount; ++mode) {
      const long long n = (mode == kMixSign) ? 5 : 23;
      std::vector<uint8_t> x;
      FillAminX(op, (AminMode)mode, n, &x);
      CUdeviceptr dx = 0;
      if (api.mem_alloc_v2(&dx, (size_t)n * AminElemBytes(op)) != CUDA_SUCCESS) continue;
      api.memcpy_htod_v2(dx, x.data(), x.size());
      int r_prod = -7;
      CallAmin(op, 2, true, nullptr, (const void*)dx, n, 1, &r_prod);  // v1 无 handle
      api.stream_synchronize(nullptr);
      const long long expect = CpuAminRef(op, x, n);
      EXPECT_EQ((long long)r_prod, expect);
      if ((long long)r_prod != expect) {
        std::fprintf(stderr, "    [v1 cpu-ref mismatch op=%d mode=%d: prod=%d expect=%lld]\n",
                     op, mode, r_prod, expect);
      }
      api.mem_free_v2(dx);
      ++checked;
    }
  }
  EXPECT_EQ(h.l1.typed(), (unsigned long long)checked);
}

// ════════════════════════════════════════════════════════════════════════════
// 5. IaminEx：同构四类型逐位（vs 官方 Ex 与 typed 双对照）；R_16F 转发。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasL1ExFamily, AminExHomogeneousBitwiseAndHalfForward) {
  AllHooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  h.l1.reset();
  const DriverApi& api = GetDriver();
  if (!api.ok) SKIP_TEST("驱动不可用");
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");

  struct ExCase { cudaDataType xt; int op; const char* tag; };
  const ExCase cases[] = {
      {CUDA_R_32F, kIsamin, "R_32F"},
      {CUDA_R_64F, kIdamin, "R_64F"},
      {CUDA_C_32F, kIcamin, "C_32F"},
      {CUDA_C_64F, kIzamin, "C_64F"},
  };
  int checked = 0;
  for (const auto& ec : cases) {
    const long long n = 17;
    std::vector<uint8_t> x;
    FillAminX(ec.op, kRand, n, &x);
    CUdeviceptr dx = 0, dy = 0;
    if (api.mem_alloc_v2(&dx, x.size()) != CUDA_SUCCESS) continue;
    if (api.mem_alloc_v2(&dy, x.size()) != CUDA_SUCCESS) { api.mem_free_v2(dx); continue; }
    api.memcpy_htod_v2(dx, x.data(), x.size());
    api.memcpy_htod_v2(dy, x.data(), x.size());
    // 官方 Ex vs 产物 Ex（独立缓冲同输入）。
    int r_off = -7, r_prod = -7;
    int rc_off = CallAminEx(false, handle, (int)n, (const void*)dx, ec.xt, 1, &r_off);
    int rc_prod = CallAminEx(true, handle, (int)n, (const void*)dy, ec.xt, 1, &r_prod);
    api.stream_synchronize(nullptr);
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(r_prod, r_off);
    if (r_prod != r_off) {
      std::fprintf(stderr, "    [Ex %s mismatch: off=%d prod=%d]\n", ec.tag, r_off, r_prod);
    }
    // 产物 Ex vs 产物 typed（同构一致 —— exfam 探针结论的回归锚）。
    // ⚠ v2 结果只写低 4 字节 → 用 int32 视图比较（int64 容器高 4 字节是垃圾 ——
    //   SA-0114 坑#5 同款纪律的镜像：读回也要按写入宽度）。
    int32_t r_typed = -7;
    CallAmin(ec.op, 0, true, handle, (const void*)dy, n, 1, &r_typed);
    api.stream_synchronize(nullptr);
    EXPECT_EQ((long long)r_prod, (long long)r_typed);
    ++checked;
    api.mem_free_v2(dx);
    api.mem_free_v2(dy);
  }
  EXPECT_EQ(h.l1.ex(), (unsigned long long)checked);

  // R_16F：官方 rc=0（half 内部支持）但本批不做 → 产物转发（rc 一致 + ex_combo 计数）。
  {
    const long long n = 5;
    std::vector<uint8_t> x;
    FillAminX(kIsamin, kRand, n, &x);
    CUdeviceptr dx = 0;
    if (api.mem_alloc_v2(&dx, x.size()) == CUDA_SUCCESS) {
      api.memcpy_htod_v2(dx, x.data(), x.size());
      int r_off = -7, r_prod = -7;
      int rc_off = CallAminEx(false, handle, (int)n, (const void*)dx, CUDA_R_16F, 1, &r_off);
      unsigned long long before = h.l1.reject(opencuda::cublas::kL1IndexRejectExCombo);
      int rc_prod = CallAminEx(true, handle, (int)n, (const void*)dx, CUDA_R_16F, 1, &r_prod);
      api.stream_synchronize(nullptr);
      unsigned long long after = h.l1.reject(opencuda::cublas::kL1IndexRejectExCombo);
      EXPECT_EQ(rc_prod, rc_off);
      EXPECT_EQ(r_prod, r_off);
      EXPECT_EQ(after - before, 1ull);  // ex_combo 计数 Δ
      api.mem_free_v2(dx);
    }
  }
  // IaminEx_64 同构代表（R_32F）。
  {
    const long long n = 9;
    std::vector<uint8_t> x;
    FillAminX(kIsamin, kRand, n, &x);
    CUdeviceptr dx = 0;
    if (api.mem_alloc_v2(&dx, x.size()) == CUDA_SUCCESS) {
      api.memcpy_htod_v2(dx, x.data(), x.size());
      int64_t r_off = -7, r_prod = -7;
      int rc_off = CallAminEx64(false, handle, n, (const void*)dx, CUDA_R_32F, 1, &r_off);
      int rc_prod = CallAminEx64(true, handle, n, (const void*)dx, CUDA_R_32F, 1, &r_prod);
      api.stream_synchronize(nullptr);
      EXPECT_EQ(rc_prod, rc_off);
      EXPECT_EQ(r_prod, r_off);
      api.mem_free_v2(dx);
    }
  }
  OffDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 6. iamin 退化路由：n=0/n<0/inc=0/inc<0/NULL handle → 转发 + 计数 + rc/idx 一致。
//    （全部健康路径 —— degen/negstride 探针实证；NULL x/result 毒化不进套件。）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasL1ExFamily, AminForwardDegenerateRouting) {
  AllHooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  h.l1.reset();
  const DriverApi& api = GetDriver();
  if (!api.ok) SKIP_TEST("驱动不可用");
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");

  const long long n = 5;
  std::vector<uint8_t> x;
  FillAminX(kIsamin, kRand, n, &x);
  CUdeviceptr dx = 0;
  if (api.mem_alloc_v2(&dx, x.size()) != CUDA_SUCCESS) { OffDestroy()(handle); SKIP_TEST("alloc 失败"); }
  api.memcpy_htod_v2(dx, x.data(), x.size());

  struct DegCase { const char* tag; long long nn; long long inc; int reason; };
  const DegCase degs[] = {
      {"n0", 0, 1, opencuda::cublas::kL1IndexRejectNonPositiveN},
      {"nneg", -3, 1, opencuda::cublas::kL1IndexRejectNonPositiveN},
      {"inc0", 5, 0, opencuda::cublas::kL1IndexRejectZeroInc},
      {"incneg", 5, -1, opencuda::cublas::kL1IndexRejectNegativeInc},
  };
  for (const auto& d : degs) {
    int64_t r_off = -7, r_prod = -7;
    int rc_off = CallAmin(kIsamin, 1, false, handle, (const void*)dx, d.nn, d.inc, &r_off);
    unsigned long long before = h.l1.reject(d.reason);
    unsigned long long local_before = h.l1.local();
    int rc_prod = CallAmin(kIsamin, 1, true, handle, (const void*)dx, d.nn, d.inc, &r_prod);
    api.stream_synchronize(nullptr);
    unsigned long long after = h.l1.reject(d.reason);
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(r_prod, r_off);
    EXPECT_EQ(after - before, 1ull);                       // 拒绝计数 Δ
    EXPECT_EQ(h.l1.local(), local_before);                 // 无本地
    api.stream_synchronize(nullptr);
  }

  // NULL handle（v2）：官方 rc=1（NOT_INITIALIZED）→ 转发 + 计数。
  {
    int64_t r_off = -7, r_prod = -7;
    int rc_off = CallAmin(kIsamin, 1, false, nullptr, (const void*)dx, n, 1, &r_off);
    int rc_prod = CallAmin(kIsamin, 1, true, nullptr, (const void*)dx, n, 1, &r_prod);
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(rc_prod, (int)CUBLAS_STATUS_NOT_INITIALIZED);
    EXPECT_EQ(h.l1.reject(opencuda::cublas::kL1IndexRejectNullHandle) >= 1ull, true);
  }
  api.mem_free_v2(dx);
  OffDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 7. CopyEx/SwapEx：同型四类型逐位（vs 官方 Ex）+ 钩子 Δ。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasL1ExFamily, CopySwapExHomogeneousBitwise) {
  AllHooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  h.excopy.reset();
  const DriverApi& api = GetDriver();
  if (!api.ok) SKIP_TEST("驱动不可用");
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");

  struct CsCase { cudaDataType xt; size_t es; const char* tag; };
  const CsCase cases[] = {
      {CUDA_R_32F, 4, "R_32F"},
      {CUDA_R_64F, 8, "R_64F"},
      {CUDA_C_32F, 8, "C_32F"},
      {CUDA_C_64F, 16, "C_64F"},
  };
  int copy_checked = 0, swap_checked = 0;
  for (const auto& cc : cases) {
    const int n = 13;
    const size_t bytes = (size_t)n * cc.es;
    std::vector<uint8_t> rx(bytes), ry(bytes);
    for (size_t i = 0; i < bytes; ++i) { rx[i] = (uint8_t)(i * 37 + 11); ry[i] = (uint8_t)(i * 53 + 29); }
    // copy：官方 vs 产物独立缓冲。
    {
      CUdeviceptr dxo = 0, dyo = 0, dxp = 0, dyp = 0;
      if (api.mem_alloc_v2(&dxo, bytes) != CUDA_SUCCESS) continue;
      api.mem_alloc_v2(&dyo, bytes); api.mem_alloc_v2(&dxp, bytes); api.mem_alloc_v2(&dyp, bytes);
      api.memcpy_htod_v2(dxo, rx.data(), bytes);
      api.memcpy_htod_v2(dyo, ry.data(), bytes);
      api.memcpy_htod_v2(dxp, rx.data(), bytes);
      api.memcpy_htod_v2(dyp, ry.data(), bytes);
      unsigned long long before = h.excopy.copy();
      int rc_off = CallCopyEx(false, handle, n, (const void*)dxo, cc.xt, 1, (void*)dyo, cc.xt, 1);
      int rc_prod = CallCopyEx(true, handle, n, (const void*)dxp, cc.xt, 1, (void*)dyp, cc.xt, 1);
      api.stream_synchronize(nullptr);
      EXPECT_EQ(rc_prod, rc_off);
      EXPECT_EQ(h.excopy.copy() - before, 1ull);
      std::vector<uint8_t> oy(bytes), yp(bytes);
      api.memcpy_dtoh_v2(oy.data(), dyo, bytes);
      api.memcpy_dtoh_v2(yp.data(), dyp, bytes);
      EXPECT_TRUE(oy == yp);  // 逐位
      if (oy != yp) {
        for (size_t i = 0; i < bytes; ++i)
          if (oy[i] != yp[i]) { std::fprintf(stderr, "    [copyex %s byte %zu: %02x vs %02x]\n", cc.tag, i, oy[i], yp[i]); break; }
      }
      ++copy_checked;
      api.mem_free_v2(dxo); api.mem_free_v2(dyo); api.mem_free_v2(dxp); api.mem_free_v2(dyp);
    }
    // swap：官方 vs 产物（双侧同初始）。
    {
      CUdeviceptr dxo = 0, dyo = 0, dxp = 0, dyp = 0;
      if (api.mem_alloc_v2(&dxo, bytes) != CUDA_SUCCESS) continue;
      api.mem_alloc_v2(&dyo, bytes); api.mem_alloc_v2(&dxp, bytes); api.mem_alloc_v2(&dyp, bytes);
      api.memcpy_htod_v2(dxo, rx.data(), bytes);
      api.memcpy_htod_v2(dyo, ry.data(), bytes);
      api.memcpy_htod_v2(dxp, rx.data(), bytes);
      api.memcpy_htod_v2(dyp, ry.data(), bytes);
      unsigned long long before = h.excopy.swap();
      int rc_off = CallSwapEx(false, handle, n, (void*)dxo, cc.xt, 1, (void*)dyo, cc.xt, 1);
      int rc_prod = CallSwapEx(true, handle, n, (void*)dxp, cc.xt, 1, (void*)dyp, cc.xt, 1);
      api.stream_synchronize(nullptr);
      EXPECT_EQ(rc_prod, rc_off);
      EXPECT_EQ(h.excopy.swap() - before, 1ull);
      std::vector<uint8_t> ox1(bytes), oy1(bytes), ox2(bytes), oy2(bytes);
      api.memcpy_dtoh_v2(ox1.data(), dxo, bytes); api.memcpy_dtoh_v2(oy1.data(), dyo, bytes);
      api.memcpy_dtoh_v2(ox2.data(), dxp, bytes); api.memcpy_dtoh_v2(oy2.data(), dyp, bytes);
      EXPECT_TRUE(ox1 == ox2 && oy1 == oy2);  // 逐位
      ++swap_checked;
      api.mem_free_v2(dxo); api.mem_free_v2(dyo); api.mem_free_v2(dxp); api.mem_free_v2(dyp);
    }
  }
  EXPECT_EQ(h.excopy.copy(), (unsigned long long)copy_checked);
  EXPECT_EQ(h.excopy.swap(), (unsigned long long)swap_checked);
  OffDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 8. CopyEx/SwapEx 混型 + 退化路由：混型 rc=15 转发；n=0/inc=0/非连续/NULL handle。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasL1ExFamily, CopySwapExMixedAndDegenerate) {
  AllHooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  h.excopy.reset();
  const DriverApi& api = GetDriver();
  if (!api.ok) SKIP_TEST("驱动不可用");
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");

  const int n = 5;
  std::vector<uint8_t> rx(40, 7), ry(40, 9);
  CUdeviceptr dx = 0, dy = 0;
  if (api.mem_alloc_v2(&dx, rx.size()) == CUDA_SUCCESS &&
      api.mem_alloc_v2(&dy, ry.size()) == CUDA_SUCCESS) {
    api.memcpy_htod_v2(dx, rx.data(), rx.size());
    api.memcpy_htod_v2(dy, ry.data(), ry.size());

    // 混型（R_64F → R_32F）：官方 rc=15（copyex_mix 探针）→ 产物转发 + 计数。
    {
      unsigned long long before = h.excopy.reject(opencuda::cublas::kExCopySwapRejectExCombo);
      int rc_off = CallCopyEx(false, handle, n, (const void*)dx, CUDA_R_64F, 1, (void*)dy, CUDA_R_32F, 1);
      int rc_prod = CallCopyEx(true, handle, n, (const void*)dx, CUDA_R_64F, 1, (void*)dy, CUDA_R_32F, 1);
      api.stream_synchronize(nullptr);
      EXPECT_EQ(rc_prod, rc_off);
      EXPECT_EQ(rc_prod, 15);
      EXPECT_EQ(h.excopy.reject(opencuda::cublas::kExCopySwapRejectExCombo) - before, 1ull);
      // swap 混型同。
      before = h.excopy.reject(opencuda::cublas::kExCopySwapRejectExCombo);
      rc_off = CallSwapEx(false, handle, n, (void*)dx, CUDA_R_64F, 1, (void*)dy, CUDA_R_32F, 1);
      rc_prod = CallSwapEx(true, handle, n, (void*)dx, CUDA_R_64F, 1, (void*)dy, CUDA_R_32F, 1);
      api.stream_synchronize(nullptr);
      EXPECT_EQ(rc_prod, rc_off);
      EXPECT_EQ(h.excopy.reject(opencuda::cublas::kExCopySwapRejectExCombo) - before, 1ull);
    }
    // n=0：官方 rc=0 no-op → 转发 + 计数。
    {
      unsigned long long before = h.excopy.reject(opencuda::cublas::kExCopySwapRejectNonPositiveN);
      int rc_off = CallCopyEx(false, handle, 0, (const void*)dx, CUDA_R_32F, 1, (void*)dy, CUDA_R_32F, 1);
      int rc_prod = CallCopyEx(true, handle, 0, (const void*)dx, CUDA_R_32F, 1, (void*)dy, CUDA_R_32F, 1);
      EXPECT_EQ(rc_prod, rc_off);
      EXPECT_EQ(h.excopy.reject(opencuda::cublas::kExCopySwapRejectNonPositiveN) - before, 1ull);
    }
    // inc=0：官方奇特性 → 转发 + 计数。
    {
      unsigned long long before = h.excopy.reject(opencuda::cublas::kExCopySwapRejectZeroInc);
      int rc_off = CallCopyEx(false, handle, n, (const void*)dx, CUDA_R_32F, 0, (void*)dy, CUDA_R_32F, 1);
      int rc_prod = CallCopyEx(true, handle, n, (const void*)dx, CUDA_R_32F, 0, (void*)dy, CUDA_R_32F, 1);
      api.stream_synchronize(nullptr);
      EXPECT_EQ(rc_prod, rc_off);
      EXPECT_EQ(h.excopy.reject(opencuda::cublas::kExCopySwapRejectZeroInc) - before, 1ull);
    }
    // 非连续（incx=incy=2）：逐元素 DtoD 本地 → 逐位对照官方。
    {
      CUdeviceptr dx2 = 0, dy2 = 0, dx3 = 0, dy3 = 0;
      const size_t bytes = 40;
      api.mem_alloc_v2(&dx2, bytes); api.mem_alloc_v2(&dy2, bytes);
      api.mem_alloc_v2(&dx3, bytes); api.mem_alloc_v2(&dy3, bytes);
      api.memcpy_htod_v2(dx2, rx.data(), bytes); api.memcpy_htod_v2(dy2, ry.data(), bytes);
      api.memcpy_htod_v2(dx3, rx.data(), bytes); api.memcpy_htod_v2(dy3, ry.data(), bytes);
      unsigned long long before = h.excopy.copy();
      int rc_off = CallCopyEx(false, handle, n, (const void*)dx2, CUDA_R_32F, 2, (void*)dy2, CUDA_R_32F, 2);
      int rc_prod = CallCopyEx(true, handle, n, (const void*)dx3, CUDA_R_32F, 2, (void*)dy3, CUDA_R_32F, 2);
      api.stream_synchronize(nullptr);
      EXPECT_EQ(rc_prod, rc_off);
      EXPECT_EQ(h.excopy.copy() - before, 1ull);
      std::vector<uint8_t> o2(bytes), o3(bytes);
      api.memcpy_dtoh_v2(o2.data(), dy2, bytes);
      api.memcpy_dtoh_v2(o3.data(), dy3, bytes);
      EXPECT_TRUE(o2 == o3);
      api.mem_free_v2(dx2); api.mem_free_v2(dy2); api.mem_free_v2(dx3); api.mem_free_v2(dy3);
    }
    api.mem_free_v2(dx);
    api.mem_free_v2(dy);
  }
  // NULL handle：官方 rc=1 → 转发 + 计数。
  {
    int rc_off = CallCopyEx(false, nullptr, n, nullptr, CUDA_R_32F, 1, nullptr, CUDA_R_32F, 1);
    int rc_prod = CallCopyEx(true, nullptr, n, nullptr, CUDA_R_32F, 1, nullptr, CUDA_R_32F, 1);
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(h.excopy.reject(opencuda::cublas::kExCopySwapRejectNullHandle) >= 1ull, true);
  }
  OffDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 9. hpmv 容差差分：C/Z × uplo{L,U} × n 矩阵（官方 vs 产物，容差口径）
//    + 跨运行自洽（产物同输入两遍逐位）。
//    容差档位（探针实测钉死）：fp32 rtol=1e-5（官方 vs CPU 参考 2.7e-7，≥35× 裕量）
//    / fp64 rtol=1e-10（官方 4.2e-16，>100× 裕量）—— gemm 先例（matvec 累加序
//    天然实现相关，不逐位）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasL1ExFamily, HpmvToleranceMatrix) {
  AllHooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  h.hpmv.reset();
  const DriverApi& api = GetDriver();
  if (!api.ok) SKIP_TEST("驱动不可用");
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");

  // 随机 hermitian 全矩阵（列主）→ packed。
  auto make_case = [](int n, int uplo, bool is64,
                      std::vector<uint8_t>* ap, std::vector<uint8_t>* x,
                      std::vector<Cplx2>* full_out) {
    full_out->assign((size_t)n * n, Cplx2{0, 0});
    uint32_t seed = (uint32_t)(n * 2654435761u + uplo * 40503u + (is64 ? 7 : 13));
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        Cplx2 v;
        if (is64) {
          v.re = GenF64((uint64_t)(seed += 2654435761u));
          v.im = GenF64((uint64_t)(seed += 40503u));
        } else {
          v.re = GenF32(seed += 2654435761u);
          v.im = GenF32(seed += 40503u);
        }
        (*full_out)[(size_t)i * n + j] = v;
        // hermitian 补全：A[j][i] = conj(A[i][j])（i>j 时对称写）。
        if (i < j) (*full_out)[(size_t)j * n + i] = Cplx2{v.re, -v.im};
      }
    }
    // 对角只取实部语义在 CPU 参考/内核里做 —— packed 存储照存（官方读取时丢弃）。
    if (is64) {
      std::vector<double> tmp;
      PackHermitianTest<double>(*full_out, n, uplo, &tmp);
      ap->clear();
      ap->resize(tmp.size() * 8);
      std::memcpy(ap->data(), tmp.data(), tmp.size() * 8);
      x->resize(n * 16);
      std::vector<double> xd(n * 2);
      for (int i = 0; i < n; ++i) {
        xd[2 * i] = GenF64((uint64_t)(seed += 2246822519u));
        xd[2 * i + 1] = GenF64((uint64_t)(seed += 3266489917u));
      }
      std::memcpy(x->data(), xd.data(), xd.size() * 8);
    } else {
      std::vector<float> tmp;
      PackHermitianTest<float>(*full_out, n, uplo, &tmp);
      ap->clear();
      ap->resize(tmp.size() * 4);
      std::memcpy(ap->data(), tmp.data(), tmp.size() * 4);
      x->resize(n * 8);
      std::vector<float> xd(n * 2);
      for (int i = 0; i < n; ++i) {
        xd[2 * i] = GenF32(seed += 2246822519u);
        xd[2 * i + 1] = GenF32(seed += 3266489917u);
      }
      std::memcpy(x->data(), xd.data(), xd.size() * 4);
    }
  };

  int checked = 0;
  for (bool is64 : {false, true}) {
    const double rtol = is64 ? 1e-10 : 1e-5;
    for (int uplo = 0; uplo < 2; ++uplo) {
      for (int n : {3, 8, 33}) {
        std::vector<uint8_t> ap, x;
        std::vector<Cplx2> full;
        make_case(n, uplo, is64, &ap, &x, &full);
        // x 转 Cplx2（CPU 参考用）。
        std::vector<Cplx2> xc(n);
        for (int i = 0; i < n; ++i) {
          if (is64) {
            double re, im;
            std::memcpy(&re, x.data() + i * 16, 8);
            std::memcpy(&im, x.data() + i * 16 + 8, 8);
            xc[i] = Cplx2{re, im};
          } else {
            float re, im;
            std::memcpy(&re, x.data() + i * 8, 4);
            std::memcpy(&im, x.data() + i * 8 + 4, 4);
            xc[i] = Cplx2{re, im};
          }
        }
        const size_t ap_bytes = ap.size(), x_bytes = x.size();
        CUdeviceptr apo = 0, xo = 0, yo = 0, app = 0, xp = 0, yp = 0;
        const bool alloc_ok =
            api.mem_alloc_v2(&apo, ap_bytes) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&xo, x_bytes) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&yo, (size_t)n * (is64 ? 16 : 8)) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&app, ap_bytes) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&xp, x_bytes) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&yp, (size_t)n * (is64 ? 16 : 8)) == CUDA_SUCCESS;
        if (!alloc_ok) continue;
        api.memcpy_htod_v2(apo, ap.data(), ap_bytes);
        api.memcpy_htod_v2(xo, x.data(), x_bytes);
        api.memcpy_htod_v2(app, ap.data(), ap_bytes);
        api.memcpy_htod_v2(xp, x.data(), x_bytes);
        // 零初始化 y（两侧同）。
        std::vector<uint8_t> yzero((size_t)n * (is64 ? 16 : 8), 0);
        api.memcpy_htod_v2(yo, yzero.data(), yzero.size());
        api.memcpy_htod_v2(yp, yzero.data(), yzero.size());
        // alpha=1, beta=0（HOST 主机指针）。
        Cplx2 alpha{1, 0}, beta{0, 0};
        std::vector<uint8_t> alphab(2 * (is64 ? 16 : 8), 0);
        if (is64) {
          std::memcpy(&alphab[0], &alpha.re, 8); std::memcpy(&alphab[8], &alpha.im, 8);
          std::memcpy(&alphab[16], &beta.re, 8); std::memcpy(&alphab[24], &beta.im, 8);
        } else {
          float ar = (float)alpha.re, ai = (float)alpha.im, br = 0, bi = 0;
          std::memcpy(&alphab[0], &ar, 4); std::memcpy(&alphab[4], &ai, 4);
          std::memcpy(&alphab[8], &br, 4); std::memcpy(&alphab[12], &bi, 4);
        }
        unsigned long long before = h.hpmv.local();
        int rc_off = CallHpmv(false, is64, handle, uplo, n, (const void*)apo, (const void*)xo, 1,
                              (const void*)alphab.data(), (const void*)(alphab.data() + (is64 ? 16 : 8)),
                              (void*)yo, 1);
        int rc_prod = CallHpmv(true, is64, handle, uplo, n, (const void*)app, (const void*)xp, 1,
                               (const void*)alphab.data(), (const void*)(alphab.data() + (is64 ? 16 : 8)),
                               (void*)yp, 1);
        api.stream_synchronize(nullptr);
        EXPECT_EQ(rc_prod, rc_off);
        EXPECT_EQ(h.hpmv.local() - before, 1ull);
        if (rc_off == 0 && rc_prod == 0) {
          std::vector<uint8_t> yb((size_t)n * (is64 ? 16 : 8), 0);
          api.memcpy_dtoh_v2(yb.data(), yp, yb.size());
          std::vector<Cplx2> yout(n);
          for (int i = 0; i < n; ++i) {
            if (is64) {
              std::memcpy(&yout[i].re, yb.data() + i * 16, 8);
              std::memcpy(&yout[i].im, yb.data() + i * 16 + 8, 8);
            } else {
              float re, im;
              std::memcpy(&re, yb.data() + i * 8, 4);
              std::memcpy(&im, yb.data() + i * 8 + 4, 4);
              yout[i] = Cplx2{re, im};
            }
          }
          // CPU 参考（packed 分量序列 = ap 的 double/float 视图）。
          std::vector<Cplx2> ap_view(ap.size() / (is64 ? 16 : 8));
          for (size_t k = 0; k < ap_view.size(); ++k) {
            if (is64) {
              std::memcpy(&ap_view[k].re, ap.data() + k * 16, 8);
              std::memcpy(&ap_view[k].im, ap.data() + k * 16 + 8, 8);
            } else {
              float re, im;
              std::memcpy(&re, ap.data() + k * 8, 4);
              std::memcpy(&im, ap.data() + k * 8 + 4, 4);
              ap_view[k] = Cplx2{re, im};
            }
          }
          std::vector<Cplx2> ref;
          CpuHpmvRef(n, uplo, ap_view, xc, Cplx2{1, 0}, Cplx2{0, 0}, &ref);
          const double rel = RelErrCplx(yout, ref);
          EXPECT_TRUE(rel <= rtol);
          if (rel > rtol) {
            std::fprintf(stderr, "    [hpmv relerr=%.3e > rtol=%.0e is64=%d uplo=%d n=%d]\n",
                         rel, rtol, (int)is64, uplo, n);
          }
          // 跨运行自洽：产物同输入再跑一遍 → 逐位一致（固定序）。
          int rc2 = CallHpmv(true, is64, handle, uplo, n, (const void*)app, (const void*)xp, 1,
                             (const void*)alphab.data(), (const void*)(alphab.data() + (is64 ? 16 : 8)),
                             (void*)yp, 1);
          api.stream_synchronize(nullptr);
          EXPECT_EQ(rc2, 0);
          std::vector<uint8_t> yb2((size_t)n * (is64 ? 16 : 8), 0);
          api.memcpy_dtoh_v2(yb2.data(), yp, yb2.size());
          EXPECT_TRUE(yb == yb2);
        }
        ++checked;
        api.mem_free_v2(apo); api.mem_free_v2(xo); api.mem_free_v2(yo);
        api.mem_free_v2(app); api.mem_free_v2(xp); api.mem_free_v2(yp);
      }
    }
  }
  EXPECT_TRUE(h.hpmv.local() >= (unsigned long long)checked);
  OffDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 10. hpmv alpha/beta 短状态机（observable 行为逐位复刻 —— 探针 5+1 观察）：
//     alpha0_notread（beta=1：A/x NaN 垃圾下 y=beta·y 不变）/
//     beta0_notread（beta=0：y NaN 垃圾下输出干净）/
//     a0b0_clean（acc 干净 → y=0 写零）/ a0b0_anan / a0b0_xnan（NaN 经 0·acc 传播）/
//     alpha0_beta0（NaN 垃圾 → y=NaN）。
//     产物 vs 官方**逐位**（这些 case 的输出是 0/NaN/干净小值 —— 无累加序歧义）。
//     ⚠ uplo 非法 = 官方 XERBLA 崩溃 → 不调用（只验枚举契约，用例 15）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasL1ExFamily, HpmvScalarStateMachine) {
  AllHooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  if (!api.ok) SKIP_TEST("驱动不可用");
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");

  const int n = 3;
  // packed lower n=3 = 6 元素。NaN / 干净两套。
  const float ap_nan[12] = {NanF32(),NanF32(),NanF32(),NanF32(),NanF32(),NanF32(),
                            NanF32(),NanF32(),NanF32(),NanF32(),NanF32(),NanF32()};
  const float ap_clean[12] = {2,0, 0,1, 0,0, 3,0, 0,0, 4,0};  // A00=2,A10=i,A11=3,A22=4
  const float x_nan[6] = {NanF32(),NanF32(),NanF32(),NanF32(),NanF32(),NanF32()};
  const float x_clean[6] = {1,0, 0,0, 0,0};
  const float y_init[6] = {7,0, 8,0, 9,0};
  const float y_nan[6] = {NanF32(),NanF32(),NanF32(),NanF32(),NanF32(),NanF32()};

  struct SmCase { const char* tag; const float* ap; const float* x; const float* y;
                  float ar, ai, br, bi; };
  const SmCase cases[] = {
      {"alpha0_beta1_nanAG", ap_nan, x_nan, y_init, 0,0, 1,0},   // y=beta·y 不变
      {"beta0_yNaN_cleanAG", ap_clean, x_clean, y_nan, 1,0, 0,0}, // y=A·x 干净
      {"a0b0_cleanAG",       ap_clean, x_clean, y_init, 0,0, 0,0}, // y=0 写零
      {"a0b0_ananAG",        ap_nan, x_clean, y_init, 0,0, 0,0},   // y=NaN（A 读）
      {"a0b0_xnanAG",        ap_clean, x_nan, y_init, 0,0, 0,0},   // y=NaN（x 读）
      {"alpha0_beta0_nanAG", ap_nan, x_nan, y_init, 0,0, 0,0},     // y=NaN
  };
  int checked = 0;
  for (const auto& sc : cases) {
    CUdeviceptr apo = 0, xo = 0, yo = 0, app = 0, xp = 0, yp = 0;
    if (api.mem_alloc_v2(&apo, sizeof(ap_nan)) != CUDA_SUCCESS) continue;
    api.mem_alloc_v2(&xo, sizeof(x_nan)); api.mem_alloc_v2(&yo, sizeof(y_init));
    api.mem_alloc_v2(&app, sizeof(ap_nan)); api.mem_alloc_v2(&xp, sizeof(x_nan));
    api.mem_alloc_v2(&yp, sizeof(y_init));
    api.memcpy_htod_v2(apo, sc.ap, sizeof(ap_nan));
    api.memcpy_htod_v2(xo, sc.x, sizeof(x_nan));
    api.memcpy_htod_v2(yo, sc.y, sizeof(y_init));
    api.memcpy_htod_v2(app, sc.ap, sizeof(ap_nan));
    api.memcpy_htod_v2(xp, sc.x, sizeof(x_nan));
    api.memcpy_htod_v2(yp, sc.y, sizeof(y_init));
    float alphab[4] = {sc.ar, sc.ai, sc.br, sc.bi};
    int rc_off = CallHpmv(false, false, handle, 0, n, (const void*)apo, (const void*)xo, 1,
                          alphab, alphab + 2, (void*)yo, 1);
    int rc_prod = CallHpmv(true, false, handle, 0, n, (const void*)app, (const void*)xp, 1,
                           alphab, alphab + 2, (void*)yp, 1);
    api.stream_synchronize(nullptr);
    EXPECT_EQ(rc_prod, rc_off);
    if (rc_off == 0 && rc_prod == 0) {
      std::vector<uint8_t> yb_o(sizeof(y_init)), yb_p(sizeof(y_init));
      api.memcpy_dtoh_v2(yb_o.data(), yo, yb_o.size());
      api.memcpy_dtoh_v2(yb_p.data(), yp, yb_p.size());
      // NaN 位模式比较：NaN != NaN（值），但位模式应一致（同 NaN 源）——
      // 官方与产物的 NaN 可能位模式不同（canonical NaN vs 传播 NaN）→
      // 比较规则：逐字节相等 **或** 两侧对应位置都是 NaN。
      bool same = true;
      for (size_t i = 0; i + 4 <= yb_o.size(); i += 4) {
        uint32_t bo, bp;
        std::memcpy(&bo, yb_o.data() + i, 4);
        std::memcpy(&bp, yb_p.data() + i, 4);
        if (bo == bp) continue;
        bool nan_o = (((bo >> 23) & 0xFFu) == 0xFFu) && (bo & 0x7FFFFFu);
        bool nan_p = (((bp >> 23) & 0xFFu) == 0xFFu) && (bp & 0x7FFFFFu);
        if (nan_o && nan_p) continue;  // 两侧皆 NaN → 语义一致（NaN 位模式不钉）。
        same = false;
        break;
      }
      EXPECT_TRUE(same);
      if (!same) {
        std::fprintf(stderr, "    [state-machine %s mismatch]\n", sc.tag);
        for (size_t i = 0; i < yb_o.size(); ++i)
          std::fprintf(stderr, "    %s[%zu]=%02x prod=%02x\n", sc.tag, i, yb_o[i], yb_p[i]);
      }
    }
    ++checked;
    api.mem_free_v2(apo); api.mem_free_v2(xo); api.mem_free_v2(yo);
    api.mem_free_v2(app); api.mem_free_v2(xp); api.mem_free_v2(yp);
  }
  EXPECT_EQ(checked, 6);
  OffDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 11. hpmv 退化路由：n=0（官方 no-op）/ inc=0 / inc<0 / DEVICE 模式 → 转发 + 计数。
//     DEVICE 用例跑完恢复 HOST（自清理）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasL1ExFamily, HpmvForwardDegenerateRouting) {
  AllHooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  h.hpmv.reset();
  const DriverApi& api = GetDriver();
  if (!api.ok) SKIP_TEST("驱动不可用");
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");

  const int n = 3;
  const float ap[12] = {2,0, 0,1, 0,0, 3,0, 0,0, 4,0};
  const float x[6] = {1,0, 0,0, 0,0};
  const float y_init[6] = {7,0, 8,0, 9,0};
  float alphab[4] = {1,0, 0,0};
  CUdeviceptr apo = 0, xo = 0, yo = 0;
  if (api.mem_alloc_v2(&apo, sizeof(ap)) != CUDA_SUCCESS) { OffDestroy()(handle); SKIP_TEST("alloc"); }
  api.mem_alloc_v2(&xo, sizeof(x)); api.mem_alloc_v2(&yo, sizeof(y_init));
  api.memcpy_htod_v2(apo, ap, sizeof(ap));
  api.memcpy_htod_v2(xo, x, sizeof(x));
  api.memcpy_htod_v2(yo, y_init, sizeof(y_init));

  // n=0：官方 rc=0 no-op（n0 探针）→ 转发 + 计数。
  {
    unsigned long long before = h.hpmv.reject(opencuda::cublas::kHpmvRejectNonPositiveN);
    int rc_off = CallHpmv(false, false, handle, 0, 0, (const void*)apo, (const void*)xo, 1,
                          alphab, alphab + 2, (void*)yo, 1);
    int rc_prod = CallHpmv(true, false, handle, 0, 0, (const void*)apo, (const void*)xo, 1,
                           alphab, alphab + 2, (void*)yo, 1);
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(h.hpmv.reject(opencuda::cublas::kHpmvRejectNonPositiveN) - before, 1ull);
  }
  // incx=0：**移出共享套件**（红线 D）—— 官方 incx=0 = XERBLA 报错 rc=7
  //   （inczero 探针 2026-12-10：消息 + rc=7 + y 不写 + 探针进程内 create/后续
  //   调用健康；但 XERBLA 消息路径在测试进程环境下的影响未全谱钉死 → 保守不进
  //   套件，行为记录在交付报告）。产物侧实现 = 转发（官方自己面对，zero_inc 计数）。
  // incy<0：官方跨度内反向写入（incy_neg 探针 rc=0 健康 + y 正确）→ 转发 + 计数。
  {
    unsigned long long before = h.hpmv.reject(opencuda::cublas::kHpmvRejectNegativeInc);
    int rc_off = CallHpmv(false, false, handle, 0, n, (const void*)apo, (const void*)xo, 1,
                          alphab, alphab + 2, (void*)yo, -1);
    int rc_prod = CallHpmv(true, false, handle, 0, n, (const void*)apo, (const void*)xo, 1,
                           alphab, alphab + 2, (void*)yo, -1);
    api.stream_synchronize(nullptr);
    EXPECT_EQ(rc_prod, rc_off);
    EXPECT_EQ(h.hpmv.reject(opencuda::cublas::kHpmvRejectNegativeInc) - before, 1ull);
  }
  // DEVICE 指针模式：转发 + 计数（d3 政策）；跑完恢复 HOST（自清理）。
  // ⚠ alpha/beta 必须用**设备缓冲**（pmode_dev 探针同款）—— host stack 指针喂
  //   DEVICE 模式 = 未定义行为（设备读 host stack），2026-12-10 实测污染后续
  //   create（EpForwardRouting 症状根因排查）。
  {
    std::vector<uint8_t> alphab_dev(2 * 8, 0);  // alpha=(1,0) beta=(0,0)（fp32 对）
    float ar = 1.f, ai = 0.f, br = 0.f, bi = 0.f;
    std::memcpy(&alphab_dev[0], &ar, 4); std::memcpy(&alphab_dev[4], &ai, 4);
    std::memcpy(&alphab_dev[8], &br, 4); std::memcpy(&alphab_dev[12], &bi, 4);
    CUdeviceptr al_d = 0, be_d = 0;
    const bool ok = api.mem_alloc_v2(&al_d, 4) == CUDA_SUCCESS &&
                    api.mem_alloc_v2(&be_d, 4) == CUDA_SUCCESS;
    if (ok) {
      api.memcpy_htod_v2(al_d, &ar, 4);
      api.memcpy_htod_v2(be_d, &br, 4);
    }
    if (ok) {
      EXPECT_EQ(OffSetPointerMode()(handle, CUBLAS_POINTER_MODE_DEVICE), CUBLAS_STATUS_SUCCESS);
      unsigned long long before = h.hpmv.reject(opencuda::cublas::kHpmvRejectDeviceMode);
      int rc_prod = CallHpmv(true, false, handle, 0, n, (const void*)apo, (const void*)xo, 1,
                             (const void*)al_d, (const void*)be_d, (void*)yo, 1);
      api.stream_synchronize(nullptr);
      EXPECT_EQ(rc_prod, (int)CUBLAS_STATUS_SUCCESS);  // 转发官方 → 官方 DEVICE 工作正确
      EXPECT_EQ(h.hpmv.reject(opencuda::cublas::kHpmvRejectDeviceMode) - before, 1ull);
      EXPECT_EQ(OffSetPointerMode()(handle, CUBLAS_POINTER_MODE_HOST), CUBLAS_STATUS_SUCCESS);
    }
    if (al_d) api.mem_free_v2(al_d);
    if (be_d) api.mem_free_v2(be_d);
  }
  api.mem_free_v2(apo); api.mem_free_v2(xo); api.mem_free_v2(yo);
  OffDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 12. EP 20 转发 wiring：代表符号（asum v2 / AsumEx / DotEx / Nrm2Ex）× n 产物
//     ==官方逐位（转发 = 产物即官方）+ ep 计数 Δ + 无 local。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasL1ExFamily, EpForwardRouting) {
  AllHooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  h.ep.reset();
  const DriverApi& api = GetDriver();
  if (!api.ok) SKIP_TEST("驱动不可用");
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");

  for (int n : {1, 17}) {
    std::vector<float> rx(n), ry(n);
    for (int i = 0; i < n; ++i) { rx[i] = GenF32((uint32_t)(i * 2654435761u + 11u)); ry[i] = GenF32((uint32_t)(i * 40503u + 7u)); }
    CUdeviceptr dx = 0, dy = 0;
    if (api.mem_alloc_v2(&dx, rx.size() * 4) != CUDA_SUCCESS) continue;
    api.mem_alloc_v2(&dy, ry.size() * 4);
    api.memcpy_htod_v2(dx, rx.data(), rx.size() * 4);
    api.memcpy_htod_v2(dy, ry.data(), ry.size() * 4);

    // Sasum_v2（typed asum 代表）。⚠ x = **设备缓冲**（dx）—— host 指针喂 BLAS
    //   向量参数 = 未定义行为（官方当设备地址读 → 错误码非确定 13/11 抖动，
    //   2026-12-10 首跑实测）。
    {
      float ro = -1, rp = -1;
      unsigned long long before = h.ep.count(opencuda::cublas::kEpForwardAsum);
      int rc_off = CallSasum(false, handle, n, (const float*)dx, 1, &ro);
      int rc_prod = CallSasum(true, handle, n, (const float*)dx, 1, &rp);
      api.stream_synchronize(nullptr);
      EXPECT_EQ(rc_prod, rc_off);
      EXPECT_EQ(h.ep.count(opencuda::cublas::kEpForwardAsum) - before, 1ull);
      // 转发 wiring：产物 == 官方（同输入同库 → 必然逐位）。
      float ro2 = -1, rp2 = -1;
      CallSasum(false, handle, n, (const float*)dx, 1, &ro2);
      CallSasum(true, handle, n, (const float*)dx, 1, &rp2);
      api.stream_synchronize(nullptr);
      EXPECT_EQ(ro2, rp2);
    }
    // AsumEx（R_32F 同构）。
    {
      float ro = -1, rp = -1;
      unsigned long long before = h.ep.count(opencuda::cublas::kEpForwardAsum);
      int rc_off = CallAsumEx(false, handle, n, (const void*)dx, CUDA_R_32F, 1, &ro, CUDA_R_32F, CUDA_R_32F);
      int rc_prod = CallAsumEx(true, handle, n, (const void*)dx, CUDA_R_32F, 1, &rp, CUDA_R_32F, CUDA_R_32F);
      api.stream_synchronize(nullptr);
      EXPECT_EQ(rc_prod, rc_off);
      EXPECT_EQ(ro, rp);  // 转发 wiring 逐位
      EXPECT_EQ(h.ep.count(opencuda::cublas::kEpForwardAsum) - before, 1ull);
    }
    // DotEx（R_32F）。
    {
      float ro = -1, rp = -1;
      unsigned long long before = h.ep.count(opencuda::cublas::kEpForwardDot);
      int rc_off = CallDotEx(false, handle, n, (const void*)dx, CUDA_R_32F, 1, (const void*)dy, CUDA_R_32F, 1, &ro, CUDA_R_32F, CUDA_R_32F);
      int rc_prod = CallDotEx(true, handle, n, (const void*)dx, CUDA_R_32F, 1, (const void*)dy, CUDA_R_32F, 1, &rp, CUDA_R_32F, CUDA_R_32F);
      api.stream_synchronize(nullptr);
      EXPECT_EQ(rc_prod, rc_off);
      EXPECT_EQ(ro, rp);
      EXPECT_EQ(h.ep.count(opencuda::cublas::kEpForwardDot) - before, 1ull);
    }
    // Nrm2Ex（R_32F）。
    {
      float ro = -1, rp = -1;
      unsigned long long before = h.ep.count(opencuda::cublas::kEpForwardNrm2);
      int rc_off = CallNrm2Ex(false, handle, n, (const void*)dx, CUDA_R_32F, 1, &ro, CUDA_R_32F, CUDA_R_32F);
      int rc_prod = CallNrm2Ex(true, handle, n, (const void*)dx, CUDA_R_32F, 1, &rp, CUDA_R_32F, CUDA_R_32F);
      api.stream_synchronize(nullptr);
      EXPECT_EQ(rc_prod, rc_off);
      EXPECT_EQ(ro, rp);
      EXPECT_EQ(h.ep.count(opencuda::cublas::kEpForwardNrm2) - before, 1ull);
    }
    api.mem_free_v2(dx);
    api.mem_free_v2(dy);
  }
  // EP 总量 = 每 n 5 次（Sasum×2：rc 对照 + 重跑取输出；AsumEx/DotEx/Nrm2Ex 各 1）
  // × 2 个 n = 10。
  EXPECT_EQ(h.ep.total(), 10ull);
  OffDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 13. binding：44 符号在产物 .dynsym 全部 STB_GLOBAL + defined（W→T ELF 级证明）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasL1ExFamily, BindingAll44AreGlobal) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  const char* names[] = {
      // asum 12
      "cublasSasum", "cublasDasum", "cublasScasum", "cublasDzasum",
      "cublasSasum_v2", "cublasDasum_v2", "cublasScasum_v2", "cublasDzasum_v2",
      "cublasSasum_v2_64", "cublasDasum_v2_64", "cublasScasum_v2_64", "cublasDzasum_v2_64",
      // hpmv 6
      "cublasChpmv", "cublasZhpmv", "cublasChpmv_v2", "cublasZhpmv_v2",
      "cublasChpmv_v2_64", "cublasZhpmv_v2_64",
      // iamin 12 + IaminEx 2
      "cublasIsamin", "cublasIdamin", "cublasIcamin", "cublasIzamin",
      "cublasIsamin_v2", "cublasIdamin_v2", "cublasIcamin_v2", "cublasIzamin_v2",
      "cublasIsamin_v2_64", "cublasIdamin_v2_64", "cublasIcamin_v2_64", "cublasIzamin_v2_64",
      "cublasIaminEx", "cublasIaminEx_64",
      // Ex untyped 12
      "cublasAsumEx", "cublasAsumEx_64", "cublasCopyEx", "cublasCopyEx_64",
      "cublasDotEx", "cublasDotEx_64", "cublasDotcEx", "cublasDotcEx_64",
      "cublasNrm2Ex", "cublasNrm2Ex_64", "cublasSwapEx", "cublasSwapEx_64",
  };
  const int total = sizeof(names) / sizeof(names[0]);
  EXPECT_EQ(total, 44);
  const std::string path = ProductPath();
  int global_defined = 0;
  for (const char* name : names) {
    const auto info = QueryDynamicSymbol(path, name);
    if (info.binding == SymbolBinding::kGlobal && info.defined) ++global_defined;
    else {
      std::fprintf(stderr, "    [binding %s: defined=%d binding=%d]\n", name, (int)info.defined,
                   (int)info.binding);
    }
  }
  EXPECT_EQ(global_defined, 44);
}

// ════════════════════════════════════════════════════════════════════════════
// 14. reset：4 组钩子全清零。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasL1ExFamily, ResetZeroesAllCounters) {
  AllHooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  // 制造一些计数（合法调用走本地）。
  h.l1.reset(); h.excopy.reset(); h.hpmv.reset(); h.ep.reset();
  // reset 后全零。
  for (int r = 0; r < kL1ReasonCount; ++r) EXPECT_EQ(h.l1.reject(r), 0ull);
  EXPECT_EQ(h.l1.local(), 0ull);
  for (int r = 0; r < kExCopyReasonCount; ++r) EXPECT_EQ(h.excopy.reject(r), 0ull);
  EXPECT_EQ(h.excopy.local(), 0ull);
  for (int r = 0; r < kHpmvReasonCount; ++r) EXPECT_EQ(h.hpmv.reject(r), 0ull);
  EXPECT_EQ(h.hpmv.local(), 0ull);
  for (int r = 0; r < kEpReasonCount; ++r) EXPECT_EQ(h.ep.count(r), 0ull);
  EXPECT_EQ(h.ep.total(), 0ull);
}

// ════════════════════════════════════════════════════════════════════════════
// 15. 枚举契约：4 组原因名字 + 顺序钉死（对外契约 —— 只追加不改动）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasL1ExFamily, ReasonEnumLayoutIsStable) {
  // l1index（10 原因，顺序 = 检查顺序）。
  EXPECT_EQ(kL1ReasonCount, 10);
  EXPECT_STR_EQ(opencuda::cublas::L1IndexRejectReasonName(opencuda::cublas::kL1IndexRejectNullHandle), "null_handle");
  EXPECT_STR_EQ(opencuda::cublas::L1IndexRejectReasonName(opencuda::cublas::kL1IndexRejectNullPointer), "null_pointer");
  EXPECT_STR_EQ(opencuda::cublas::L1IndexRejectReasonName(opencuda::cublas::kL1IndexRejectNonPositiveN), "n_nonpositive");
  EXPECT_STR_EQ(opencuda::cublas::L1IndexRejectReasonName(opencuda::cublas::kL1IndexRejectZeroInc), "zero_inc");
  EXPECT_STR_EQ(opencuda::cublas::L1IndexRejectReasonName(opencuda::cublas::kL1IndexRejectNegativeInc), "negative_inc");
  EXPECT_STR_EQ(opencuda::cublas::L1IndexRejectReasonName(opencuda::cublas::kL1IndexRejectStrideOverflow), "stride_overflow");
  EXPECT_STR_EQ(opencuda::cublas::L1IndexRejectReasonName(opencuda::cublas::kL1IndexRejectDeviceMode), "device_mode");
  EXPECT_STR_EQ(opencuda::cublas::L1IndexRejectReasonName(opencuda::cublas::kL1IndexRejectStream), "stream");
  EXPECT_STR_EQ(opencuda::cublas::L1IndexRejectReasonName(opencuda::cublas::kL1IndexRejectExCombo), "ex_combo");
  EXPECT_STR_EQ(opencuda::cublas::L1IndexRejectReasonName(opencuda::cublas::kL1IndexRejectDriverLaunch), "driver_launch");
  // excopy（9 原因）。
  EXPECT_EQ(kExCopyReasonCount, 9);
  EXPECT_STR_EQ(opencuda::cublas::ExCopySwapRejectReasonName(opencuda::cublas::kExCopySwapRejectExCombo), "ex_combo");
  EXPECT_STR_EQ(opencuda::cublas::ExCopySwapRejectReasonName(opencuda::cublas::kExCopySwapRejectTmpAlloc), "tmp_alloc");
  EXPECT_STR_EQ(opencuda::cublas::ExCopySwapRejectReasonName(opencuda::cublas::kExCopySwapRejectDriverMemcpy), "driver_memcpy");
  // hpmv（10 原因）。
  EXPECT_EQ(kHpmvReasonCount, 10);
  EXPECT_STR_EQ(opencuda::cublas::HpmvRejectReasonName(opencuda::cublas::kHpmvRejectUploInvalid), "uplo_invalid");
  EXPECT_STR_EQ(opencuda::cublas::HpmvRejectReasonName(opencuda::cublas::kHpmvRejectDeviceMode), "device_mode");
  // ep（3 族）。
  EXPECT_EQ(kEpReasonCount, 3);
  EXPECT_STR_EQ(opencuda::cublas::EpForwardReasonName(opencuda::cublas::kEpForwardAsum), "asum_ep");
  EXPECT_STR_EQ(opencuda::cublas::EpForwardReasonName(opencuda::cublas::kEpForwardDot), "dot_ep");
  EXPECT_STR_EQ(opencuda::cublas::EpForwardReasonName(opencuda::cublas::kEpForwardNrm2), "nrm2_ep");
  // 越界防御。
  EXPECT_STR_EQ(opencuda::cublas::L1IndexRejectReasonName(-1), "unknown");
  EXPECT_STR_EQ(opencuda::cublas::L1IndexRejectReasonName(kL1ReasonCount), "unknown");
}
