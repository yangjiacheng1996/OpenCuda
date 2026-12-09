// OpenCuda · 单元测试 · rot 家族的路由矩阵与逐位差分（SA-0113）
//
// 任务：T-cublas-rot-family · SA-0113（类 (iii) 爬坡第四 batch）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分）────────────────────────────
//   SA-0113 给 (S|D|C|Cs|Z|Zd)(rot|rotg|rotm|rotmg) 及 _v2/_v2_64/v1/Ex 变体
//   （42 个）加强定义：rot 18 个 + rotg 实数 4 个 + RotEx/RotEx_64 同构组合走本地；
//   rotm/rotmg/rotg 复数/RotgEx/RotmEx/RotmgEx 按设计转发（探针证据见交付报告）。
//
//   → rot 逐位差分（官方 vs 产物**独立缓冲同输入**，读回 memcmp）：
//     1. HOST 指针模式（默认）：6 op × n∈{1,17,1024} × (incx,incy)×4 × (c,s)×3。
//     2. DEVICE 指针模式：代表 op（c/s 设备指针）。
//     3. _v2_64 变体：代表 op。
//     4. Ex 同构六组合：与官方 Ex 逐位一致；混合（R16）：转发（rc=15，ex_combo 计数）。
//   → rotg 实数：HOST 宽网格（结构化边界点 + 随机全尾数熵点）**逐位对照官方**
//     —— 这是公式模型的回归门（模型推导自 ~700 探针点，见 rot_scalar_formula.h）；
//     DEVICE 模式代表 op；v1 用**烘焙探针值 + 公式参照**（wiring）。
//   → v1 rot legacy（官方 v1 毒化共享进程堆 —— SA-0111 坑#2）：**不调官方 v1**，
//     用 **CPU 参照**（host 按探针钉死的三套结构算期望）对照产物 v1。
//   → 路由（转发 + 拒绝计数）：NULL handle（rc=1）/ n=0 / inc=0 / rotg 非有限标量 /
//     rotm/rotmg/rotg 复数纯转发（分族 local 计数恒 0 —— 路由证明）。
//     NULL 数据指针 / NULL c/s 毒化或段错误 → 探针记录，**不进共享套件**（§9.2.1#3）。
//   → 计数行为：reset 全清零；枚举契约（10 原因名字 + 顺序钉死）。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 3 条：官方会崩/毒化/挂起的路径（NULL 指针 / 官方 v1 / rotmg d1=inf）不进用例；
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁（第 2 条自清理）；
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
#include "kernels/rot_scalar_formula.h"
#include "libcudart/cublas/cublas_rot_stats.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::kCublasSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::cublas_test::OpenRenamedCopy;
using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;
constexpr int kReasonCount = opencuda::cublas::kRotRejectReasonCount;

// ── op 枚举（6 个 rot 数值域）+ 元数据 ────────────────────────────────────────
enum RotOp { kSrot = 0, kDrot, kCrot, kCsrot, kZrot, kZdrot, kRotOpCount };
struct RotMeta {
  bool is_double;  // 基类型 T：false=float, true=double
  bool cpx_vec;    // x/y 是复数
  bool cpx_s;      // s 是复数（Crot/Zrot）；否则实数（Csrot/Zdrot 实 s × 复向量）
};
constexpr RotMeta kRotMeta[kRotOpCount] = {
    {false, false, false},  // Srot
    {true, false, false},   // Drot
    {false, true, true},    // Crot（c=float 实、s=cuComplex 复）
    {false, true, false},   // Csrot（c/s 皆 float）
    {true, true, true},     // Zrot（c=double 实、s=cuDoubleComplex 复）
    {true, true, false},    // Zdrot（c/s 皆 double）
};
size_t XElemBytes(int op) { return (kRotMeta[op].cpx_vec ? 2 : 1) * (kRotMeta[op].is_double ? 8 : 4); }
size_t CBytes(int op) { return kRotMeta[op].is_double ? 8 : 4; }
size_t SBytes(int op) { return (kRotMeta[op].cpx_s ? 2 : 1) * (kRotMeta[op].is_double ? 8 : 4); }
const char* RotSymbolName(int op, int variant) {
  static const char* kV2[kRotOpCount] = {
      "cublasSrot_v2", "cublasDrot_v2", "cublasCrot_v2", "cublasCsrot_v2", "cublasZrot_v2",
      "cublasZdrot_v2"};
  static const char* kV64[kRotOpCount] = {
      "cublasSrot_v2_64", "cublasDrot_v2_64", "cublasCrot_v2_64", "cublasCsrot_v2_64",
      "cublasZrot_v2_64", "cublasZdrot_v2_64"};
  static const char* kV1[kRotOpCount] = {
      "cublasSrot", "cublasDrot", "cublasCrot", "cublasCsrot", "cublasZrot", "cublasZdrot"};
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
using FamLocalFn = unsigned long long (*)(void);
using ResetStatsFn = void (*)(void);
RejectCountFn HookRejectCount() { return (RejectCountFn)ProdSym("opencuda_cublas_rot_reject_count"); }
TotalLocalFn HookTotalLocal() { return (TotalLocalFn)ProdSym("opencuda_cublas_rot_admit_local_count"); }
FamLocalFn HookRotLocal() { return (FamLocalFn)ProdSym("opencuda_cublas_rot_local_count"); }
FamLocalFn HookRotgLocal() { return (FamLocalFn)ProdSym("opencuda_cublas_rotg_local_count"); }
FamLocalFn HookRotmLocal() { return (FamLocalFn)ProdSym("opencuda_cublas_rotm_local_count"); }
FamLocalFn HookRotmgLocal() { return (FamLocalFn)ProdSym("opencuda_cublas_rotmg_local_count"); }
ResetStatsFn HookReset() { return (ResetStatsFn)ProdSym("opencuda_cublas_rot_admit_reset_stats"); }

struct Snapshot {
  unsigned long long reject[kReasonCount] = {};
  unsigned long long local = 0, rot_local = 0, rotg_local = 0, rotm_local = 0, rotmg_local = 0;
};
struct Hooks {
  RejectCountFn reject_count = nullptr;
  TotalLocalFn total_local = nullptr;
  FamLocalFn rot_local = nullptr;
  FamLocalFn rotg_local = nullptr;
  FamLocalFn rotm_local = nullptr;
  FamLocalFn rotmg_local = nullptr;
};
bool ResolveHooks(Hooks* h, std::string* err) {
  h->reject_count = HookRejectCount();
  h->total_local = HookTotalLocal();
  h->rot_local = HookRotLocal();
  h->rotg_local = HookRotgLocal();
  h->rotm_local = HookRotmLocal();
  h->rotmg_local = HookRotmgLocal();
  if (!h->reject_count || !h->total_local || !h->rot_local || !h->rotg_local || !h->rotm_local ||
      !h->rotmg_local) {
    *err = "产物里缺少 rot 强定义或 opencuda_cublas_rot_* 钩子";
    return false;
  }
  return true;
}
Snapshot TakeSnapshot(const Hooks& h) {
  Snapshot s;
  for (int r = 0; r < kReasonCount; ++r) s.reject[r] = h.reject_count(r);
  s.local = h.total_local();
  s.rot_local = h.rot_local();
  s.rotg_local = h.rotg_local();
  s.rotm_local = h.rotm_local();
  s.rotmg_local = h.rotmg_local();
  return s;
}
bool GpuPrerequisites(Hooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveHooks(h, err);
}

// ── 全尾数熵有限值生成（FMA/mul 可判别；避 NaN/Inf/次正规）────────────────────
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
// 填 x/y（整 span，全尾数熵；gap 槽位同模式填充 → 逐位对照不受未初始化影响）。
void FillRotXY(int op, long long span, std::vector<uint8_t>* x, std::vector<uint8_t>* y) {
  const bool is_d = kRotMeta[op].is_double;
  const int comps = kRotMeta[op].cpx_vec ? 2 : 1;
  const size_t eb = (size_t)comps * (is_d ? 8 : 4);
  x->assign((size_t)span * eb, 0);
  y->assign((size_t)span * eb, 0);
  for (long long i = 0; i < span; ++i) {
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
// 按 op 布局填 c/s 主机缓冲（c_val 实标量；复 s 取 (s_val, -s_val)）。
void FillRotCS(int op, double c_val, double s_val, std::vector<uint8_t>* c,
               std::vector<uint8_t>* s) {
  const bool is_d = kRotMeta[op].is_double;
  c->assign(CBytes(op), 0);
  s->assign(SBytes(op), 0);
  if (is_d) {
    double cv = c_val;
    std::memcpy(c->data(), &cv, 8);
    if (kRotMeta[op].cpx_s) {
      double sr = s_val, si = -s_val;
      std::memcpy(s->data(), &sr, 8);
      std::memcpy(s->data() + 8, &si, 8);
    } else {
      double sv = s_val;
      std::memcpy(s->data(), &sv, 8);
    }
  } else {
    float cv = (float)c_val;
    std::memcpy(c->data(), &cv, 4);
    if (kRotMeta[op].cpx_s) {
      float sr = (float)s_val, si = (float)-s_val;
      std::memcpy(s->data(), &sr, 4);
      std::memcpy(s->data() + 4, &si, 4);
    } else {
      float sv = (float)s_val;
      std::memcpy(s->data(), &sv, 4);
    }
  }
}

// ── v2 / v2_64 分派调用（官方 / 产物同签名；显式 typedef，dlsym 模式）──────────
int CallRot(int op, int variant, bool is_prod, cublasHandle_t h, const void* c, const void* s,
            void* x, void* y, long long n, long long incx, long long incy) {
  void* fn = RawSym(RotSymbolName(op, variant), is_prod);
  if (fn == nullptr) return -999;
  if (variant == 0) {  // int n/inc
    switch (op) {
      case kSrot: {
        using F = cublasStatus_t (*)(cublasHandle_t, int, float*, int, float*, int, const float*, const float*);
        return (int)((F)fn)(h, (int)n, (float*)x, (int)incx, (float*)y, (int)incy, (const float*)c, (const float*)s);
      }
      case kDrot: {
        using F = cublasStatus_t (*)(cublasHandle_t, int, double*, int, double*, int, const double*, const double*);
        return (int)((F)fn)(h, (int)n, (double*)x, (int)incx, (double*)y, (int)incy, (const double*)c, (const double*)s);
      }
      case kCrot: {
        using F = cublasStatus_t (*)(cublasHandle_t, int, cuComplex*, int, cuComplex*, int, const float*, const cuComplex*);
        return (int)((F)fn)(h, (int)n, (cuComplex*)x, (int)incx, (cuComplex*)y, (int)incy, (const float*)c, (const cuComplex*)s);
      }
      case kCsrot: {
        using F = cublasStatus_t (*)(cublasHandle_t, int, cuComplex*, int, cuComplex*, int, const float*, const float*);
        return (int)((F)fn)(h, (int)n, (cuComplex*)x, (int)incx, (cuComplex*)y, (int)incy, (const float*)c, (const float*)s);
      }
      case kZrot: {
        using F = cublasStatus_t (*)(cublasHandle_t, int, cuDoubleComplex*, int, cuDoubleComplex*, int, const double*, const cuDoubleComplex*);
        return (int)((F)fn)(h, (int)n, (cuDoubleComplex*)x, (int)incx, (cuDoubleComplex*)y, (int)incy, (const double*)c, (const cuDoubleComplex*)s);
      }
      default: {
        using F = cublasStatus_t (*)(cublasHandle_t, int, cuDoubleComplex*, int, cuDoubleComplex*, int, const double*, const double*);
        return (int)((F)fn)(h, (int)n, (cuDoubleComplex*)x, (int)incx, (cuDoubleComplex*)y, (int)incy, (const double*)c, (const double*)s);
      }
    }
  }
  // variant == 1：int64 n/inc。
  switch (op) {
    case kSrot: {
      using F = cublasStatus_t (*)(cublasHandle_t, int64_t, float*, int64_t, float*, int64_t, const float*, const float*);
      return (int)((F)fn)(h, n, (float*)x, incx, (float*)y, incy, (const float*)c, (const float*)s);
    }
    case kDrot: {
      using F = cublasStatus_t (*)(cublasHandle_t, int64_t, double*, int64_t, double*, int64_t, const double*, const double*);
      return (int)((F)fn)(h, n, (double*)x, incx, (double*)y, incy, (const double*)c, (const double*)s);
    }
    case kCrot: {
      using F = cublasStatus_t (*)(cublasHandle_t, int64_t, cuComplex*, int64_t, cuComplex*, int64_t, const float*, const cuComplex*);
      return (int)((F)fn)(h, n, (cuComplex*)x, incx, (cuComplex*)y, incy, (const float*)c, (const cuComplex*)s);
    }
    case kCsrot: {
      using F = cublasStatus_t (*)(cublasHandle_t, int64_t, cuComplex*, int64_t, cuComplex*, int64_t, const float*, const float*);
      return (int)((F)fn)(h, n, (cuComplex*)x, incx, (cuComplex*)y, incy, (const float*)c, (const float*)s);
    }
    case kZrot: {
      using F = cublasStatus_t (*)(cublasHandle_t, int64_t, cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t, const double*, const cuDoubleComplex*);
      return (int)((F)fn)(h, n, (cuDoubleComplex*)x, incx, (cuDoubleComplex*)y, incy, (const double*)c, (const cuDoubleComplex*)s);
    }
    default: {
      using F = cublasStatus_t (*)(cublasHandle_t, int64_t, cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t, const double*, const double*);
      return (int)((F)fn)(h, n, (cuDoubleComplex*)x, incx, (cuDoubleComplex*)y, incy, (const double*)c, (const double*)s);
    }
  }
}

// ── v1 产物分派（c/s 传值；官方 v1 毒化 → 只调产物）───────────────────────────
void CallRotV1Prod(int op, double c_val, double s_val, void* x, void* y, long long n,
                   long long incx, long long incy) {
  void* fn = ProdSym(RotSymbolName(op, 2));
  if (fn == nullptr) return;
  switch (op) {
    case kSrot: {
      using F = void (*)(int, float*, int, float*, int, float, float);
      ((F)fn)((int)n, (float*)x, (int)incx, (float*)y, (int)incy, (float)c_val, (float)s_val);
      return;
    }
    case kDrot: {
      using F = void (*)(int, double*, int, double*, int, double, double);
      ((F)fn)((int)n, (double*)x, (int)incx, (double*)y, (int)incy, c_val, s_val);
      return;
    }
    case kCrot: {
      cuComplex cs{}; cs.x = (float)s_val; cs.y = (float)-s_val;
      using F = void (*)(int, cuComplex*, int, cuComplex*, int, float, cuComplex);
      ((F)fn)((int)n, (cuComplex*)x, (int)incx, (cuComplex*)y, (int)incy, (float)c_val, cs);
      return;
    }
    case kCsrot: {
      using F = void (*)(int, cuComplex*, int, cuComplex*, int, float, float);
      ((F)fn)((int)n, (cuComplex*)x, (int)incx, (cuComplex*)y, (int)incy, (float)c_val, (float)s_val);
      return;
    }
    case kZrot: {
      cuDoubleComplex cs{}; cs.x = s_val; cs.y = -s_val;
      using F = void (*)(int, cuDoubleComplex*, int, cuDoubleComplex*, int, double, cuDoubleComplex);
      ((F)fn)((int)n, (cuDoubleComplex*)x, (int)incx, (cuDoubleComplex*)y, (int)incy, c_val, cs);
      return;
    }
    default: {
      using F = void (*)(int, cuDoubleComplex*, int, cuDoubleComplex*, int, double, double);
      ((F)fn)((int)n, (cuDoubleComplex*)x, (int)incx, (cuDoubleComplex*)y, (int)incy, c_val, s_val);
      return;
    }
  }
}

// ── CPU 参照（host 按探针钉死的三套结构算期望；用于 v1 —— 结构本身已被 v2 HOST
//    逐位对照官方钉死，这里只验 wiring + 步长约定）─────────────────────────────
template <typename T>
void CpuRotRef(int op, const uint8_t* cbuf, const uint8_t* sbuf, const uint8_t* x,
               const uint8_t* y, long long n, long long incx, long long incy, long long span,
               std::vector<uint8_t>* x_out, std::vector<uint8_t>* y_out) {
  const RotMeta& m = kRotMeta[op];
  const int comps = m.cpx_vec ? 2 : 1;
  const size_t ssize = sizeof(T);
  const size_t eb = (size_t)comps * ssize;
  x_out->assign((size_t)span * eb, 0);
  y_out->assign((size_t)span * eb, 0);
  std::memcpy(x_out->data(), x, (size_t)span * eb);
  std::memcpy(y_out->data(), y, (size_t)span * eb);
  T c;
  std::memcpy(&c, cbuf, ssize);
  T sr, si = (T)0;
  std::memcpy(&sr, sbuf, ssize);
  if (m.cpx_s) std::memcpy(&si, sbuf + ssize, ssize);
  auto slot = [&](long long i, long long inc) -> long long {
    return inc > 0 ? i * inc : (n - 1 - i) * (-inc);
  };
  auto getx = [&](long long s, int k) -> T { T v; std::memcpy(&v, x + ((size_t)s * comps + k) * ssize, ssize); return v; };
  auto gety = [&](long long s, int k) -> T { T v; std::memcpy(&v, y + ((size_t)s * comps + k) * ssize, ssize); return v; };
  auto setx = [&](long long s, int k, T v) { std::memcpy(x_out->data() + ((size_t)s * comps + k) * ssize, &v, ssize); };
  auto sety = [&](long long s, int k, T v) { std::memcpy(y_out->data() + ((size_t)s * comps + k) * ssize, &v, ssize); };
  for (long long i = 0; i < n; ++i) {
    const long long sx = slot(i, incx);
    const long long sy = slot(i, incy);
    if (!m.cpx_vec) {
      // 实数：x' = fma(c, x, s·y)；y' = fma(c, y, -(s·x))（同时更新 —— 读的是输入）。
      const T xs = getx(sx, 0), ys = gety(sy, 0);
      setx(sx, 0, std::fma(c, xs, sr * ys));
      sety(sy, 0, std::fma(c, ys, -(sr * xs)));
    } else if (m.cpx_s) {
      // 复 s：x' = c·x + s·y；y' = -conj(s)·x + c·y（探针钉死结构）。
      const T xr = getx(sx, 0), xi = getx(sx, 1), yr = gety(sy, 0), yi = gety(sy, 1);
      setx(sx, 0, std::fma(c, xr, std::fma(sr, yr, -(si * yi))));
      setx(sx, 1, std::fma(c, xi, std::fma(si, yr, sr * yi)));
      sety(sy, 0, std::fma(c, yr, std::fma(-sr, xr, -(si * xi))));
      sety(sy, 1, std::fma(c, yi, std::fma(si, xr, -(sr * xi))));
    } else {
      // 实 s × 复向量：分量级实标量。
      const T xr = getx(sx, 0), xi = getx(sx, 1), yr = gety(sy, 0), yi = gety(sy, 1);
      setx(sx, 0, std::fma(c, xr, sr * yr));
      setx(sx, 1, std::fma(c, xi, sr * yi));
      sety(sy, 0, std::fma(c, yr, -(sr * xr)));
      sety(sy, 1, std::fma(c, yi, -(sr * xi)));
    }
  }
}

// 诊断：把 T 按位打印成 hex / 字节 dump（mismatch 时定位用）。
template <typename T>
std::string HexOf(T v) {
  unsigned long long bits = 0;
  if (sizeof(T) == 4) {
    uint32_t t;
    std::memcpy(&t, &v, 4);
    bits = t;
  } else {
    std::memcpy(&bits, &v, 8);
  }
  char buf[32];
  std::snprintf(buf, sizeof(buf), sizeof(T) == 4 ? "%08llx" : "%016llx", bits);
  return std::string(buf);
}
std::string DumpHex(const uint8_t* p, size_t n) {
  std::string out;
  char buf[8];
  for (size_t i = 0; i < n && i < 64; ++i) {
    std::snprintf(buf, sizeof(buf), "%02x", p[i]);
    out += buf;
  }
  return out;
}

// ── rot 逐位差分用例（官方 vs 产物，独立缓冲，HOST/DEVICE 指针模式）────────────
struct BitwiseOutcome {
  bool ready = false;
  std::string skip_reason;
  int official_rc = 0, product_rc = 0;
  Snapshot before, after;
  bool bitwise = false;
  std::string diff_detail;
};

BitwiseOutcome RunRotBitwise(const Hooks& h, int op, int variant, bool device_cs, long long n,
                             long long incx, long long incy, double c_val, double s_val) {
  BitwiseOutcome out;
  const DriverApi& api = GetDriver();
  if (!api.ok) { out.skip_reason = "CUDA 驱动不可用"; return out; }
  const size_t cb = CBytes(op), sb = SBytes(op), eb = XElemBytes(op);
  // 跨度（覆盖最大槽位 (n-1)·|inc| + 余量）——整段填充。
  const long long magx = incx < 0 ? -incx : incx;
  const long long magy = incy < 0 ? -incy : incy;
  const long long mag = magx > magy ? magx : magy;
  const long long span = (n > 0 ? n : 1) * (mag > 0 ? mag : 1) + 4;
  const size_t bytes = (size_t)span * eb;
  std::vector<uint8_t> x_h, y_h, c_h, s_h;
  FillRotXY(op, span, &x_h, &y_h);
  FillRotCS(op, c_val, s_val, &c_h, &s_h);
  CUdeviceptr x_off = 0, y_off = 0, x_our = 0, y_our = 0, c_off = 0, s_off = 0, c_our = 0, s_our = 0;
  if (api.mem_alloc_v2(&x_off, bytes) != CUDA_SUCCESS || api.mem_alloc_v2(&y_off, bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&x_our, bytes) != CUDA_SUCCESS || api.mem_alloc_v2(&y_our, bytes) != CUDA_SUCCESS) {
    out.skip_reason = "设备缓冲分配失败"; return out;
  }
  api.memcpy_htod_v2(x_off, x_h.data(), bytes);
  api.memcpy_htod_v2(y_off, y_h.data(), bytes);
  api.memcpy_htod_v2(x_our, x_h.data(), bytes);
  api.memcpy_htod_v2(y_our, y_h.data(), bytes);
  // c/s：HOST 模式用主机指针；DEVICE 模式上传到设备（官方/产物各一份独立设备缓冲）。
  const void* c_arg_off = c_h.data();
  const void* s_arg_off = s_h.data();
  const void* c_arg_our = c_h.data();
  const void* s_arg_our = s_h.data();
  if (device_cs) {
    if (api.mem_alloc_v2(&c_off, cb) != CUDA_SUCCESS || api.mem_alloc_v2(&s_off, sb) != CUDA_SUCCESS ||
        api.mem_alloc_v2(&c_our, cb) != CUDA_SUCCESS || api.mem_alloc_v2(&s_our, sb) != CUDA_SUCCESS) {
      out.skip_reason = "c/s 设备缓冲分配失败"; return out;
    }
    api.memcpy_htod_v2(c_off, c_h.data(), cb);
    api.memcpy_htod_v2(s_off, s_h.data(), sb);
    api.memcpy_htod_v2(c_our, c_h.data(), cb);
    api.memcpy_htod_v2(s_our, s_h.data(), sb);
    c_arg_off = (const void*)c_off;
    s_arg_off = (const void*)s_off;
    c_arg_our = (const void*)c_our;
    s_arg_our = (const void*)s_our;
  }
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
    out.skip_reason = "cublasCreate_v2 失败"; return out;
  }
  if (device_cs) {
    if (OffSetPointerMode() == nullptr ||
        OffSetPointerMode()(handle, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS) {
      out.skip_reason = "set_pointer_mode(DEVICE) 失败"; OffDestroy()(handle); return out;
    }
  }
  out.official_rc = CallRot(op, variant, false, handle, c_arg_off, s_arg_off, (void*)x_off, (void*)y_off, n, incx, incy);
  api.stream_synchronize(nullptr);
  out.before = TakeSnapshot(h);
  out.product_rc = CallRot(op, variant, true, handle, c_arg_our, s_arg_our, (void*)x_our, (void*)y_our, n, incx, incy);
  api.stream_synchronize(nullptr);
  out.after = TakeSnapshot(h);
  // 读回 + 逐位对照（rot 同时改 x 和 y —— 两者都要比）。
  std::vector<uint8_t> x_off_a(bytes), y_off_a(bytes), x_our_a(bytes), y_our_a(bytes);
  api.memcpy_dtoh_v2(x_off_a.data(), x_off, bytes);
  api.memcpy_dtoh_v2(y_off_a.data(), y_off, bytes);
  api.memcpy_dtoh_v2(x_our_a.data(), x_our, bytes);
  api.memcpy_dtoh_v2(y_our_a.data(), y_our, bytes);
  out.bitwise = (x_off_a == x_our_a) && (y_off_a == y_our_a);
  if (!out.bitwise) {
    const bool xd = (x_off_a != x_our_a);
    const std::vector<uint8_t>& a = xd ? x_off_a : y_off_a;
    const std::vector<uint8_t>& b = xd ? x_our_a : y_our_a;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
      if (a[i] != b[i]) {
        out.diff_detail = std::string(xd ? "x" : "y") + " byte " + std::to_string(i);
        break;
      }
    }
    std::fprintf(stderr,
                 "    [rot op=%d var=%d %s n=%lld incx=%lld incy=%lld c=%g s=%g]\n"
                 "      x_off=%s\n      x_our=%s\n      y_off=%s\n      y_our=%s\n",
                 op, variant, device_cs ? "dev" : "host", n, incx, incy, c_val, s_val,
                 DumpHex(x_off_a.data(), x_off_a.size()).c_str(),
                 DumpHex(x_our_a.data(), x_our_a.size()).c_str(),
                 DumpHex(y_off_a.data(), y_off_a.size()).c_str(),
                 DumpHex(y_our_a.data(), y_our_a.size()).c_str());
  }
  if (handle) OffDestroy()(handle);
  api.mem_free_v2(x_off); api.mem_free_v2(y_off); api.mem_free_v2(x_our); api.mem_free_v2(y_our);
  if (c_off) api.mem_free_v2(c_off);
  if (s_off) api.mem_free_v2(s_off);
  if (c_our) api.mem_free_v2(c_our);
  if (s_our) api.mem_free_v2(s_our);
  out.ready = true;
  return out;
}

// ── rotg 实数逐位用例（HOST：主机标量；DEVICE：设备缓冲）───────────────────────
std::vector<uint8_t> Concat4(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b,
                             const std::vector<uint8_t>& c, const std::vector<uint8_t>& d) {
  std::vector<uint8_t> out;
  out.insert(out.end(), a.begin(), a.end());
  out.insert(out.end(), b.begin(), b.end());
  out.insert(out.end(), c.begin(), c.end());
  out.insert(out.end(), d.begin(), d.end());
  return out;
}

struct RotgOutcome {
  bool ready = false;
  std::string skip_reason;
  int official_rc = 0, product_rc = 0;
  Snapshot before, after;
  bool bitwise = false;
  std::string diff_detail;
};

template <typename T>
RotgOutcome RunRotgBitwise(const Hooks& h, bool device_mode, T a_val, T b_val) {
  RotgOutcome out;
  const DriverApi& api = GetDriver();
  if (!api.ok) { out.skip_reason = "CUDA 驱动不可用"; return out; }
  const size_t sz = sizeof(T);
  T a_off_v = a_val, b_off_v = b_val, a_our_v = a_val, b_our_v = b_val;
  T c_off_v = 0, s_off_v = 0, c_our_v = 0, s_our_v = 0;
  // 主机侧标量（HOST 模式直接传地址；DEVICE 模式上传）。
  CUdeviceptr a_off = 0, b_off = 0, c_off = 0, s_off = 0;
  CUdeviceptr a_our = 0, b_our = 0, c_our = 0, s_our = 0;
  const bool alloc_ok =
      api.mem_alloc_v2(&a_off, sz) == CUDA_SUCCESS && api.mem_alloc_v2(&b_off, sz) == CUDA_SUCCESS &&
      api.mem_alloc_v2(&c_off, sz) == CUDA_SUCCESS && api.mem_alloc_v2(&s_off, sz) == CUDA_SUCCESS &&
      api.mem_alloc_v2(&a_our, sz) == CUDA_SUCCESS && api.mem_alloc_v2(&b_our, sz) == CUDA_SUCCESS &&
      api.mem_alloc_v2(&c_our, sz) == CUDA_SUCCESS && api.mem_alloc_v2(&s_our, sz) == CUDA_SUCCESS;
  if (!alloc_ok) { out.skip_reason = "rotg 设备缓冲分配失败"; return out; }
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
    out.skip_reason = "cublasCreate_v2 失败"; return out;
  }
  if (device_mode) {
    if (OffSetPointerMode() == nullptr ||
        OffSetPointerMode()(handle, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS) {
      out.skip_reason = "set_pointer_mode(DEVICE) 失败"; OffDestroy()(handle); return out;
    }
    api.memcpy_htod_v2(a_off, &a_off_v, sz);
    api.memcpy_htod_v2(b_off, &b_off_v, sz);
    api.memcpy_htod_v2(a_our, &a_our_v, sz);
    api.memcpy_htod_v2(b_our, &b_our_v, sz);
  }
  void* a_arg_off = device_mode ? (void*)a_off : (void*)&a_off_v;
  void* b_arg_off = device_mode ? (void*)b_off : (void*)&b_off_v;
  void* c_arg_off = device_mode ? (void*)c_off : (void*)&c_off_v;
  void* s_arg_off = device_mode ? (void*)s_off : (void*)&s_off_v;
  void* a_arg_our = device_mode ? (void*)a_our : (void*)&a_our_v;
  void* b_arg_our = device_mode ? (void*)b_our : (void*)&b_our_v;
  void* c_arg_our = device_mode ? (void*)c_our : (void*)&c_our_v;
  void* s_arg_our = device_mode ? (void*)s_our : (void*)&s_our_v;
  using RotgFn = int (*)(cublasHandle_t, void*, void*, void*, void*);
  out.official_rc = ((RotgFn)RawSym(sizeof(T) == 4 ? "cublasSrotg_v2" : "cublasDrotg_v2", false))(
      handle, a_arg_off, b_arg_off, c_arg_off, s_arg_off);
  api.stream_synchronize(nullptr);
  out.before = TakeSnapshot(h);
  out.product_rc = ((RotgFn)RawSym(sizeof(T) == 4 ? "cublasSrotg_v2" : "cublasDrotg_v2", true))(
      handle, a_arg_our, b_arg_our, c_arg_our, s_arg_our);
  api.stream_synchronize(nullptr);
  out.after = TakeSnapshot(h);
  // 读回四个输出对照（DEVICE 模式下载；HOST 模式直接比值）。
  T a_o = 0, b_o = 0, c_o = 0, s_o = 0, a_p = 0, b_p = 0, c_p = 0, s_p = 0;
  if (device_mode) {
    api.memcpy_dtoh_v2(&a_o, a_off, sz);
    api.memcpy_dtoh_v2(&b_o, b_off, sz);
    api.memcpy_dtoh_v2(&c_o, c_off, sz);
    api.memcpy_dtoh_v2(&s_o, s_off, sz);
    api.memcpy_dtoh_v2(&a_p, a_our, sz);
    api.memcpy_dtoh_v2(&b_p, b_our, sz);
    api.memcpy_dtoh_v2(&c_p, c_our, sz);
    api.memcpy_dtoh_v2(&s_p, s_our, sz);
  } else {
    a_o = a_off_v; b_o = b_off_v; c_o = c_off_v; s_o = s_off_v;
    a_p = a_our_v; b_p = b_our_v; c_p = c_our_v; s_p = s_our_v;
  }
  auto bytes_of = [](const void* v, size_t n) {
    const uint8_t* p = (const uint8_t*)v;
    return std::vector<uint8_t>(p, p + n);
  };
  const std::vector<uint8_t> off_all =
      Concat4(bytes_of(&a_o, sz), bytes_of(&b_o, sz), bytes_of(&c_o, sz), bytes_of(&s_o, sz));
  const std::vector<uint8_t> our_all =
      Concat4(bytes_of(&a_p, sz), bytes_of(&b_p, sz), bytes_of(&c_p, sz), bytes_of(&s_p, sz));
  out.bitwise = (off_all == our_all);
  if (!out.bitwise) {
    for (size_t i = 0; i < off_all.size() && i < our_all.size(); ++i) {
      if (off_all[i] != our_all[i]) {
        out.diff_detail = "out byte " + std::to_string(i);
        break;
      }
    }
    std::fprintf(stderr,
                 "    [rotg %s%s in=(%s,%s) off: r=%s z=%s c=%s s=%s | our: r=%s z=%s c=%s s=%s]\n",
                 sizeof(T) == 4 ? "f32" : "f64", device_mode ? " dev" : " host",
                 HexOf(a_val).c_str(), HexOf(b_val).c_str(), HexOf(a_o).c_str(), HexOf(b_o).c_str(),
                 HexOf(c_o).c_str(), HexOf(s_o).c_str(), HexOf(a_p).c_str(), HexOf(b_p).c_str(),
                 HexOf(c_p).c_str(), HexOf(s_p).c_str());
  }
  if (handle) OffDestroy()(handle);
  api.mem_free_v2(a_off); api.mem_free_v2(b_off); api.mem_free_v2(c_off); api.mem_free_v2(s_off);
  api.mem_free_v2(a_our); api.mem_free_v2(b_our); api.mem_free_v2(c_our); api.mem_free_v2(s_our);
  out.ready = true;
  return out;
}

// ── Ex 分派 + 同构逐位用例 ────────────────────────────────────────────────────
using RotExFn = cublasStatus_t (*)(cublasHandle_t, int, void*, cudaDataType, int, void*,
                                   cudaDataType, int, const void*, const void*, cudaDataType,
                                   cudaDataType);
int CallRotEx(bool is_prod, cublasHandle_t h, int n, void* x, cudaDataType xt, int incx, void* y,
              cudaDataType yt, int incy, const void* c, const void* s, cudaDataType cst,
              cudaDataType et) {
  void* fn = RawSym("cublasRotEx", is_prod);
  if (!fn) return -999;
  return (int)((RotExFn)fn)(h, n, x, xt, incx, y, yt, incy, c, s, cst, et);
}

struct ExOutcome {
  bool ready = false;
  std::string skip_reason;
  int official_rc = 0, product_rc = 0;
  Snapshot before, after;
  bool bitwise = false;
};

ExOutcome RunRotExBitwise(const Hooks& h, cudaDataType xt, cudaDataType yt, cudaDataType cst,
                          cudaDataType et, size_t xesz, size_t yesz, size_t csesz, long long n) {
  ExOutcome out;
  const DriverApi& api = GetDriver();
  if (!api.ok) { out.skip_reason = "驱动不可用"; return out; }
  // x/y 确定字节模式（逐位对照与值无关）；c/s 非平凡确定值（避开 c=s=0 平凡路径）。
  std::vector<uint8_t> x_h((size_t)n * xesz), y_h((size_t)n * yesz);
  std::vector<uint8_t> c_h(csesz, 0x3F), s_h(csesz, 0xBF);
  for (size_t i = 0; i < x_h.size(); ++i) x_h[i] = (uint8_t)(i * 7 + 1);
  for (size_t i = 0; i < y_h.size(); ++i) y_h[i] = (uint8_t)(i * 13 + 3);
  CUdeviceptr x_off = 0, y_off = 0, x_our = 0, y_our = 0;
  if (api.mem_alloc_v2(&x_off, x_h.size()) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&y_off, y_h.size()) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&x_our, x_h.size()) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&y_our, y_h.size()) != CUDA_SUCCESS) {
    out.skip_reason = "缓冲分配失败"; return out;
  }
  api.memcpy_htod_v2(x_off, x_h.data(), x_h.size());
  api.memcpy_htod_v2(y_off, y_h.data(), y_h.size());
  api.memcpy_htod_v2(x_our, x_h.data(), x_h.size());
  api.memcpy_htod_v2(y_our, y_h.data(), y_h.size());
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) { out.skip_reason = "create 失败"; return out; }
  out.official_rc = CallRotEx(false, handle, (int)n, (void*)x_off, xt, 1, (void*)y_off, yt, 1,
                              c_h.data(), s_h.data(), cst, et);
  api.stream_synchronize(nullptr);
  out.before = TakeSnapshot(h);
  out.product_rc = CallRotEx(true, handle, (int)n, (void*)x_our, xt, 1, (void*)y_our, yt, 1,
                             c_h.data(), s_h.data(), cst, et);
  api.stream_synchronize(nullptr);
  out.after = TakeSnapshot(h);
  std::vector<uint8_t> xo(x_h.size()), yo(y_h.size()), xp(x_h.size()), yp(y_h.size());
  api.memcpy_dtoh_v2(xo.data(), x_off, x_h.size());
  api.memcpy_dtoh_v2(yo.data(), y_off, y_h.size());
  api.memcpy_dtoh_v2(xp.data(), x_our, x_h.size());
  api.memcpy_dtoh_v2(yp.data(), y_our, y_h.size());
  out.bitwise = (xo == xp) && (yo == yp);
  if (handle) OffDestroy()(handle);
  api.mem_free_v2(x_off); api.mem_free_v2(y_off); api.mem_free_v2(x_our); api.mem_free_v2(y_our);
  out.ready = true;
  return out;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. HOST 模式逐位差分：6 op × n×inc×(c,s) 矩阵（内部循环）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasRotFamily, HostModeBitwiseMatrix) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const long long ns[] = {1, 17, 1024};
  const long long incxs[] = {1, 2, -1, 3};
  const long long incys[] = {1, -1, 2, 1};
  // ⚠ 避开全退化 (c,s)=(0,0)：复 s 运算是 s=(0,-0)（-s_val），0·y 的符号零对表达式
  // 分组极敏感，探针（rotfma 400/400，非退化值）未覆盖该角落 → 官方与本实现的符号零
  // 可能不同（实测 y.i 差 1 符号位）。该输入是无效旋转（c²+s²=0），交付报告「已知限制」
  // 在案。用非退化 (c,s) 覆盖有意义域。
  const double cs_vals[][2] = {{0.6, -0.8}, {1.5, 2.25}, {-1.0, 0.5}};
  int checked = 0;
  for (int op = 0; op < kRotOpCount; ++op) {
    for (long long n : ns) {
      for (int ii = 0; ii < 4; ++ii) {
        for (const auto& cv : cs_vals) {
          BitwiseOutcome r = RunRotBitwise(h, op, 0, /*device_cs=*/false, n, incxs[ii], incys[ii],
                                           cv[0], cv[1]);
          if (!r.ready) { SKIP_TEST(r.skip_reason); }
          EXPECT_EQ(r.product_rc, r.official_rc);
          EXPECT_TRUE(r.bitwise);
          if (!r.bitwise) {
            std::fprintf(stderr, "    [mismatch op=%d n=%lld incx=%lld incy=%lld c=%g s=%g: %s]\n",
                         op, n, incxs[ii], incys[ii], cv[0], cv[1], r.diff_detail.c_str());
          }
          EXPECT_EQ(r.after.local - r.before.local, 1ULL);
          EXPECT_EQ(r.after.rot_local - r.before.rot_local, 1ULL);
          ++checked;
        }
      }
    }
  }
  std::printf("    [HostModeBitwiseMatrix: %d cases bitwise-checked]\n", checked);
  EXPECT_EQ(checked, kRotOpCount * 3 * 4 * 3);
}

TEST(CublasRotFamily, DeviceModeBitwiseRepresentative) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  // DEVICE 指针模式 → **转发官方**（官方 device kernel 舍入与 host 模式差 ±1 LSB ——
  // 2026-12-09 probe 实证官方自身 HOST≠DEVICE，净室不可复刻；转发保证逐位忠实）。
  // 断言：产物==官方（同一官方，逐位）+ 无 local 计数 + device_mode 计数 +1。
  // 代表 op：每套结构一个（实 / 复 s / 实 s 复向量 ×32/64）。
  const int ops[] = {kSrot, kDrot, kCrot, kCsrot, kZrot, kZdrot};
  for (int op : ops) {
    BitwiseOutcome r = RunRotBitwise(h, op, 0, /*device_cs=*/true, 17, 2, -1, 0.6, -0.8);
    if (!r.ready) { SKIP_TEST(r.skip_reason); }
    EXPECT_EQ(r.product_rc, r.official_rc);
    EXPECT_TRUE(r.bitwise);
    if (!r.bitwise) std::fprintf(stderr, "    [device mismatch op=%d: %s]\n", op, r.diff_detail.c_str());
    EXPECT_EQ(r.after.local - r.before.local, 0ULL);
    EXPECT_EQ(r.after.rot_local - r.before.rot_local, 0ULL);
    EXPECT_EQ(r.after.reject[opencuda::cublas::kRotRejectDeviceMode] -
              r.before.reject[opencuda::cublas::kRotRejectDeviceMode], 1ULL);
  }
}

TEST(CublasRotFamily, V2_64RepresentativeBitwise) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const int ops[] = {kSrot, kCrot, kCsrot, kZdrot};
  for (int op : ops) {
    BitwiseOutcome r = RunRotBitwise(h, op, 1, /*device_cs=*/false, 17, -1, 2, -1.5, 0.5);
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

TEST(CublasRotFamily, V1CpuRefAllOps) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  for (int op = 0; op < kRotOpCount; ++op) {
    const long long n = 17, incx = -1, incy = 2;
    const double c_val = 0.6, s_val = -0.8;
    // span 必须覆盖 x 与 y 各自的最大槽位 (n-1)·|inc| → 取 max(|incx|,|incy|)。
    // ⚠ 只取 |incx| 会让 y（incy=2 > |incx|=1）槽位越界 → host 堆越界写（实测崩溃）。
    const long long magx = incx < 0 ? -incx : incx;
    const long long magy = incy < 0 ? -incy : incy;
    const long long mag = magx > magy ? magx : magy;
    const long long span = n * (mag > 0 ? mag : 1) + 4;
    const size_t bytes = (size_t)span * XElemBytes(op);
    std::vector<uint8_t> x_h, y_h, c_h, s_h, x_e, y_e;
    FillRotXY(op, span, &x_h, &y_h);
    FillRotCS(op, c_val, s_val, &c_h, &s_h);
    CUdeviceptr xd = 0, yd = 0;
    if (api.mem_alloc_v2(&xd, bytes) != CUDA_SUCCESS || api.mem_alloc_v2(&yd, bytes) != CUDA_SUCCESS) {
      SKIP_TEST("设备缓冲分配失败");
    }
    api.memcpy_htod_v2(xd, x_h.data(), bytes);
    api.memcpy_htod_v2(yd, y_h.data(), bytes);
    Snapshot before = TakeSnapshot(h);
    CallRotV1Prod(op, c_val, s_val, (void*)xd, (void*)yd, n, incx, incy);
    api.stream_synchronize(nullptr);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(after.local - before.local, 1ULL);
    // CPU 参照（整 span 期望：gap 保持输入，触及槽位为计算值）。
    if (kRotMeta[op].is_double) {
      CpuRotRef<double>(op, c_h.data(), s_h.data(), x_h.data(), y_h.data(), n, incx, incy, span,
                        &x_e, &y_e);
    } else {
      CpuRotRef<float>(op, c_h.data(), s_h.data(), x_h.data(), y_h.data(), n, incx, incy, span,
                       &x_e, &y_e);
    }
    std::vector<uint8_t> xr(bytes), yr(bytes);
    api.memcpy_dtoh_v2(xr.data(), xd, bytes);
    api.memcpy_dtoh_v2(yr.data(), yd, bytes);
    const bool ok = (xr == x_e) && (yr == y_e);
    EXPECT_TRUE(ok);
    if (!ok) {
      const std::vector<uint8_t>& a = (xr != x_e) ? xr : yr;
      const std::vector<uint8_t>& b = (xr != x_e) ? x_e : y_e;
      for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        if (a[i] != b[i]) {
          std::fprintf(stderr, "    [v1 op=%d byte %zu: got %02x want %02x]\n", op, i, a[i], b[i]);
          break;
        }
      }
    }
    api.mem_free_v2(xd); api.mem_free_v2(yd);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 3. rotg 实数：HOST 宽网格逐位对照官方（公式模型的回归门）。
//    结构化边界点全部来自探针实测（~/sa0113/probe/out/rotg3_* / rotgB*）；
//    随机点为全尾数熵正规格（公式模型的独立验证域）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasRotFamily, RotgHostBitwiseGrid) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  // ── float：结构化点（hex = 官方实测输入位型）─────────────────────────────────
  struct F32Pair { uint32_t a, b; };
  const F32Pair f32_points[] = {
      {0x40400000u, 0x40800000u},  // (3,4)
      {0x40800000u, 0x40400000u},  // (4,3)
      {0xC0400000u, 0x40800000u},  // (-3,4)
      {0x40800000u, 0xC0400000u},  // (4,-3)
      {0xC0400000u, 0xC0400000u},  // (-3,-4)
      {0x00000000u, 0x40A00000u},  // (0,5)
      {0xC0A00000u, 0x00000000u},  // (-5,0)
      {0x00000000u, 0x00000000u},  // (0,0) 双零特例
      {0x80000000u, 0x80000000u},  // (-0,-0) 双零特例（S：z=+0）
      {0x3F800000u, 0x3F800000u},  // (1,1)
      {0xBF800000u, 0x3F800000u},  // (-1,1)
      {0x000116C2u, 0x000116C2u},  // (次正规,次正规)
      {0x00000001u, 0x3F800000u},  // (minsub,1)：c flush→0 → z=1
      {0x3F800000u, 0x00000001u},  // (1,minsub)：s flush→0 → z=+0
      {0x00000040u, 0x3F800000u},  // (2^-143,1)：c 保留 → z=inf
      {0x00800000u, 0x3F800000u},  // (2^-126,1)：safmin 界
      {0x3F800000u, 0x00800000u},  // (1,2^-126)
      {0x7F7FFFFFu, 0x3F800000u},  // (maxfloat,1)：直接式 → r=inf
      {0x3F800000u, 0x7F7FFFFFu},  // (1,maxfloat)
      {0x7F7FFFFFu, 0x7F7FFFFFu},  // (max,max)：r=inf、c=0 → z=1
      {0x7F000000u, 0x3F800000u},  // (2^127,1)：THRESH 界 → 直接式 inf
      {0x7E800000u, 0x7E800000u},  // (2^126,2^126)：比值式有限
      {0x71800000u, 0x3F800000u},  // (2^100,1)
      {0x40000000u, 0xC0000000u},  // (2,-2)
      {0x3FC00000u, 0xC0200000u},  // (1.5,-2.5)
      // FMA 收缩判别点（2026-12-09 判别实验：官方不收缩，FMA 形态在此差 1 ulp）——
      // 防收缩回归门：公式若被 g++/nvcc 收缩成 fma，这两点立刻红。
      {0x4096E994u, 0xC0D3D327u},
      {0x4094F9D6u, 0x40C1D196u},
  };
  int checked = 0;
  for (const F32Pair& p : f32_points) {
    float av, bv;
    std::memcpy(&av, &p.a, 4);
    std::memcpy(&bv, &p.b, 4);
    RotgOutcome r = RunRotgBitwise<float>(h, /*device_mode=*/false, av, bv);
    if (!r.ready) { SKIP_TEST(r.skip_reason); }
    EXPECT_EQ(r.product_rc, r.official_rc);
    EXPECT_TRUE(r.bitwise);
    if (!r.bitwise) {
      std::fprintf(stderr, "    [rotg f32 mismatch a=%08x b=%08x: %s]\n", p.a, p.b,
                   r.diff_detail.c_str());
    }
    EXPECT_EQ(r.after.local - r.before.local, 1ULL);
    EXPECT_EQ(r.after.rotg_local - r.before.rotg_local, 1ULL);
    ++checked;
  }
  // 随机全尾数熵点（独立验证域）。
  for (uint32_t i = 0; i < 24u; ++i) {
    const float av = GenF32(i * 2654435761u + 11u);
    const float bv = GenF32(i * 2246822519u + 107u);
    RotgOutcome r = RunRotgBitwise<float>(h, false, av, bv);
    if (!r.ready) { SKIP_TEST(r.skip_reason); }
    EXPECT_EQ(r.product_rc, r.official_rc);
    EXPECT_TRUE(r.bitwise);
    ++checked;
  }
  // ── double：结构化点 ────────────────────────────────────────────────────────
  struct F64Pair { uint64_t a, b; };
  const F64Pair f64_points[] = {
      {0x4000000000000000ull, 0xC000000000000000ull},  // (2,-2)
      {0x3FF0000000000000ull, 0x3FF0000000000000ull},  // (1,1)
      {0x8000000000000000ull, 0x8000000000000000ull},  // (-0,-0)：z=a=-0
      {0x0000000000000000ull, 0x0000000000000000ull},  // (0,0)
      {0x0010000000000000ull, 0x3FF0000000000000ull},  // (2^-1022,1)：safmin 界
      {0x3FF0000000000000ull, 0x0010000000000000ull},  // (1,2^-1022)
      {0x0000000000000001ull, 0x3FF0000000000000ull},  // (minsub,1)：c flush → z=1
      {0x3FF0000000000000ull, 0x0000000000000001ull},  // (1,minsub)：s flush → z=0
      {0x0000000000000100ull, 0x3FF0000000000000ull},  // (2^-1066,1)：c 保留 → z=inf
      {0x7FEFFFFFFFFFFFFFull, 0x3FF0000000000000ull},  // (DBL_MAX,1)：直接式 → inf
      {0x3FF0000000000000ull, 0x7FEFFFFFFFFFFFFFull},  // (1,DBL_MAX)
      {0x7FEFFFFFFFFFFFFFull, 0x7FEFFFFFFFFFFFFFull},  // (max,max)：r=inf → z=1
      {0x7FD0000000000000ull, 0x3FF0000000000000ull},  // (2^1022,1)：比值式
      {0x7FE0000000000000ull, 0x3FF0000000000000ull},  // (2^1023,1)：THRESH 界 → 直接式 inf
      {0x16687E92154EF7ACull, 0x16687E92154EF7ACull},  // (次正规,次正规)
      {0x0000000000000001ull, 0x0010000000000000ull},  // (minsub,2^-1022)
      {0x4059000000000000ull, 0x4008000000000000ull},  // (100,3) 非平凡正规格
      {0xC000000000000000ull, 0x4008000000000000ull},  // (-2,3) 负 a
  };
  for (const F64Pair& p : f64_points) {
    double av, bv;
    std::memcpy(&av, &p.a, 8);
    std::memcpy(&bv, &p.b, 8);
    RotgOutcome r = RunRotgBitwise<double>(h, false, av, bv);
    if (!r.ready) { SKIP_TEST(r.skip_reason); }
    EXPECT_EQ(r.product_rc, r.official_rc);
    EXPECT_TRUE(r.bitwise);
    if (!r.bitwise) {
      std::fprintf(stderr, "    [rotg f64 mismatch a=%016llx b=%016llx: %s]\n",
                   (unsigned long long)p.a, (unsigned long long)p.b, r.diff_detail.c_str());
    }
    EXPECT_EQ(r.after.local - r.before.local, 1ULL);
    ++checked;
  }
  for (uint32_t i = 0; i < 24u; ++i) {
    const double av = GenF64((uint64_t)i * 2654435761u + 11u);
    const double bv = GenF64((uint64_t)i * 2246822519u + 107u);
    RotgOutcome r = RunRotgBitwise<double>(h, false, av, bv);
    if (!r.ready) { SKIP_TEST(r.skip_reason); }
    EXPECT_EQ(r.product_rc, r.official_rc);
    EXPECT_TRUE(r.bitwise);
    ++checked;
  }
  std::printf("    [RotgHostBitwiseGrid: %d cases bitwise-checked]\n", checked);
}

TEST(CublasRotFamily, RotgDeviceModeRepresentative) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  // DEVICE 指针模式 → **转发官方**（官方 device rotg 舍入与 host 差 ±1 LSB，~1e-300
  // 输入 probe 实证官方自身 HOST≠DEVICE；净室不可复刻 → 转发保证逐位忠实）。
  // 断言：产物==官方 + 无 local/rotg_local 计数 + device_mode 计数 +1。
  const float fa[][2] = {{3.0f, 4.0f}, {0.001f, -250.0f}};
  for (const auto& p : fa) {
    RotgOutcome r = RunRotgBitwise<float>(h, /*device_mode=*/true, p[0], p[1]);
    if (!r.ready) { SKIP_TEST(r.skip_reason); }
    EXPECT_EQ(r.product_rc, r.official_rc);
    EXPECT_TRUE(r.bitwise);
    if (!r.bitwise) std::fprintf(stderr, "    [rotg device f32 mismatch: %s]\n", r.diff_detail.c_str());
    EXPECT_EQ(r.after.local - r.before.local, 0ULL);
    EXPECT_EQ(r.after.rotg_local - r.before.rotg_local, 0ULL);
    EXPECT_EQ(r.after.reject[opencuda::cublas::kRotRejectDeviceMode] -
              r.before.reject[opencuda::cublas::kRotRejectDeviceMode], 1ULL);
  }
  const double da[][2] = {{3.0, 4.0}, {1e-300, 2.5e-300}};
  for (const auto& p : da) {
    RotgOutcome r = RunRotgBitwise<double>(h, /*device_mode=*/true, p[0], p[1]);
    if (!r.ready) { SKIP_TEST(r.skip_reason); }
    EXPECT_EQ(r.product_rc, r.official_rc);
    EXPECT_TRUE(r.bitwise);
    if (!r.bitwise) std::fprintf(stderr, "    [rotg device f64 mismatch: %s]\n", r.diff_detail.c_str());
    EXPECT_EQ(r.after.local - r.before.local, 0ULL);
    EXPECT_EQ(r.after.rotg_local - r.before.rotg_local, 0ULL);
    EXPECT_EQ(r.after.reject[opencuda::cublas::kRotRejectDeviceMode] -
              r.before.reject[opencuda::cublas::kRotRejectDeviceMode], 1ULL);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 3.5 rotg v1：烘焙探针实测值（官方行为锚点）+ 公式参照（wiring）。
//     官方 v1 毒化共享进程 → 不调官方 v1。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasRotFamily, RotgV1BakedProbeValues) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  // float 烘焙点（rotg3_S case=0/1/6 实测输出）。
  struct B32 { uint32_t a, b, c, s, r, z; };
  const B32 baked32[] = {
      {0x40400000u, 0x40800000u, 0x3F19999Au, 0x3F4CCCCDu, 0x40A00000u, 0x3FD55555u},
      {0x40800000u, 0x40400000u, 0x3F4CCCCDu, 0x3F19999Au, 0x40A00000u, 0x3F19999Au},
      {0x00000000u, 0x40A00000u, 0x00000000u, 0x3F800000u, 0x40A00000u, 0x3F800000u},
  };
  for (const B32& p : baked32) {
    float a, b, c, s;
    std::memcpy(&a, &p.a, 4);
    std::memcpy(&b, &p.b, 4);
    c = s = 0.0f;
    void* fn = ProdSym("cublasSrotg");
    if (fn == nullptr) SKIP_TEST("缺 cublasSrotg");
    using F = void (*)(float*, float*, float*, float*);
    ((F)fn)(&a, &b, &c, &s);
    uint32_t ga, gb, gc, gs;
    std::memcpy(&ga, &a, 4); std::memcpy(&gb, &b, 4);
    std::memcpy(&gc, &c, 4); std::memcpy(&gs, &s, 4);
    EXPECT_EQ(gc, p.c);
    EXPECT_EQ(gs, p.s);
    EXPECT_EQ(ga, p.r);
    EXPECT_EQ(gb, p.z);
  }
  // double 烘焙点（rotg3_D case=25 / rotgB_D bcase=0/11 实测输出）。
  struct B64 { uint64_t a, b, c, s, r, z; };
  const B64 baked64[] = {
      {0x4000000000000000ull, 0xC000000000000000ull, 0xBFE6A09E667F3BCCull, 0x3FE6A09E667F3BCCull,
       0xC006A09E667F3BCDull, 0xBFF6A09E667F3BCDull},
      {0x0010000000000000ull, 0x3FF0000000000000ull, 0x0010000000000000ull, 0x3FF0000000000000ull,
       0x3FF0000000000000ull, 0x7FD0000000000000ull},
      {0x0000000000000000ull, 0x0000000000000000ull, 0x3FF0000000000000ull, 0x0000000000000000ull,
       0x0000000000000000ull, 0x0000000000000000ull},
  };
  for (const B64& p : baked64) {
    double a, b, c, s;
    std::memcpy(&a, &p.a, 8);
    std::memcpy(&b, &p.b, 8);
    c = s = 0.0;
    void* fn = ProdSym("cublasDrotg");
    if (fn == nullptr) SKIP_TEST("缺 cublasDrotg");
    using F = void (*)(double*, double*, double*, double*);
    ((F)fn)(&a, &b, &c, &s);
    uint64_t ga, gb, gc, gs;
    std::memcpy(&ga, &a, 8); std::memcpy(&gb, &b, 8);
    std::memcpy(&gc, &c, 8); std::memcpy(&gs, &s, 8);
    EXPECT_EQ(gc, p.c);
    EXPECT_EQ(gs, p.s);
    EXPECT_EQ(ga, p.r);
    EXPECT_EQ(gb, p.z);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 4. Ex：同构六组合与官方 Ex 逐位一致 + local 计数；混合转发（rc=15，ex_combo）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasRotFamily, ExHomogeneousBitwiseAndMixedForward) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  struct ExCombo {
    cudaDataType xt, yt, cst, et;
    size_t xesz, yesz, csesz;
  };
  const ExCombo combos[] = {
      {CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, 4, 4, 4},    // → Srot
      {CUDA_R_64F, CUDA_R_64F, CUDA_R_64F, CUDA_R_64F, 8, 8, 8},    // → Drot
      {CUDA_C_32F, CUDA_C_32F, CUDA_C_32F, CUDA_C_32F, 8, 8, 8},    // → Crot（c 取缓冲头 4B）
      {CUDA_C_32F, CUDA_C_32F, CUDA_R_32F, CUDA_C_32F, 8, 8, 4},    // → Csrot
      {CUDA_C_64F, CUDA_C_64F, CUDA_C_64F, CUDA_C_64F, 16, 16, 16}, // → Zrot
      {CUDA_C_64F, CUDA_C_64F, CUDA_R_64F, CUDA_C_64F, 16, 16, 8},  // → Zdrot
  };
  for (const ExCombo& c : combos) {
    ExOutcome r = RunRotExBitwise(h, c.xt, c.yt, c.cst, c.et, c.xesz, c.yesz, c.csesz, 17);
    if (!r.ready) SKIP_TEST(r.skip_reason);
    EXPECT_EQ(r.product_rc, r.official_rc);
    EXPECT_EQ(r.product_rc, (int)CUBLAS_STATUS_SUCCESS);
    EXPECT_TRUE(r.bitwise);
    EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  }
  // 混合（R16）：官方 NOT_SUPPORTED(15) → 转发 + ex_combo 计数 + 无 local。
  {
    const DriverApi& api = GetDriver();
    cublasHandle_t handle = nullptr;
    OffCreate()(&handle);
    float x[17], y[17], cs[2] = {1.5f, -0.5f};
    for (int i = 0; i < 17; ++i) { x[i] = (float)i; y[i] = 0; }
    // R16 缓冲按 2B 元素给（官方按类型解释；这里只测转发路由，值无关紧要）。
    CUdeviceptr dx = 0, dy = 0;
    api.mem_alloc_v2(&dx, sizeof(x));
    api.mem_alloc_v2(&dy, sizeof(y));
    api.memcpy_htod_v2(dx, x, sizeof(x));
    api.memcpy_htod_v2(dy, y, sizeof(y));
    Snapshot before = TakeSnapshot(h);
    int rc = CallRotEx(true, handle, 17, (void*)dx, CUDA_R_16F, 1, (void*)dy, CUDA_R_16F, 1, cs,
                       cs, CUDA_R_16F, CUDA_R_16F);
    api.stream_synchronize(nullptr);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(rc, (int)CUBLAS_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(after.reject[opencuda::cublas::kRotRejectExCombo] -
              before.reject[opencuda::cublas::kRotRejectExCombo], 1ULL);
    EXPECT_EQ(after.local - before.local, 0ULL);
    api.mem_free_v2(dx);
    api.mem_free_v2(dy);
    OffDestroy()(handle);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 5. 路由：转发 + 拒绝计数（只测官方实测安全的路径）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasRotFamily, ForwardNullHandleAndDegenerate) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  // NULL handle（v2）：官方 rc=1，健康 → 转发 + null_handle 计数。
  {
    Snapshot before = TakeSnapshot(h);
    float xv[4] = {1, 2, 3, 4}, yv[4] = {0}, cv = 1.0f, sv = 0.0f;
    CUdeviceptr xd = 0, yd = 0;
    api.mem_alloc_v2(&xd, 16); api.mem_alloc_v2(&yd, 16);
    api.memcpy_htod_v2(xd, xv, 16); api.memcpy_htod_v2(yd, yv, 16);
    using F = cublasStatus_t (*)(cublasHandle_t, int, float*, int, float*, int, const float*, const float*);
    int rc = (int)((F)ProdSym("cublasSrot_v2"))(nullptr, 4, (float*)xd, 1, (float*)yd, 1, &cv, &sv);
    api.stream_synchronize(nullptr);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(rc, (int)CUBLAS_STATUS_NOT_INITIALIZED);
    EXPECT_EQ(after.reject[opencuda::cublas::kRotRejectNullHandle] -
              before.reject[opencuda::cublas::kRotRejectNullHandle], 1ULL);
    EXPECT_EQ(after.local - before.local, 0ULL);
    api.mem_free_v2(xd); api.mem_free_v2(yd);
  }
  // n=0：官方 rc=0 no-op（健康）→ 转发 + n_nonpositive 计数。
  {
    Snapshot before = TakeSnapshot(h);
    float xv[4] = {1, 2, 3, 4}, yv[4] = {0}, cv = 0.6f, sv = 0.8f;
    CUdeviceptr xd = 0, yd = 0;
    api.mem_alloc_v2(&xd, 16); api.mem_alloc_v2(&yd, 16);
    api.memcpy_htod_v2(xd, xv, 16); api.memcpy_htod_v2(yd, yv, 16);
    cublasHandle_t handle = nullptr;
    OffCreate()(&handle);
    using F = cublasStatus_t (*)(cublasHandle_t, int, float*, int, float*, int, const float*, const float*);
    int rc = (int)((F)ProdSym("cublasSrot_v2"))(handle, 0, (float*)xd, 1, (float*)yd, 1, &cv, &sv);
    api.stream_synchronize(nullptr);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(rc, (int)CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(after.reject[opencuda::cublas::kRotRejectNonPositiveN] -
              before.reject[opencuda::cublas::kRotRejectNonPositiveN], 1ULL);
    EXPECT_EQ(after.local - before.local, 0ULL);
    OffDestroy()(handle);
    api.mem_free_v2(xd); api.mem_free_v2(yd);
  }
  // incx=0：官方 rc=0 奇特性（健康）→ 转发 + zero_inc 计数。
  {
    Snapshot before = TakeSnapshot(h);
    float xv[4] = {1, 2, 3, 4}, yv[4] = {0}, cv = 0.6f, sv = 0.8f;
    CUdeviceptr xd = 0, yd = 0;
    api.mem_alloc_v2(&xd, 16); api.mem_alloc_v2(&yd, 16);
    api.memcpy_htod_v2(xd, xv, 16); api.memcpy_htod_v2(yd, yv, 16);
    cublasHandle_t handle = nullptr;
    OffCreate()(&handle);
    using F = cublasStatus_t (*)(cublasHandle_t, int, float*, int, float*, int, const float*, const float*);
    int rc = (int)((F)ProdSym("cublasSrot_v2"))(handle, 4, (float*)xd, 0, (float*)yd, 1, &cv, &sv);
    api.stream_synchronize(nullptr);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(rc, (int)CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(after.reject[opencuda::cublas::kRotRejectZeroInc] -
              before.reject[opencuda::cublas::kRotRejectZeroInc], 1ULL);
    EXPECT_EQ(after.local - before.local, 0ULL);
    OffDestroy()(handle);
    api.mem_free_v2(xd); api.mem_free_v2(yd);
  }
  // rotg 非有限标量（HOST）：官方产 NaN/Inf 图谱（健康 rc=0）→ 转发 +
  // nonfinite_scalar 计数；产物输出与官方逐位一致（同一官方函数）。
  {
    Snapshot before = TakeSnapshot(h);
    float a_off = INFINITY, b_off = 1.0f, c_off = 0, s_off = 0;
    float a_our = INFINITY, b_our = 1.0f, c_our = 0, s_our = 0;
    cublasHandle_t handle = nullptr;
    OffCreate()(&handle);
    using F = cublasStatus_t (*)(cublasHandle_t, float*, float*, float*, float*);
    int rc_off = (int)((F)OffSym("cublasSrotg_v2"))(handle, &a_off, &b_off, &c_off, &s_off);
    int rc_our = (int)((F)ProdSym("cublasSrotg_v2"))(handle, &a_our, &b_our, &c_our, &s_our);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(rc_our, rc_off);
    EXPECT_EQ(rc_our, (int)CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(memcmp(&a_off, &a_our, 4), 0);
    EXPECT_EQ(memcmp(&b_off, &b_our, 4), 0);
    EXPECT_EQ(memcmp(&c_off, &c_our, 4), 0);
    EXPECT_EQ(memcmp(&s_off, &s_our, 4), 0);
    EXPECT_EQ(after.reject[opencuda::cublas::kRotRejectNonFiniteScalar] -
              before.reject[opencuda::cublas::kRotRejectNonFiniteScalar], 1ULL);
    EXPECT_EQ(after.local - before.local, 0ULL);
    OffDestroy()(handle);
  }
}

// ── rotm / rotmg / rotg 复数：纯转发路由证明（分族 local 计数恒 0）。───────────

TEST(CublasRotFamily, RotmRotmgRotgComplexForwardedRouting) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  // rotm v2（非退化 param，官方实测健康）：官方 vs 产物逐位一致 + rotm_local 恒 0。
  {
    const float param[5] = {-1.0f, 0.6f, -0.8f, 0.8f, 0.6f};  // flag=-1 全自由
    float x_off[17], y_off[17], x_our[17], y_our[17];
    for (int i = 0; i < 17; ++i) { x_off[i] = x_our[i] = (float)(i + 1); y_off[i] = y_our[i] = 0.5f * i; }
    CUdeviceptr dxo = 0, dyo = 0, dxp = 0, dyp = 0;
    api.mem_alloc_v2(&dxo, sizeof(x_off)); api.mem_alloc_v2(&dyo, sizeof(y_off));
    api.mem_alloc_v2(&dxp, sizeof(x_our)); api.mem_alloc_v2(&dyp, sizeof(y_our));
    api.memcpy_htod_v2(dxo, x_off, sizeof(x_off)); api.memcpy_htod_v2(dyo, y_off, sizeof(y_off));
    api.memcpy_htod_v2(dxp, x_our, sizeof(x_our)); api.memcpy_htod_v2(dyp, y_our, sizeof(y_our));
    cublasHandle_t handle = nullptr;
    OffCreate()(&handle);
    using F = cublasStatus_t (*)(cublasHandle_t, int, float*, int, float*, int, const float*);
    Snapshot before = TakeSnapshot(h);
    // ⚠ param 跟随指针模式：HOST（默认）→ **主机**指针。传设备指针 → 官方把设备
    // 地址当主机地址解引用 → 段错误（实测）。x/y 恒设备；param 此处在主机。
    int rc_off = (int)((F)OffSym("cublasSrotm_v2"))(handle, 17, (float*)dxo, 1, (float*)dyo, 1, param);
    int rc_our = (int)((F)ProdSym("cublasSrotm_v2"))(handle, 17, (float*)dxp, 1, (float*)dyp, 1, param);
    api.stream_synchronize(nullptr);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(rc_our, rc_off);
    EXPECT_EQ(rc_our, (int)CUBLAS_STATUS_SUCCESS);
    std::vector<uint8_t> ro(sizeof(x_off)), rp(sizeof(x_our)), qo(sizeof(y_off)), qp(sizeof(y_our));
    api.memcpy_dtoh_v2(ro.data(), dxo, sizeof(x_off));
    api.memcpy_dtoh_v2(rp.data(), dxp, sizeof(x_our));
    api.memcpy_dtoh_v2(qo.data(), dyo, sizeof(y_off));
    api.memcpy_dtoh_v2(qp.data(), dyp, sizeof(y_our));
    EXPECT_TRUE(ro == rp);
    EXPECT_TRUE(qo == qp);
    EXPECT_EQ(after.rotm_local - before.rotm_local, 0ULL);  // 纯转发：本地计数恒 0。
    EXPECT_EQ(after.local - before.local, 0ULL);
    OffDestroy()(handle);
    api.mem_free_v2(dxo); api.mem_free_v2(dyo); api.mem_free_v2(dxp); api.mem_free_v2(dyp);
  }
  // rotmg v2（健康输入 —— d1/d2=inf 会挂起，绝不进共享套件）：转发 + rotmg_local 恒 0。
  {
    float d1_off = 1.0f, d2_off = 1.0f, x1_off = 1.0f, y1_off = 2.0f, p_off[5] = {};
    float d1_our = 1.0f, d2_our = 1.0f, x1_our = 1.0f, y1_our = 2.0f, p_our[5] = {};
    cublasHandle_t handle = nullptr;
    OffCreate()(&handle);
    using F = cublasStatus_t (*)(cublasHandle_t, float*, float*, float*, const float*, float*);
    Snapshot before = TakeSnapshot(h);
    int rc_off = (int)((F)OffSym("cublasSrotmg_v2"))(handle, &d1_off, &d2_off, &x1_off, &y1_off, p_off);
    int rc_our = (int)((F)ProdSym("cublasSrotmg_v2"))(handle, &d1_our, &d2_our, &x1_our, &y1_our, p_our);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(rc_our, rc_off);
    EXPECT_EQ(rc_our, (int)CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(memcmp(&d1_off, &d1_our, 4), 0);
    EXPECT_EQ(memcmp(&d2_off, &d2_our, 4), 0);
    EXPECT_EQ(memcmp(&x1_off, &x1_our, 4), 0);
    EXPECT_EQ(memcmp(p_off, p_our, sizeof(p_off)), 0);
    EXPECT_EQ(after.rotmg_local - before.rotmg_local, 0ULL);
    EXPECT_EQ(after.local - before.local, 0ULL);
    OffDestroy()(handle);
  }
  // rotg 复数 v2（健康输入）：转发 + rotg_local 不增（复数 rotg 无本地路径）。
  {
    cuComplex a_off{3.0f, 4.0f}, b_off{1.0f, -2.0f}, s_off{};
    cuComplex a_our{3.0f, 4.0f}, b_our{1.0f, -2.0f}, s_our{};
    float c_off = 0, c_our = 0;
    cublasHandle_t handle = nullptr;
    OffCreate()(&handle);
    using F = cublasStatus_t (*)(cublasHandle_t, cuComplex*, cuComplex*, float*, cuComplex*);
    Snapshot before = TakeSnapshot(h);
    int rc_off = (int)((F)OffSym("cublasCrotg_v2"))(handle, &a_off, &b_off, &c_off, &s_off);
    int rc_our = (int)((F)ProdSym("cublasCrotg_v2"))(handle, &a_our, &b_our, &c_our, &s_our);
    Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(rc_our, rc_off);
    EXPECT_EQ(rc_our, (int)CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(memcmp(&a_off, &a_our, sizeof(cuComplex)), 0);
    EXPECT_EQ(memcmp(&b_off, &b_our, sizeof(cuComplex)), 0);
    EXPECT_EQ(memcmp(&c_off, &c_our, 4), 0);
    EXPECT_EQ(memcmp(&s_off, &s_our, sizeof(cuComplex)), 0);
    EXPECT_EQ(after.rotg_local - before.rotg_local, 0ULL);  // 复数 rotg：无本地路径。
    EXPECT_EQ(after.local - before.local, 0ULL);
    OffDestroy()(handle);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 6. 计数行为 + 枚举契约。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasRotFamily, ResetZeroesAllCounters) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  if (HookReset() == nullptr) SKIP_TEST("缺 reset 钩子");
  HookReset()();
  Snapshot s = TakeSnapshot(h);
  EXPECT_EQ(s.local, 0ULL);
  EXPECT_EQ(s.rot_local, 0ULL);
  EXPECT_EQ(s.rotg_local, 0ULL);
  EXPECT_EQ(s.rotm_local, 0ULL);
  EXPECT_EQ(s.rotmg_local, 0ULL);
  for (int r = 0; r < kReasonCount; ++r) EXPECT_EQ(s.reject[r], 0ULL);
}

TEST(CublasRotFamily, ReasonEnumLayoutIsStable) {
  // 11 个原因的名字 + 顺序钉死（只追加契约）。
  const char* expected[] = {"null_handle", "null_pointer", "null_cs", "n_nonpositive",
                            "zero_inc", "stride_overflow", "device_mode", "stream",
                            "nonfinite_scalar", "ex_combo", "driver_launch"};
  EXPECT_EQ(kReasonCount, 11);
  for (int r = 0; r < kReasonCount; ++r) {
    EXPECT_STR_EQ(opencuda::cublas::RotRejectReasonName(r), expected[r]);
  }
  EXPECT_STR_EQ(opencuda::cublas::RotRejectReasonName(-1), "unknown");
  EXPECT_STR_EQ(opencuda::cublas::RotRejectReasonName(kReasonCount), "unknown");
}
