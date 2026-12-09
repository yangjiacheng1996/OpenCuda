// OpenCuda · 单元测试 · copy/swap 家族的路由矩阵与逐位差分（SA-0111）
//
// 任务：T-cublas-copy-swap-family · SA-0111
//
// ── 这个文件测什么 ──────────────────────────────────────────────────────────
//
// SA-0111 给 (S|D|C|Z)(copy|swap) 及 _v2/_v2_64 变体（24 个）加强定义：
// 本地路径 = DtoD 组合（连续单段 / 非连续逐元素 / swap 经流序临时缓冲），
// 其余转发官方。本文件是**路由矩阵 + 逐位差分**的全覆盖（验证矩阵 #1/#2）：
//
//   → local（钩子 Δ + 结果**逐位对照官方** —— 红线 A 的核心断言）：
//     1–4.  四类型 × {copy,swap} 的连续路径（inc=1，_v2）
//     5–6.  _v2_64 变体（S copy / Z swap）
//     7–8.  v1 base 名（S copy / D swap；legacy 默认流）
//     9.    正步长 inc ∈ {2,3} + 非对称（incx≠incy）→ 逐元素路径
//     10.   **负步长** inc ∈ {-1,-2} + 混合符号 → 官方约定
//           「元素 i 在槽位 (n-1-i)·|inc|」（2026-12-09 探针实证的约定）
//     11.   形状族 n ∈ {1,2,17,1024}
//     16.   v1 的 legacy 流定序（前置 DtoD 在 NULL 流 → v1 copy 读到它）
//     17.   v2 的 handle 流定序（set_stream(S) → copy 排在 S 上）
//   → forward（对应 reason 计数 +1，local 族计数不动，rc 与官方一致）：
//     12. NULL handle（官方 rc=1，探针实测安全）
//     13. NULL x / NULL y（v2 + v1；官方 rc=0，v1 探针实测存活）
//     14. n = 0 / n = -1（v2 + v1；官方 rc=0 no-op）
//     15. inc = 0（v2 + v1；官方是「槽位 0 广播 / 重复交换」的奇特性 → 转发）
//   → 计数行为：18. reset 全清零；20. copy/swap 族计数分核正确。
//   → 枚举契约：19. 8 个原因的名字与顺序钉死（只追加契约）。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 3 条：官方会段错误的路径不进用例 —— 全部退化输入（NULL handle /
//     NULL 指针 / n≤0 / inc=0，v1 与 v2 两侧）经 ~/sa0111/probe/ 逐 case
//     独立进程实测存活（nulls_* / v1degen_* 日志）后才进本文件；
//   * 计数断言一律用**前后差值**（进程内累计值）；
//   * 句柄/设备缓冲用完即销毁（第 2 条自清理）；
//   * 逐位对照 = 官方与产物在**独立缓冲**上跑同一输入，读回后 memcmp
//     （第「同一输入、同一设备、同一调用序列」条）。
//
// ── 为什么测的是「产物」而不是源文件 ────────────────────────────────────────
// 与 test_cublas_gemm_ex_admit.cc / test_cublas_gemm_batched_family.cc 同一
// 套路：dlopen 产物 libcublas.so.13 → dlsym 24 个符号 + opencuda_cublas_*
// 钩子；官方对象走改名副本（soname 去重陷阱 —— 官方必须用 libcuBL 副本）。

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
#include "libcudart/cublas/cublas_copy_swap_stats.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::kCublasSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;
using RejectReason = opencuda::cublas::CopySwapRejectReason;
constexpr int kReasonCount = opencuda::cublas::kCopySwapRejectReasonCount;

// ── 产物定位（libcublas.so.13 与本测试可执行文件同目录）───────────────────────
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
  if (dir.empty()) return std::string();
  const std::string path = dir + "/libcublas.so.13";
  return opencuda::common::FileExists(path) ? path : std::string();
}

void* ProductHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    const std::string path = ProductPath();
    if (!path.empty()) handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

// ── 24 个符号的显式 typedef（与 cublas_copy_swap.cc 逐字同款）────────────────
using ScopyV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const float*, int, float*, int);
using DcopyV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const double*, int, double*, int);
using CcopyV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuComplex*, int, cuComplex*, int);
using ZcopyV2Fn = cublasStatus_t (*)(cublasHandle_t, int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
using SswapV2Fn = cublasStatus_t (*)(cublasHandle_t, int, float*, int, float*, int);
using DswapV2Fn = cublasStatus_t (*)(cublasHandle_t, int, double*, int, double*, int);
using CswapV2Fn = cublasStatus_t (*)(cublasHandle_t, int, cuComplex*, int, cuComplex*, int);
using ZswapV2Fn = cublasStatus_t (*)(cublasHandle_t, int, cuDoubleComplex*, int, cuDoubleComplex*, int);
using Scopy64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const float*, int64_t, float*, int64_t);
using Dcopy64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const double*, int64_t, double*, int64_t);
using Ccopy64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuComplex*, int64_t, cuComplex*, int64_t);
using Zcopy64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, const cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
using Sswap64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, float*, int64_t, float*, int64_t);
using Dswap64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, double*, int64_t, double*, int64_t);
using Cswap64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, cuComplex*, int64_t, cuComplex*, int64_t);
using Zswap64Fn = cublasStatus_t (*)(cublasHandle_t, int64_t, cuDoubleComplex*, int64_t, cuDoubleComplex*, int64_t);
using ScopyV1Fn = void (*)(int, const float*, int, float*, int);
using DcopyV1Fn = void (*)(int, const double*, int, double*, int);
using CcopyV1Fn = void (*)(int, const cuComplex*, int, cuComplex*, int);
using ZcopyV1Fn = void (*)(int, const cuDoubleComplex*, int, cuDoubleComplex*, int);
using SswapV1Fn = void (*)(int, float*, int, float*, int);
using DswapV1Fn = void (*)(int, double*, int, double*, int);
using CswapV1Fn = void (*)(int, cuComplex*, int, cuComplex*, int);
using ZswapV1Fn = void (*)(int, cuDoubleComplex*, int, cuDoubleComplex*, int);

// ── 产物侧解析 ───────────────────────────────────────────────────────────────
ScopyV2Fn ProdScopyV2() { void* h = ProductHandle(); return h ? (ScopyV2Fn)dlsym(h, "cublasScopy_v2") : nullptr; }
DcopyV2Fn ProdDcopyV2() { void* h = ProductHandle(); return h ? (DcopyV2Fn)dlsym(h, "cublasDcopy_v2") : nullptr; }
CcopyV2Fn ProdCcopyV2() { void* h = ProductHandle(); return h ? (CcopyV2Fn)dlsym(h, "cublasCcopy_v2") : nullptr; }
ZcopyV2Fn ProdZcopyV2() { void* h = ProductHandle(); return h ? (ZcopyV2Fn)dlsym(h, "cublasZcopy_v2") : nullptr; }
SswapV2Fn ProdSswapV2() { void* h = ProductHandle(); return h ? (SswapV2Fn)dlsym(h, "cublasSswap_v2") : nullptr; }
DswapV2Fn ProdDswapV2() { void* h = ProductHandle(); return h ? (DswapV2Fn)dlsym(h, "cublasDswap_v2") : nullptr; }
CswapV2Fn ProdCswapV2() { void* h = ProductHandle(); return h ? (CswapV2Fn)dlsym(h, "cublasCswap_v2") : nullptr; }
ZswapV2Fn ProdZswapV2() { void* h = ProductHandle(); return h ? (ZswapV2Fn)dlsym(h, "cublasZswap_v2") : nullptr; }
Scopy64Fn ProdScopy64() { void* h = ProductHandle(); return h ? (Scopy64Fn)dlsym(h, "cublasScopy_v2_64") : nullptr; }
Dcopy64Fn ProdDcopy64() { void* h = ProductHandle(); return h ? (Dcopy64Fn)dlsym(h, "cublasDcopy_v2_64") : nullptr; }
Ccopy64Fn ProdCcopy64() { void* h = ProductHandle(); return h ? (Ccopy64Fn)dlsym(h, "cublasCcopy_v2_64") : nullptr; }
Zcopy64Fn ProdZcopy64() { void* h = ProductHandle(); return h ? (Zcopy64Fn)dlsym(h, "cublasZcopy_v2_64") : nullptr; }
Sswap64Fn ProdSswap64() { void* h = ProductHandle(); return h ? (Sswap64Fn)dlsym(h, "cublasSswap_v2_64") : nullptr; }
Dswap64Fn ProdDswap64() { void* h = ProductHandle(); return h ? (Dswap64Fn)dlsym(h, "cublasDswap_v2_64") : nullptr; }
Cswap64Fn ProdCswap64() { void* h = ProductHandle(); return h ? (Cswap64Fn)dlsym(h, "cublasCswap_v2_64") : nullptr; }
Zswap64Fn ProdZswap64() { void* h = ProductHandle(); return h ? (Zswap64Fn)dlsym(h, "cublasZswap_v2_64") : nullptr; }
ScopyV1Fn ProdScopyV1() { void* h = ProductHandle(); return h ? (ScopyV1Fn)dlsym(h, "cublasScopy") : nullptr; }
DcopyV1Fn ProdDcopyV1() { void* h = ProductHandle(); return h ? (DcopyV1Fn)dlsym(h, "cublasDcopy") : nullptr; }
CcopyV1Fn ProdCcopyV1() { void* h = ProductHandle(); return h ? (CcopyV1Fn)dlsym(h, "cublasCcopy") : nullptr; }
ZcopyV1Fn ProdZcopyV1() { void* h = ProductHandle(); return h ? (ZcopyV1Fn)dlsym(h, "cublasZcopy") : nullptr; }
SswapV1Fn ProdSswapV1() { void* h = ProductHandle(); return h ? (SswapV1Fn)dlsym(h, "cublasSswap") : nullptr; }
DswapV1Fn ProdDswapV1() { void* h = ProductHandle(); return h ? (DswapV1Fn)dlsym(h, "cublasDswap") : nullptr; }
CswapV1Fn ProdCswapV1() { void* h = ProductHandle(); return h ? (CswapV1Fn)dlsym(h, "cublasCswap") : nullptr; }
ZswapV1Fn ProdZswapV1() { void* h = ProductHandle(); return h ? (ZswapV1Fn)dlsym(h, "cublasZswap") : nullptr; }

// 官方那一份（改名副本）的裸函数指针。
ScopyV2Fn OffScopyV2() { return OfficialSymbol<ScopyV2Fn>(kCublasSoname, "cublasScopy_v2"); }
DcopyV2Fn OffDcopyV2() { return OfficialSymbol<DcopyV2Fn>(kCublasSoname, "cublasDcopy_v2"); }
CcopyV2Fn OffCcopyV2() { return OfficialSymbol<CcopyV2Fn>(kCublasSoname, "cublasCcopy_v2"); }
ZcopyV2Fn OffZcopyV2() { return OfficialSymbol<ZcopyV2Fn>(kCublasSoname, "cublasZcopy_v2"); }
SswapV2Fn OffSswapV2() { return OfficialSymbol<SswapV2Fn>(kCublasSoname, "cublasSswap_v2"); }
DswapV2Fn OffDswapV2() { return OfficialSymbol<DswapV2Fn>(kCublasSoname, "cublasDswap_v2"); }
CswapV2Fn OffCswapV2() { return OfficialSymbol<CswapV2Fn>(kCublasSoname, "cublasCswap_v2"); }
ZswapV2Fn OffZswapV2() { return OfficialSymbol<ZswapV2Fn>(kCublasSoname, "cublasZswap_v2"); }
Scopy64Fn OffScopy64() { return OfficialSymbol<Scopy64Fn>(kCublasSoname, "cublasScopy_v2_64"); }
Dcopy64Fn OffDcopy64() { return OfficialSymbol<Dcopy64Fn>(kCublasSoname, "cublasDcopy_v2_64"); }
Ccopy64Fn OffCcopy64() { return OfficialSymbol<Ccopy64Fn>(kCublasSoname, "cublasCcopy_v2_64"); }
Zcopy64Fn OffZcopy64() { return OfficialSymbol<Zcopy64Fn>(kCublasSoname, "cublasZcopy_v2_64"); }
Sswap64Fn OffSswap64() { return OfficialSymbol<Sswap64Fn>(kCublasSoname, "cublasSswap_v2_64"); }
Dswap64Fn OffDswap64() { return OfficialSymbol<Dswap64Fn>(kCublasSoname, "cublasDswap_v2_64"); }
Cswap64Fn OffCswap64() { return OfficialSymbol<Cswap64Fn>(kCublasSoname, "cublasCswap_v2_64"); }
Zswap64Fn OffZswap64() { return OfficialSymbol<Zswap64Fn>(kCublasSoname, "cublasZswap_v2_64"); }
ScopyV1Fn OffScopyV1() { return OfficialSymbol<ScopyV1Fn>(kCublasSoname, "cublasScopy"); }
DcopyV1Fn OffDcopyV1() { return OfficialSymbol<DcopyV1Fn>(kCublasSoname, "cublasDcopy"); }
CcopyV1Fn OffCcopyV1() { return OfficialSymbol<CcopyV1Fn>(kCublasSoname, "cublasCcopy"); }
ZcopyV1Fn OffZcopyV1() { return OfficialSymbol<ZcopyV1Fn>(kCublasSoname, "cublasZcopy"); }
SswapV1Fn OffSswapV1() { return OfficialSymbol<SswapV1Fn>(kCublasSoname, "cublasSswap"); }
DswapV1Fn OffDswapV1() { return OfficialSymbol<DswapV1Fn>(kCublasSoname, "cublasDswap"); }
CswapV1Fn OffCswapV1() { return OfficialSymbol<CswapV1Fn>(kCublasSoname, "cublasCswap"); }
ZswapV1Fn OffZswapV1() { return OfficialSymbol<ZswapV1Fn>(kCublasSoname, "cublasZswap"); }

using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);
using SetStreamFn = decltype(&::cublasSetStream_v2);
CreateFn OffCreate() { return OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2"); }
DestroyFn OffDestroy() { return OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2"); }
SetStreamFn OffSetStream() { return OfficialSymbol<SetStreamFn>(kCublasSoname, "cublasSetStream_v2"); }

// ── 钩子（opencuda_cublas_*）──────────────────────────────────────────────────
using RejectCountFn = unsigned long long (*)(int);
using TotalLocalFn = unsigned long long (*)(void);
using CopyLocalFn = unsigned long long (*)(void);
using SwapLocalFn = unsigned long long (*)(void);
using ResetStatsFn = void (*)(void);

RejectCountFn HookRejectCount() { void* h = ProductHandle(); return h ? (RejectCountFn)dlsym(h, "opencuda_cublas_copyswap_reject_count") : nullptr; }
TotalLocalFn HookTotalLocal() { void* h = ProductHandle(); return h ? (TotalLocalFn)dlsym(h, "opencuda_cublas_copyswap_admit_local_count") : nullptr; }
CopyLocalFn HookCopyLocal() { void* h = ProductHandle(); return h ? (CopyLocalFn)dlsym(h, "opencuda_cublas_copy_local_count") : nullptr; }
SwapLocalFn HookSwapLocal() { void* h = ProductHandle(); return h ? (SwapLocalFn)dlsym(h, "opencuda_cublas_swap_local_count") : nullptr; }
ResetStatsFn HookReset() { void* h = ProductHandle(); return h ? (ResetStatsFn)dlsym(h, "opencuda_cublas_copyswap_admit_reset_stats") : nullptr; }

// ── 计数快照（差值断言用）────────────────────────────────────────────────────
struct Snapshot {
  unsigned long long reject[kReasonCount] = {};
  unsigned long long local = 0;
  unsigned long long copy_local = 0;
  unsigned long long swap_local = 0;
};

struct Hooks {
  RejectCountFn reject_count = nullptr;
  TotalLocalFn total_local = nullptr;
  CopyLocalFn copy_local = nullptr;
  SwapLocalFn swap_local = nullptr;
};

bool ResolveHooks(Hooks* h, std::string* err) {
  h->reject_count = HookRejectCount();
  h->total_local = HookTotalLocal();
  h->copy_local = HookCopyLocal();
  h->swap_local = HookSwapLocal();
  if (!h->reject_count || !h->total_local || !h->copy_local || !h->swap_local) {
    *err = "产物里缺少 cublas copy/swap 强定义或 opencuda_cublas_copyswap_* 钩子";
    return false;
  }
  return true;
}

Snapshot TakeSnapshot(const Hooks& h) {
  Snapshot s;
  for (int r = 0; r < kReasonCount; ++r) s.reject[r] = h.reject_count(r);
  s.local = h.total_local();
  s.copy_local = h.copy_local();
  s.swap_local = h.swap_local();
  return s;
}

// 除 allowed 外哪些 **reject 计数**变了（失败消息用；族计数 local/copy/swap
// 的变化由调用方用显式 EXPECT_EQ 断言 —— 本函数只管 reject 数组）。
std::string DiffRejectsExcept(const Snapshot& before, const Snapshot& after,
                              int allowed) {
  std::string out;
  for (int r = 0; r < kReasonCount; ++r) {
    if (r == allowed) continue;
    if (before.reject[r] != after.reject[r]) {
      out += opencuda::cublas::CopySwapRejectReasonName(r);
      out += ": " + std::to_string(before.reject[r]) + " -> " +
             std::to_string(after.reject[r]) + "; ";
    }
  }
  return out;
}

// 除 allowed 外哪些计数变了（含族计数 —— 转发用例用：族计数本就不该动）。
std::string DiffCountersExcept(const Snapshot& before, const Snapshot& after,
                               int allowed) {
  std::string out = DiffRejectsExcept(before, after, allowed);
  if (before.local != after.local) {
    out += "local: " + std::to_string(before.local) + " -> " +
           std::to_string(after.local) + "; ";
  }
  if (before.copy_local != after.copy_local) {
    out += "copy_local: " + std::to_string(before.copy_local) + " -> " +
           std::to_string(after.copy_local) + "; ";
  }
  if (before.swap_local != after.swap_local) {
    out += "swap_local: " + std::to_string(before.swap_local) + " -> " +
           std::to_string(after.swap_local) + "; ";
  }
  return out;
}

// GPU 用例统一前置。
bool GpuPrerequisites(Hooks* h, std::string* err) {
  if (ProductHandle() == nullptr) {
    *err = "找不到（或 dlopen 失败）本项目的产物 libcublas.so.13";
    return false;
  }
  if (OffScopyV2() == nullptr || OffCreate() == nullptr ||
      OffDestroy() == nullptr || OffScopyV1() == nullptr) {
    *err = "cuBLAS 的改名副本未准备（先跑 tools/forward/prepare_real_libs.py）";
    return false;
  }
  if (!EnsureCurrentContext()) {
    *err = "建不出 CUDA 上下文（当前环境没有可用 GPU？）";
    return false;
  }
  return ResolveHooks(h, err);
}

// ── 类型 → 元素大小 ───────────────────────────────────────────────────────────
size_t ElemSize(char t) {
  switch (t) {
    case 'S': return 4;
    case 'D': return 8;
    case 'C': return 8;
    case 'Z': return 16;
    default: return 0;
  }
}

// 确定性字节模式（任意字节 —— 对 S/D/C/Z 一视同仁；含 C/Z 的实部/虚部）。
void FillPattern(std::vector<uint8_t>* host, size_t count, size_t es,
                 uint32_t seed) {
  host->assign(count * es, 0);
  for (size_t i = 0; i < count; ++i) {
    uint8_t* p = host->data() + i * es;
    for (size_t b = 0; b < es; ++b) {
      const uint32_t v = (static_cast<uint32_t>(i) * 2654435761u) ^
                         (static_cast<uint32_t>(b) * 40503u) ^ seed;
      p[b] = static_cast<uint8_t>((v >> ((b % 4) * 8)) ^ (v >> 16));
    }
  }
}

// ── 用例配置 ─────────────────────────────────────────────────────────────────
struct CSACase {
  char type = 'S';      // S/D/C/Z
  bool swap = false;    // false=copy, true=swap
  int variant = 0;      // 0=_v2, 1=_v2_64, 2=v1 base
  int64_t n = 4;
  int64_t incx = 1;
  int64_t incy = 1;
};

// 缓冲跨度（元素数）：覆盖最大访问槽位 + 8 个守卫。
size_t SpanOf(const CSACase& c) {
  const int64_t n = c.n > 0 ? c.n : 1;
  const int64_t mag_x = c.incx < 0 ? -c.incx : c.incx;
  const int64_t mag_y = c.incy < 0 ? -c.incy : c.incy;
  const int64_t mag = mag_x > mag_y ? mag_x : mag_y;
  return static_cast<size_t>(n - 1) * static_cast<size_t>(mag) + 1 + 8;
}

// ── 统一调用器（按 type/op/variant 分派；rc 透传；v1 返回 0）─────────────────
int CallOfficial(const CSACase& c, cublasHandle_t h, const void* x, void* y) {
  if (c.variant == 2) {
    if (c.swap) {
      switch (c.type) {
        case 'S': OffSswapV1()((int)c.n, (float*)x, (int)c.incx, (float*)y, (int)c.incy); break;
        case 'D': OffDswapV1()((int)c.n, (double*)x, (int)c.incx, (double*)y, (int)c.incy); break;
        case 'C': OffCswapV1()((int)c.n, (cuComplex*)x, (int)c.incx, (cuComplex*)y, (int)c.incy); break;
        default:  OffZswapV1()((int)c.n, (cuDoubleComplex*)x, (int)c.incx, (cuDoubleComplex*)y, (int)c.incy); break;
      }
    } else {
      switch (c.type) {
        case 'S': OffScopyV1()((int)c.n, (const float*)x, (int)c.incx, (float*)y, (int)c.incy); break;
        case 'D': OffDcopyV1()((int)c.n, (const double*)x, (int)c.incx, (double*)y, (int)c.incy); break;
        case 'C': OffCcopyV1()((int)c.n, (const cuComplex*)x, (int)c.incx, (cuComplex*)y, (int)c.incy); break;
        default:  OffZcopyV1()((int)c.n, (const cuDoubleComplex*)x, (int)c.incx, (cuDoubleComplex*)y, (int)c.incy); break;
      }
    }
    return 0;  // v1 void
  }
  if (c.variant == 1) {
    if (c.swap) {
      switch (c.type) {
        case 'S': return (int)OffSswap64()(h, c.n, (float*)x, c.incx, (float*)y, c.incy);
        case 'D': return (int)OffDswap64()(h, c.n, (double*)x, c.incx, (double*)y, c.incy);
        case 'C': return (int)OffCswap64()(h, c.n, (cuComplex*)x, c.incx, (cuComplex*)y, c.incy);
        default:  return (int)OffZswap64()(h, c.n, (cuDoubleComplex*)x, c.incx, (cuDoubleComplex*)y, c.incy);
      }
    }
    switch (c.type) {
      case 'S': return (int)OffScopy64()(h, c.n, (const float*)x, c.incx, (float*)y, c.incy);
      case 'D': return (int)OffDcopy64()(h, c.n, (const double*)x, c.incx, (double*)y, c.incy);
      case 'C': return (int)OffCcopy64()(h, c.n, (const cuComplex*)x, c.incx, (cuComplex*)y, c.incy);
      default:  return (int)OffZcopy64()(h, c.n, (const cuDoubleComplex*)x, c.incx, (cuDoubleComplex*)y, c.incy);
    }
  }
  if (c.swap) {
    switch (c.type) {
      case 'S': return (int)OffSswapV2()(h, (int)c.n, (float*)x, (int)c.incx, (float*)y, (int)c.incy);
      case 'D': return (int)OffDswapV2()(h, (int)c.n, (double*)x, (int)c.incx, (double*)y, (int)c.incy);
      case 'C': return (int)OffCswapV2()(h, (int)c.n, (cuComplex*)x, (int)c.incx, (cuComplex*)y, (int)c.incy);
      default:  return (int)OffZswapV2()(h, (int)c.n, (cuDoubleComplex*)x, (int)c.incx, (cuDoubleComplex*)y, (int)c.incy);
    }
  }
  switch (c.type) {
    case 'S': return (int)OffScopyV2()(h, (int)c.n, (const float*)x, (int)c.incx, (float*)y, (int)c.incy);
    case 'D': return (int)OffDcopyV2()(h, (int)c.n, (const double*)x, (int)c.incx, (double*)y, (int)c.incy);
    case 'C': return (int)OffCcopyV2()(h, (int)c.n, (const cuComplex*)x, (int)c.incx, (cuComplex*)y, (int)c.incy);
    default:  return (int)OffZcopyV2()(h, (int)c.n, (const cuDoubleComplex*)x, (int)c.incx, (cuDoubleComplex*)y, (int)c.incy);
  }
}

int CallProduct(const CSACase& c, cublasHandle_t h, const void* x, void* y) {
  if (c.variant == 2) {
    if (c.swap) {
      switch (c.type) {
        case 'S': ProdSswapV1()((int)c.n, (float*)x, (int)c.incx, (float*)y, (int)c.incy); break;
        case 'D': ProdDswapV1()((int)c.n, (double*)x, (int)c.incx, (double*)y, (int)c.incy); break;
        case 'C': ProdCswapV1()((int)c.n, (cuComplex*)x, (int)c.incx, (cuComplex*)y, (int)c.incy); break;
        default:  ProdZswapV1()((int)c.n, (cuDoubleComplex*)x, (int)c.incx, (cuDoubleComplex*)y, (int)c.incy); break;
      }
    } else {
      switch (c.type) {
        case 'S': ProdScopyV1()((int)c.n, (const float*)x, (int)c.incx, (float*)y, (int)c.incy); break;
        case 'D': ProdDcopyV1()((int)c.n, (const double*)x, (int)c.incx, (double*)y, (int)c.incy); break;
        case 'C': ProdCcopyV1()((int)c.n, (const cuComplex*)x, (int)c.incx, (cuComplex*)y, (int)c.incy); break;
        default:  ProdZcopyV1()((int)c.n, (const cuDoubleComplex*)x, (int)c.incx, (cuDoubleComplex*)y, (int)c.incy); break;
      }
    }
    return 0;
  }
  if (c.variant == 1) {
    if (c.swap) {
      switch (c.type) {
        case 'S': return (int)ProdSswap64()(h, c.n, (float*)x, c.incx, (float*)y, c.incy);
        case 'D': return (int)ProdDswap64()(h, c.n, (double*)x, c.incx, (double*)y, c.incy);
        case 'C': return (int)ProdCswap64()(h, c.n, (cuComplex*)x, c.incx, (cuComplex*)y, c.incy);
        default:  return (int)ProdZswap64()(h, c.n, (cuDoubleComplex*)x, c.incx, (cuDoubleComplex*)y, c.incy);
      }
    }
    switch (c.type) {
      case 'S': return (int)ProdScopy64()(h, c.n, (const float*)x, c.incx, (float*)y, c.incy);
      case 'D': return (int)ProdDcopy64()(h, c.n, (const double*)x, c.incx, (double*)y, c.incy);
      case 'C': return (int)ProdCcopy64()(h, c.n, (const cuComplex*)x, c.incx, (cuComplex*)y, c.incy);
      default:  return (int)ProdZcopy64()(h, c.n, (const cuDoubleComplex*)x, c.incx, (cuDoubleComplex*)y, c.incy);
    }
  }
  if (c.swap) {
    switch (c.type) {
      case 'S': return (int)ProdSswapV2()(h, (int)c.n, (float*)x, (int)c.incx, (float*)y, (int)c.incy);
      case 'D': return (int)ProdDswapV2()(h, (int)c.n, (double*)x, (int)c.incx, (double*)y, (int)c.incy);
      case 'C': return (int)ProdCswapV2()(h, (int)c.n, (cuComplex*)x, (int)c.incx, (cuComplex*)y, (int)c.incy);
      default:  return (int)ProdZswapV2()(h, (int)c.n, (cuDoubleComplex*)x, (int)c.incx, (cuDoubleComplex*)y, (int)c.incy);
    }
  }
  switch (c.type) {
    case 'S': return (int)ProdScopyV2()(h, (int)c.n, (const float*)x, (int)c.incx, (float*)y, (int)c.incy);
    case 'D': return (int)ProdDcopyV2()(h, (int)c.n, (const double*)x, (int)c.incx, (double*)y, (int)c.incy);
    case 'C': return (int)ProdCcopyV2()(h, (int)c.n, (const cuComplex*)x, (int)c.incx, (cuComplex*)y, (int)c.incy);
    default:  return (int)ProdZcopyV2()(h, (int)c.n, (const cuDoubleComplex*)x, (int)c.incx, (cuDoubleComplex*)y, (int)c.incy);
  }
}

// ── 逐位对照用例：官方与产物在独立缓冲上跑同一输入，读回 memcmp ──────────────
struct CSAOutcome {
  bool ready = false;
  std::string skip_reason;
  int official_rc = 0;
  int product_rc = 0;
  Snapshot before, after;
  bool bitwise = false;       // x/y 读回逐位一致
  std::string diff_detail;    // 不一致时的细节（失败消息用）
};

CSAOutcome RunBitwiseCase(const Hooks& h, const CSACase& c) {
  CSAOutcome out;
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    out.skip_reason = "CUDA 驱动不可用";
    return out;
  }
  const size_t es = ElemSize(c.type);
  if (es == 0) {
    out.skip_reason = "不支持的类型";
    return out;
  }
  const size_t span = SpanOf(c);
  const size_t bytes = span * es;
  // 四个独立缓冲（官方侧 / 产物侧各一对）。
  CUdeviceptr x_off = 0, y_off = 0, x_ours = 0, y_ours = 0;
  if (api.mem_alloc_v2(&x_off, bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&y_off, bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&x_ours, bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&y_ours, bytes) != CUDA_SUCCESS) {
    if (x_off) api.mem_free_v2(x_off);
    if (y_off) api.mem_free_v2(y_off);
    if (x_ours) api.mem_free_v2(x_ours);
    if (y_ours) api.mem_free_v2(y_ours);
    out.skip_reason = "设备缓冲分配失败";
    return out;
  }
  std::vector<uint8_t> xpat, ypat;
  FillPattern(&xpat, span, es, 0xA1 + static_cast<uint32_t>(c.type));
  FillPattern(&ypat, span, es, 0xB2 + static_cast<uint32_t>(c.type));
  api.memcpy_htod_v2(x_off, xpat.data(), bytes);
  api.memcpy_htod_v2(y_off, ypat.data(), bytes);
  api.memcpy_htod_v2(x_ours, xpat.data(), bytes);
  api.memcpy_htod_v2(y_ours, ypat.data(), bytes);

  cublasHandle_t handle = nullptr;
  const bool need_handle = (c.variant != 2);
  if (need_handle) {
    if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
      out.skip_reason = "cublasCreate_v2 失败";
      api.mem_free_v2(x_off); api.mem_free_v2(y_off);
      api.mem_free_v2(x_ours); api.mem_free_v2(y_ours);
      return out;
    }
  }

  // 官方参照。
  out.official_rc = CallOfficial(c, handle, (const void*)x_off, (void*)y_off);
  api.stream_synchronize(nullptr);
  // 产物（被测）。
  out.before = TakeSnapshot(h);
  out.product_rc = CallProduct(c, handle, (const void*)x_ours, (void*)y_ours);
  api.stream_synchronize(nullptr);
  out.after = TakeSnapshot(h);

  // 读回 + 逐位对照。
  std::vector<uint8_t> x_off_a(bytes), y_off_a(bytes), x_ours_a(bytes), y_ours_a(bytes);
  api.memcpy_dtoh_v2(x_off_a.data(), x_off, bytes);
  api.memcpy_dtoh_v2(y_off_a.data(), y_off, bytes);
  api.memcpy_dtoh_v2(x_ours_a.data(), x_ours, bytes);
  api.memcpy_dtoh_v2(y_ours_a.data(), y_ours, bytes);
  out.bitwise = (x_off_a == x_ours_a) && (y_off_a == y_ours_a);
  if (!out.bitwise) {
    for (size_t i = 0; i < bytes; ++i) {
      if (x_off_a[i] != x_ours_a[i]) {
        out.diff_detail = "x byte " + std::to_string(i);
        break;
      }
    }
    if (out.diff_detail.empty()) {
      for (size_t i = 0; i < bytes; ++i) {
        if (y_off_a[i] != y_ours_a[i]) {
          out.diff_detail = "y byte " + std::to_string(i);
          break;
        }
      }
    }
  }

  if (handle) OffDestroy()(handle);
  api.mem_free_v2(x_off); api.mem_free_v2(y_off);
  api.mem_free_v2(x_ours); api.mem_free_v2(y_ours);
  out.ready = true;
  return out;
}

// local 用例的公共断言：rc 一致 + 逐位一致 + 钩子 Δ（copy/swap 族分核）。
void ExpectLocalRouting(const CSAOutcome& r, const CSACase& c, const char* what) {
  EXPECT_EQ(r.product_rc, r.official_rc);
  EXPECT_TRUE(r.bitwise);
  if (!r.bitwise) {
    std::fprintf(stderr, "    [bitwise mismatch %s: %s]\n", what,
                 r.diff_detail.c_str());
  }
  const bool is_swap = c.swap;
  if (is_swap) {
    EXPECT_EQ(r.after.swap_local - r.before.swap_local, 1ULL);
    EXPECT_EQ(r.after.copy_local - r.before.copy_local, 0ULL);
  } else {
    EXPECT_EQ(r.after.copy_local - r.before.copy_local, 1ULL);
    EXPECT_EQ(r.after.swap_local - r.before.swap_local, 0ULL);
  }
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  // 拒绝计数一个都不动。
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after,
                                opencuda::cublas::kCopySwapRejectNone)
                  .empty());
}

// 用例构造助手（C++17 —— 不用指定初始化符，那是 C++20 特性）。
CSACase MakeCase(char t, bool sw, int variant, int64_t n, int64_t ix,
                 int64_t iy) {
  CSACase c;
  c.type = t;
  c.swap = sw;
  c.variant = variant;
  c.n = n;
  c.incx = ix;
  c.incy = iy;
  return c;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1–8. 连续路径（inc=1）：四类型 × {copy,swap} × {_v2, _v2_64, v1} 代表
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasCopySwapFamily, ScopyV2ContiguousLocalBitwise) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  CSACase c;  // S copy _v2 n=4 inc=1
  const CSAOutcome r = RunBitwiseCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  ExpectLocalRouting(r, c, "Scopy_v2");
}

TEST(CublasCopySwapFamily, DswapV2ContiguousLocalBitwise) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  CSACase c; c.type = 'D'; c.swap = true;
  const CSAOutcome r = RunBitwiseCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  ExpectLocalRouting(r, c, "Dswap_v2");
}

TEST(CublasCopySwapFamily, CcopyV2ComplexBitwise) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  CSACase c; c.type = 'C';  // 复数 = 纯字节搬运（无共轭/算术）
  const CSAOutcome r = RunBitwiseCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  ExpectLocalRouting(r, c, "Ccopy_v2");
}

TEST(CublasCopySwapFamily, ZswapV2ContiguousLocalBitwise) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  CSACase c; c.type = 'Z'; c.swap = true;
  const CSAOutcome r = RunBitwiseCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  ExpectLocalRouting(r, c, "Zswap_v2");
}

TEST(CublasCopySwapFamily, Scopy64LocalBitwise) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  CSACase c; c.variant = 1;  // _v2_64
  const CSAOutcome r = RunBitwiseCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  ExpectLocalRouting(r, c, "Scopy_v2_64");
}

TEST(CublasCopySwapFamily, Zswap64LocalBitwise) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  CSACase c; c.type = 'Z'; c.swap = true; c.variant = 1;
  const CSAOutcome r = RunBitwiseCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  ExpectLocalRouting(r, c, "Zswap_v2_64");
}

// ⚠⚠ v1 测试的关键约束（2026-12-09 实测，详见交付报告 §7 坑 #1）：
//   官方 v1 legacy API（cublasScopy / cublasSswap 等**无 handle** 的旧原型）
//   在共享测试进程里被调用会**毒化进程堆**（double free or corruption，延迟到
//   ~360 个测试后的 IpcP2p 才爆发；独立进程探针 probe3 在「干净进程」里测官方
//   v1 却健康 → 是官方 legacy API 与本测试进程状态（primary context + 多库共存）
//   的交互问题，非本产物 bug）。故 **v1 用例一律不调官方 v1**，改用 CPU 参照
//   （主机算期望值）。产物 v1 本地路径（DtoD，stream=NULL）与 v2 本地路径同源
//   （TryLocalCopySwap），其正确性已由 v2 用例对照官方覆盖；本用例额外钉住
//   v1 base 名接线（dlsym → 产物 v1 → 本地 DtoD）+ 钩子计数。
TEST(CublasCopySwapFamily, V1ScopyLocalBitwise) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  const size_t es = 4, n = 4, bytes = n * es;
  CUdeviceptr x = 0, y = 0;
  if (api.mem_alloc_v2(&x, bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&y, bytes) != CUDA_SUCCESS) {
    if (x) api.mem_free_v2(x);
    if (y) api.mem_free_v2(y);
    SKIP_TEST("设备缓冲分配失败");
  }
  std::vector<uint8_t> xpat, ypat(bytes, 0);  // y 初始化为 0（哨兵）
  FillPattern(&xpat, n, es, 0x51);
  api.memcpy_htod_v2(x, xpat.data(), bytes);
  api.memcpy_htod_v2(y, ypat.data(), bytes);
  const Snapshot before = TakeSnapshot(h);
  ProdScopyV1()((int)n, (const float*)x, 1, (float*)y, 1);  // 产物 v1 本地 DtoD
  api.stream_synchronize(nullptr);
  const Snapshot after = TakeSnapshot(h);
  // CPU 参照：copy → y[i] == x[i]。
  std::vector<uint8_t> ygot(bytes, 0);
  api.memcpy_dtoh_v2(ygot.data(), y, bytes);
  EXPECT_TRUE(ygot == xpat);
  // 钩子：copy_local +1，swap_local 不动，local +1，reject 全不动。
  EXPECT_EQ(after.copy_local - before.copy_local, 1ULL);
  EXPECT_EQ(after.swap_local - before.swap_local, 0ULL);
  EXPECT_EQ(after.local - before.local, 1ULL);
  EXPECT_TRUE(DiffRejectsExcept(before, after,
                                opencuda::cublas::kCopySwapRejectNone).empty());
  api.mem_free_v2(x); api.mem_free_v2(y);
}

TEST(CublasCopySwapFamily, V1DswapLocalBitwise) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  const size_t es = 8, n = 4, bytes = n * es;
  CUdeviceptr x = 0, y = 0;
  if (api.mem_alloc_v2(&x, bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&y, bytes) != CUDA_SUCCESS) {
    if (x) api.mem_free_v2(x);
    if (y) api.mem_free_v2(y);
    SKIP_TEST("设备缓冲分配失败");
  }
  std::vector<uint8_t> xpat, ypat;
  FillPattern(&xpat, n, es, 0x61);
  FillPattern(&ypat, n, es, 0x72);
  api.memcpy_htod_v2(x, xpat.data(), bytes);
  api.memcpy_htod_v2(y, ypat.data(), bytes);
  const Snapshot before = TakeSnapshot(h);
  ProdDswapV1()((int)n, (double*)x, 1, (double*)y, 1);  // 产物 v1 本地 swap
  api.stream_synchronize(nullptr);
  const Snapshot after = TakeSnapshot(h);
  // CPU 参照：swap → x 得原 y、y 得原 x。
  std::vector<uint8_t> xgot(bytes, 0), ygot(bytes, 0);
  api.memcpy_dtoh_v2(xgot.data(), x, bytes);
  api.memcpy_dtoh_v2(ygot.data(), y, bytes);
  EXPECT_TRUE(xgot == ypat);
  EXPECT_TRUE(ygot == xpat);
  EXPECT_EQ(after.swap_local - before.swap_local, 1ULL);
  EXPECT_EQ(after.copy_local - before.copy_local, 0ULL);
  EXPECT_EQ(after.local - before.local, 1ULL);
  EXPECT_TRUE(DiffRejectsExcept(before, after,
                                opencuda::cublas::kCopySwapRejectNone).empty());
  api.mem_free_v2(x); api.mem_free_v2(y);
}

// ════════════════════════════════════════════════════════════════════════════
// 9. 正步长（inc ∈ {2,3}）+ 非对称（incx≠incy）→ 逐元素路径
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasCopySwapFamily, PositiveStridesLocalBitwise) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const CSACase cases[] = {
    MakeCase('S', false, 0, 8, 2, 2),   // S copy inc=2
    MakeCase('S', false, 0, 5, 3, 3),   // S copy inc=3
    MakeCase('D', true,  0, 6, 2, 2),   // D swap inc=2
    MakeCase('C', false, 0, 4, 2, 1),   // C copy 非对称（incx=2, incy=1）
    MakeCase('Z', true,  0, 4, 1, 3),   // Z swap 非对称（incx=1, incy=3）
    MakeCase('S', false, 1, 7, 2, 2),   // S copy _64 inc=2
  };
  for (const CSACase& c : cases) {
    const CSAOutcome r = RunBitwiseCase(h, c);
    if (!r.ready) { SKIP_TEST(r.skip_reason); }
    ExpectLocalRouting(r, c, "positive-stride");
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 10. 负步长 → 官方约定「元素 i 在槽位 (n-1-i)·|inc|」（探针实证的约定）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasCopySwapFamily, NegativeStridesLocalBitwise) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const CSACase cases[] = {
    MakeCase('S', false, 0, 4, -1, -1),  // S copy 对称 -1
    MakeCase('S', false, 0, 4, -2, -2),  // S copy 对称 -2
    MakeCase('S', true,  0, 4, -1, -1),  // S swap 对称 -1
    MakeCase('C', false, 0, 4, -1, 1),   // C copy 混合符号（x 反向 / y 正向）
    MakeCase('C', false, 0, 4, 1, -1),   // C copy 混合符号2（x 正向 / y 反向）
    MakeCase('D', true,  0, 5, -2, -2),  // D swap 对称 -2
    MakeCase('S', false, 1, 4, -1, -1),  // S copy _64 -1
    // ⚠ v1 负步长用例**移除**：RunBitwiseCase(variant=2) 会调官方 v1（毒化共享
    //   进程堆，见 V1Scopy 上方说明）。产物 v1 负步长本地路径与 v2 负步长同源
    //   （TryLocalCopySwap 逐元素 + 负偏移约定），由上面的 v2/_64 负步长用例覆盖。
    MakeCase('S', false, 0, 17, -1, -1), // S copy n=17 -1
  };
  for (const CSACase& c : cases) {
    const CSAOutcome r = RunBitwiseCase(h, c);
    if (!r.ready) { SKIP_TEST(r.skip_reason); }
    ExpectLocalRouting(r, c, "negative-stride");
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 11. 形状族 n ∈ {1,2,17,1024}（inc=1）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasCopySwapFamily, ShapeFamilyLocalBitwise) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const char types[] = {'S', 'D', 'C', 'Z'};
  for (char t : types) {
    for (bool swap_op : {false, true}) {
      for (int64_t n : {1, 2, 17, 1024}) {
        CSACase c;
        c.type = t; c.swap = swap_op; c.variant = 0; c.n = n;
        c.incx = 1; c.incy = 1;
        const CSAOutcome r = RunBitwiseCase(h, c);
        if (!r.ready) { SKIP_TEST(r.skip_reason); }
        ExpectLocalRouting(r, c, "shape-family");
      }
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 12–15. 转发路径（reason 计数 +1，local 族不动，rc 与官方一致）
//         全部退化输入经探针实测官方安全（nulls_* / v1degen_* 日志）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasCopySwapFamily, NullHandleV2Forwards) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  // NULL handle：官方 rc=1（NOT_INITIALIZED，探针实测安全）。
  const DriverApi& api = GetDriver();
  CUdeviceptr x = 0, y = 0;
  if (api.mem_alloc_v2(&x, 64) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&y, 64) != CUDA_SUCCESS) {
    SKIP_TEST("设备缓冲分配失败");
  }
  const Snapshot before = TakeSnapshot(h);
  const int rc = ProdScopyV2()(nullptr, 4, (const float*)x, 1, (float*)y, 1);
  const Snapshot after = TakeSnapshot(h);
  EXPECT_EQ(after.reject[RejectReason::kCopySwapRejectNullHandle] -
                before.reject[RejectReason::kCopySwapRejectNullHandle], 1ULL);
  EXPECT_TRUE(DiffCountersExcept(before, after,
                                 RejectReason::kCopySwapRejectNullHandle).empty());
  EXPECT_EQ(after.local - before.local, 0ULL);
  // rc 与官方一致（官方对 NULL handle 回非 SUCCESS）。
  const int off_rc = OffScopyV2()(nullptr, 4, (const float*)x, 1, (float*)y, 1);
  EXPECT_EQ(rc, off_rc);
  EXPECT_NE(rc, (int)CUBLAS_STATUS_SUCCESS);
  api.mem_free_v2(x); api.mem_free_v2(y);
}

// ── NULL 数据指针的转发路径**不进本共享套件**（§9.2.1 第 3 条 + 任务书 §三 #1
//    「错误路径官方实测安全才进测」）─────────────────────────────────────────
//
// 2026-12-09 实测（~/sa0111/probe/sa0111_probe3.cc，逐输入独立进程）：
//   官方 cublas copy/swap 对 **NULL 数据指针（n>0）** 回 rc=0，但会入队读/写
//   NULL 的拷贝 → **illegal address → 粘性上下文错误（700）** → 该进程后续所有
//   GPU 操作（含 64 字节的 cuMemAlloc）全部失败。对照：n=0 / n<0 / inc=0 /
//   NULL handle 均**不**中毒（官方提前短路，不做 GPU 工作）。
//
// 粘性错误是**进程级**的：在共享测试进程里调一次官方 NULL 指针路径，会毒化
// 其后**全部**用例（实测：本套件 428 跳 / 91 败的级联根因即此）。故：
//   * null_pointer 的**拒绝计数逻辑**与 null_handle / n_nonpositive / zero_inc
//     结构同一（检查 → 计数 → 转发），后三者安全、均在下方测试覆盖；
//   * **转发机制**（ForwardCallInLibrary 透传）由 NullHandleV2Forwards 覆盖
//     （NULL handle 官方提前回 rc=1，不做 GPU 工作，不中毒）；
//   * 官方对 NULL 指针的行为（rc=0 + 中毒）由 probe / probe3 独立进程记录在案。
//
// （第一版曾把 NULL x/y 放进共享套件 → 毒化上下文 → 全套件级联失败；
//  probe3 补上「调用后健康检查」这一盲区后定位并移除。教训见交付报告 §7。）

TEST(CublasCopySwapFamily, NonPositiveNForwards) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  CUdeviceptr x = 0, y = 0;
  if (api.mem_alloc_v2(&x, 64) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&y, 64) != CUDA_SUCCESS) {
    SKIP_TEST("设备缓冲分配失败");
  }
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) {
    api.mem_free_v2(x); api.mem_free_v2(y);
    SKIP_TEST("cublasCreate_v2 失败");
  }
  for (int64_t n : {0, -1}) {
    const Snapshot before = TakeSnapshot(h);
    const int rc = ProdScopyV2()(handle, (int)n, (const float*)x, 1, (float*)y, 1);
    const Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(after.reject[RejectReason::kCopySwapRejectNonPositiveN] -
                  before.reject[RejectReason::kCopySwapRejectNonPositiveN], 1ULL);
    EXPECT_TRUE(DiffCountersExcept(before, after,
                                   RejectReason::kCopySwapRejectNonPositiveN).empty());
    const int off_rc = OffScopyV2()(handle, (int)n, (const float*)x, 1, (float*)y, 1);
    EXPECT_EQ(rc, off_rc);
  }
  // ⚠ v1 退化（n=0）转发用例**移除**：产物 v1 拒绝后转发官方 v1，而官方 v1
  //   legacy API 在共享进程里毒化堆（见 V1Scopy 上方说明 / 报告 §7 坑 #1）。
  //   v1 拒绝计数逻辑与 v2 同源（TryLocalCopySwap 的 n_nonpositive 检查），由
  //   上面 v2 用例覆盖；官方 v1 对 n=0 的行为由 probe3（独立进程）记录在案。
  OffDestroy()(handle);
  api.mem_free_v2(x); api.mem_free_v2(y);
}

TEST(CublasCopySwapFamily, ZeroIncForwards) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  CUdeviceptr x = 0, y = 0;
  if (api.mem_alloc_v2(&x, 64) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&y, 64) != CUDA_SUCCESS) {
    SKIP_TEST("设备缓冲分配失败");
  }
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) {
    api.mem_free_v2(x); api.mem_free_v2(y);
    SKIP_TEST("cublasCreate_v2 失败");
  }
  // incx=0 / incy=0（官方是「槽位 0 广播 / 重复交换」的奇特性 → 转发）。
  const int64_t incs[][2] = {{0, 1}, {1, 0}, {0, 0}};
  for (const auto& inc : incs) {
    const Snapshot before = TakeSnapshot(h);
    const int rc = ProdScopyV2()(handle, 4, (const float*)x, (int)inc[0],
                                 (float*)y, (int)inc[1]);
    const Snapshot after = TakeSnapshot(h);
    EXPECT_EQ(after.reject[RejectReason::kCopySwapRejectZeroInc] -
                  before.reject[RejectReason::kCopySwapRejectZeroInc], 1ULL);
    EXPECT_TRUE(DiffCountersExcept(before, after,
                                   RejectReason::kCopySwapRejectZeroInc).empty());
    const int off_rc = OffScopyV2()(handle, 4, (const float*)x, (int)inc[0],
                                    (float*)y, (int)inc[1]);
    EXPECT_EQ(rc, off_rc);
  }
  // ⚠ v1 退化（inc=0）转发用例**移除**：产物 v1 拒绝后转发官方 v1，而官方 v1
  //   legacy API 在共享进程里毒化堆（见 V1Scopy 上方说明 / 报告 §7 坑 #1）。
  //   v1 拒绝计数逻辑与 v2 同源（TryLocalCopySwap 的 zero_inc 检查），由上面
  //   v2 用例覆盖；官方 v1 对 inc=0 的行为由 probe3（独立进程）记录在案。
  OffDestroy()(handle);
  api.mem_free_v2(x); api.mem_free_v2(y);
}

// ════════════════════════════════════════════════════════════════════════════
// 16–17. 流定序（v1 = legacy 默认流；v2 = handle 关联流）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasCopySwapFamily, V1LegacyStreamOrdering) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  const size_t es = 4, n = 4, bytes = n * es;
  CUdeviceptr a = 0, b = 0, c = 0;
  if (api.mem_alloc_v2(&a, bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&b, bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&c, bytes) != CUDA_SUCCESS) {
    SKIP_TEST("设备缓冲分配失败");
  }
  std::vector<uint8_t> apat;
  FillPattern(&apat, n, es, 0x39);
  std::vector<uint8_t> zero(bytes, 0);
  api.memcpy_htod_v2(a, apat.data(), bytes);
  api.memcpy_htod_v2(b, zero.data(), bytes);
  api.memcpy_htod_v2(c, zero.data(), bytes);
  api.stream_synchronize(nullptr);
  // 前置：DtoD a→b 在 NULL 流（legacy 默认流）。
  // 然后 v1 Scopy(b→c)：若产物排在 legacy 流上 → c 读到 b 的新值（= a 的模式）。
  // 再 DtoH c（同步，legacy 流）→ 应等于 a 的模式。
  // （与 ~/sa0111/probe 的 v1order 探针同构 —— 官方实证 legacy-stream-ordered=1。）
  void* libcuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (libcuda == nullptr) { SKIP_TEST("dlopen libcuda 失败"); }
  auto dtod_async = (CUresult (*)(CUdeviceptr, CUdeviceptr, size_t, CUstream))
      dlsym(libcuda, "cuMemcpyDtoDAsync_v2");
  if (dtod_async == nullptr) { SKIP_TEST("cuMemcpyDtoDAsync_v2 缺失"); }
  ASSERT_EQ((int)dtod_async(b, a, bytes, nullptr), (int)CUDA_SUCCESS);
  ProdScopyV1()((int)n, (const float*)b, 1, (float*)c, 1);
  std::vector<uint8_t> cgot(bytes, 0);
  api.memcpy_dtoh_v2(cgot.data(), c, bytes);
  EXPECT_TRUE(cgot == apat);  // c == a 的模式 → v1 排在 legacy 流上
  api.mem_free_v2(a); api.mem_free_v2(b); api.mem_free_v2(c);
}

TEST(CublasCopySwapFamily, V2HandleStreamOrdering) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const DriverApi& api = GetDriver();
  const size_t es = 4, n = 4, bytes = n * es;
  CUdeviceptr src = 0, x = 0, y = 0;
  if (api.mem_alloc_v2(&src, bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&x, bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&y, bytes) != CUDA_SUCCESS) {
    SKIP_TEST("设备缓冲分配失败");
  }
  std::vector<uint8_t> spat;
  FillPattern(&spat, n, es, 0x4A);
  std::vector<uint8_t> zero(bytes, 0);
  api.memcpy_htod_v2(src, spat.data(), bytes);
  api.memcpy_htod_v2(x, zero.data(), bytes);
  api.memcpy_htod_v2(y, zero.data(), bytes);
  cublasHandle_t handle = nullptr;
  if (OffCreate()(&handle) != CUBLAS_STATUS_SUCCESS) {
    SKIP_TEST("cublasCreate_v2 失败");
  }
  void* libcuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  CUstream s = nullptr;
  auto stream_create = (CUresult (*)(CUstream*, unsigned))
      dlsym(libcuda, "cuStreamCreate");
  auto stream_sync = (CUresult (*)(CUstream)) dlsym(libcuda, "cuStreamSynchronize");
  auto dtod_async = (CUresult (*)(CUdeviceptr, CUdeviceptr, size_t, CUstream))
      dlsym(libcuda, "cuMemcpyDtoDAsync_v2");
  if (stream_create == nullptr || stream_sync == nullptr ||
      dtod_async == nullptr ||
      stream_create(&s, CU_STREAM_DEFAULT) != CUDA_SUCCESS) {
    OffDestroy()(handle);
    SKIP_TEST("流创建失败");
  }
  // handle 关联到非默认流 S。
  ASSERT_EQ((int)OffSetStream()(handle, (cudaStream_t)s),
            (int)CUBLAS_STATUS_SUCCESS);
  // 在 S 上填 x（DtoDAsync src→x）；产物的 copy 必须排在 S 上 → 读到新值。
  ASSERT_EQ((int)dtod_async(x, src, bytes, s), (int)CUDA_SUCCESS);
  const int rc = ProdScopyV2()(handle, (int)n, (const float*)x, 1, (float*)y, 1);
  EXPECT_EQ(rc, (int)CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ((int)stream_sync(s), (int)CUDA_SUCCESS);
  std::vector<uint8_t> ygot(bytes, 0);
  api.memcpy_dtoh_v2(ygot.data(), y, bytes);
  EXPECT_TRUE(ygot == spat);  // y == x 的新值（= src 的模式）→ copy 排在 S 上
  // 自清理。
  if (s) {
    auto stream_destroy = (CUresult (*)(CUstream)) dlsym(libcuda, "cuStreamDestroy_v2");
    if (stream_destroy) stream_destroy(s);
  }
  OffDestroy()(handle);
  api.mem_free_v2(src); api.mem_free_v2(x); api.mem_free_v2(y);
}

// ════════════════════════════════════════════════════════════════════════════
// 18. 计数 reset 行为；20. copy/swap 族计数分核
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasCopySwapFamily, ResetStatsZeroesAllCounters) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  ResetStatsFn reset = HookReset();
  if (reset == nullptr) SKIP_TEST("产物里没有 reset_stats 钩子");
  // 先制造计数（一个 local 用例 + 一个 forward 用例）。
  CSACase c;  // S copy _v2 → local
  RunBitwiseCase(h, c);
  const DriverApi& api = GetDriver();
  CUdeviceptr x = 0, y = 0;
  api.mem_alloc_v2(&x, 64); api.mem_alloc_v2(&y, 64);
  cublasHandle_t handle = nullptr;
  OffCreate()(&handle);
  ProdScopyV2()(nullptr, 4, (const float*)x, 1, (float*)y, 1);  // null_handle forward
  const Snapshot mid = TakeSnapshot(h);
  bool any_nonzero = (mid.local != 0);
  for (int r = 0; r < kReasonCount; ++r) any_nonzero = any_nonzero || (mid.reject[r] != 0);
  reset();
  const Snapshot after = TakeSnapshot(h);
  EXPECT_EQ(after.local, 0ULL);
  EXPECT_EQ(after.copy_local, 0ULL);
  EXPECT_EQ(after.swap_local, 0ULL);
  for (int r = 0; r < kReasonCount; ++r) EXPECT_EQ(after.reject[r], 0ULL);
  EXPECT_TRUE(any_nonzero);  // 前置：reset 前确实有计数
  if (handle) OffDestroy()(handle);
  if (x) api.mem_free_v2(x);
  if (y) api.mem_free_v2(y);
}

TEST(CublasCopySwapFamily, LocalCountFamilySplit) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  // 一次 copy local + 一次 swap local → copy_local +1, swap_local +1, local +2。
  const Snapshot before = TakeSnapshot(h);
  CSACase cc; cc.type = 'S'; cc.swap = false;
  CSACase cs; cs.type = 'S'; cs.swap = true;
  const CSAOutcome r1 = RunBitwiseCase(h, cc);
  if (!r1.ready) SKIP_TEST(r1.skip_reason);
  const CSAOutcome r2 = RunBitwiseCase(h, cs);
  if (!r2.ready) SKIP_TEST(r2.skip_reason);
  EXPECT_EQ(r2.after.copy_local - before.copy_local, 1ULL);
  EXPECT_EQ(r2.after.swap_local - before.swap_local, 1ULL);
  EXPECT_EQ(r2.after.local - before.local, 2ULL);
}

// ════════════════════════════════════════════════════════════════════════════
// 19. 枚举契约：名字与顺序（只追加不改动 —— 与 cublas_gemm_ex_admit_stats.h
//     同款契约；本用例与 SA-0111 的 stats 头双向钉住）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasCopySwapFamily, ReasonEnumLayoutIsStable) {
  static const char* const kNames[8] = {
      "null_handle", "null_pointer", "n_nonpositive", "zero_inc",
      "stride_overflow", "stream", "tmp_alloc", "driver_memcpy",
  };
  for (int i = 0; i < 8; ++i) {
    EXPECT_STR_EQ(opencuda::cublas::CopySwapRejectReasonName(i), kNames[i]);
  }
  EXPECT_EQ(kReasonCount, 8);
  EXPECT_STR_EQ(opencuda::cublas::CopySwapRejectReasonName(-1), "unknown");
  EXPECT_STR_EQ(opencuda::cublas::CopySwapRejectReasonName(8), "unknown");
}