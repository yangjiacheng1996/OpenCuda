// OpenCuda · 单元测试 · 3m（Karatsuba）本地化 · 路由矩阵与数值（SA-0116）
//
// 任务：T-cublas-gemm3m-localization · SA-0116（EP→real 质量批）
//
// ── 这个文件测什么（验证矩阵 #2/#3）──────────────────────────────────────────
//
//   ✓ 接线状态（PM 2026-12-10 批准红线 B 有界例外）：10 个 3m 符号的强定义
//   （cublas_typed_gemm_c.cc/_z.cc）已接入本地编排（cublas_typed_gemm_3m.{h,cc}）
//   —— 合法调用走本地（c3m/z3m_local 计数），非法/缓冲失败/无上下文 → 转发兜底。
//   测试钩子 opencuda_cublas_typedgemm_3m_* 与符号体共享同一套编排函数。
//
//   → 本地（钩子 Δ + 数值容差 + 跨运行自洽）：
//     * C 族单次（4 形状 × 4 trans 代表组合）vs 官方 3m（rtol=1e-2/atol=1e-3）
//       + vs CPU Karatsuba 参考 + 跨运行逐位；C≡k 路由证明；
//     * Z 族单次（同上，rtol=1e-10/atol=1e-11）；
//     * Strided（batch=3，C≡k ×3）；Ex（C_32F 准入，C≡k）。
//   → 缓冲失败（红线 F）：注入槽位 0（首块失败）/ 槽位 4（4 块已分配后失败 →
//     清理路径）→ 3m_buf_fail Δ + done=false + C 不变 + 注入取消后池仍健康。
//   → 准入矩阵：null_handle / null_pointer / trans_a / shape_mnk / pointer_mode /
//     leading_dim / type（Ex 非准入）/ stride（负）/ batch_count（0）→ reason Δ
//     + done=false + local Δ0。
//   → binding 申报：10 符号仍 **T**（kGlobal —— 本批 binding 不变）。
//   → 接线后状态 + 接线路径缓冲失败回归：产物 cublasCgemm3m / cublasZgemm3m 走
//     本地（c3m/z3m_local Δ、3m_ep Δ0、C≡k）；注入槽位 0 → 符号转发（不崩、
//     3m_buf_fail Δ、官方结果正确）；取消注入 → 本地再次（池健康）。
//
// ── 口径（任务书红线 A）：3m = 容差 ───────────────────────────────────────────
//
//   SA-0116 探针（probe_3m_shape）：官方 3m = 标准 Karatsuba；fp32 max|karat−3m|
//   ≤1.22e-4（绝对，128×96×72 / ±8 值）、fp64 ≤4.26e-13。单测容差：
//   C 族 rtol=1e-2/atol=1e-3（≥8× 裕量）；Z 族 rtol=1e-10/atol=1e-11（≥23×）。
//   跨运行自洽：同输入跑两遍本地路径 → 逐位一致（memcmp）。
//   路由证明用 C≡k 精确等式（A/B 全 (1,0)、alpha=(1,0)、beta=(0,0) → C[i][j]=(k,0)，
//   小整数精确表示 —— SA-0115 同款论证）。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 1 条：期望值以官方实测为准（每个数值用例先跑官方拿参照）；
//   * 第 2 条：句柄/设备缓冲用完即销毁（cleanup）；
//   * 第 3 条：本文件只写实证安全的路径（NULL/病态经 SA-0115 探针 + 本文件
//     准入矩阵的 done=false 路径 —— 全部不触碰官方崩溃面）；
//   * 计数断言一律用**前后差值**（进程内累计值）。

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
#include "libcudart/cublas/cublas_typed_gemm_stats.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::kCublasSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::SymbolBinding;
using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;
using RejectReason = opencuda::cublas::TypedGemmRejectReason;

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
    if (!path.empty()) {
      handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
  }
  return handle;
}

// ── 钩子 typedef（与 src/libcudart/cublas/cublas_typed_gemm_3m.cc 逐字对齐）───
using Hook3mCgemmFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                         cublasOperation_t, int, int, int,
                                         const cuComplex*, const cuComplex*, int,
                                         const cuComplex*, int, const cuComplex*,
                                         cuComplex*, int, bool*);
using Hook3mZgemmFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                         cublasOperation_t, int, int, int,
                                         const cuDoubleComplex*,
                                         const cuDoubleComplex*, int,
                                         const cuDoubleComplex*, int,
                                         const cuDoubleComplex*, cuDoubleComplex*,
                                         int, bool*);
using Hook3mStridedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                           cublasOperation_t, int, int, int,
                                           const cuComplex*, const cuComplex*, int,
                                           long long, const cuComplex*, int,
                                           long long, const cuComplex*, cuComplex*,
                                           int, long long, int, bool*);
using Hook3mExFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                      cublasOperation_t, int, int, int,
                                      const cuComplex*, const void*, cudaDataType,
                                      int, const void*, cudaDataType, int,
                                      const cuComplex*, void*, cudaDataType, int,
                                      bool*);
using Hook3mInjectFn = void (*)(int);
using Hook3mU64Fn = unsigned long long (*)(void);
using RejectCountFn = unsigned long long (*)(int);
using LocalCountFn = unsigned long long (*)(void);

void* ProdSym(const char* name) {
  void* h = ProductHandle();
  return h == nullptr ? nullptr : dlsym(h, name);
}

Hook3mCgemmFn HookCgemm3m() {
  return reinterpret_cast<Hook3mCgemmFn>(ProdSym("opencuda_cublas_typedgemm_3m_cgemm"));
}
Hook3mZgemmFn HookZgemm3m() {
  return reinterpret_cast<Hook3mZgemmFn>(ProdSym("opencuda_cublas_typedgemm_3m_zgemm"));
}
Hook3mStridedFn HookCgemm3mStrided() {
  return reinterpret_cast<Hook3mStridedFn>(
      ProdSym("opencuda_cublas_typedgemm_3m_cgemm_strided"));
}
Hook3mExFn HookCgemm3mEx() {
  return reinterpret_cast<Hook3mExFn>(
      ProdSym("opencuda_cublas_typedgemm_3m_cgemm_ex"));
}
Hook3mInjectFn HookInjectAllocFail() {
  return reinterpret_cast<Hook3mInjectFn>(
      ProdSym("opencuda_cublas_typedgemm_3m_inject_alloc_fail"));
}
Hook3mU64Fn HookSplitLaunch() {
  return reinterpret_cast<Hook3mU64Fn>(
      ProdSym("opencuda_cublas_typedgemm_3m_split_launch_count"));
}
Hook3mU64Fn HookCombineLaunch() {
  return reinterpret_cast<Hook3mU64Fn>(
      ProdSym("opencuda_cublas_typedgemm_3m_combine_launch_count"));
}
RejectCountFn ProdRejectCount() {
  return reinterpret_cast<RejectCountFn>(
      ProdSym("opencuda_cublas_typedgemm_reject_count"));
}
LocalCountFn ProdC3mLocal() {
  return reinterpret_cast<LocalCountFn>(
      ProdSym("opencuda_cublas_typedgemm_c3m_local_count"));
}
LocalCountFn ProdZ3mLocal() {
  return reinterpret_cast<LocalCountFn>(
      ProdSym("opencuda_cublas_typedgemm_z3m_local_count"));
}
Hook3mU64Fn ProdFp32Launch() {
  return reinterpret_cast<Hook3mU64Fn>(
      ProdSym("opencuda_cublas_gemm_fp32_launch_count"));
}
Hook3mU64Fn ProdFp64Launch() {
  return reinterpret_cast<Hook3mU64Fn>(
      ProdSym("opencuda_cublas_typedgemm_fp64_launch_count"));
}

// ── 官方 / 产物符号（3m）──────────────────────────────────────────────────────
using Cgemm3mFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                     cublasOperation_t, int, int, int,
                                     const cuComplex*, const cuComplex*, int,
                                     const cuComplex*, int, const cuComplex*,
                                     cuComplex*, int);
using Zgemm3mFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                     cublasOperation_t, int, int, int,
                                     const cuDoubleComplex*, const cuDoubleComplex*,
                                     int, const cuDoubleComplex*, int,
                                     const cuDoubleComplex*, cuDoubleComplex*, int);
using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);
using SetPointerModeFn = decltype(&::cublasSetPointerMode_v2);
using GetStreamFn = decltype(&::cublasGetStream_v2);

Cgemm3mFn OfficialCgemm3m() {
  return OfficialSymbol<Cgemm3mFn>(kCublasSoname, "cublasCgemm3m");
}
Zgemm3mFn OfficialZgemm3m() {
  return OfficialSymbol<Zgemm3mFn>(kCublasSoname, "cublasZgemm3m");
}
CreateFn OfficialCreate() {
  return OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2");
}
DestroyFn OfficialDestroy() {
  return OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2");
}
SetPointerModeFn OfficialSetPointerMode() {
  return OfficialSymbol<SetPointerModeFn>(kCublasSoname, "cublasSetPointerMode_v2");
}
Cgemm3mFn ProductCgemm3m() {
  return reinterpret_cast<Cgemm3mFn>(ProdSym("cublasCgemm3m"));
}
Zgemm3mFn ProductZgemm3m() {
  return reinterpret_cast<Zgemm3mFn>(ProdSym("cublasZgemm3m"));
}

// ── 设备缓冲（与 test_cublas_typed_gemm_family.cc 同款）───────────────────────
struct DeviceBuffer {
  CUdeviceptr ptr = 0;
  size_t bytes = 0;
};

bool UploadC32(const std::vector<cuComplex>& host, DeviceBuffer* out) {
  const DriverApi& api = GetDriver();
  out->bytes = host.size() * sizeof(cuComplex);
  if (out->bytes == 0) return true;
  if (api.mem_alloc_v2(&out->ptr, out->bytes) != CUDA_SUCCESS) {
    out->ptr = 0;
    return false;
  }
  if (api.memcpy_htod_v2(out->ptr, host.data(), out->bytes) != CUDA_SUCCESS) {
    api.mem_free_v2(out->ptr);
    out->ptr = 0;
    return false;
  }
  return true;
}
bool DownloadC32(const DeviceBuffer& buffer, std::vector<cuComplex>* out) {
  const DriverApi& api = GetDriver();
  out->assign(buffer.bytes / sizeof(cuComplex), cuComplex{0.0f, 0.0f});
  if (buffer.bytes == 0) return true;
  return api.memcpy_dtoh_v2(out->data(), buffer.ptr, buffer.bytes) == CUDA_SUCCESS;
}
bool UploadC64(const std::vector<cuDoubleComplex>& host, DeviceBuffer* out) {
  const DriverApi& api = GetDriver();
  out->bytes = host.size() * sizeof(cuDoubleComplex);
  if (out->bytes == 0) return true;
  if (api.mem_alloc_v2(&out->ptr, out->bytes) != CUDA_SUCCESS) {
    out->ptr = 0;
    return false;
  }
  if (api.memcpy_htod_v2(out->ptr, host.data(), out->bytes) != CUDA_SUCCESS) {
    api.mem_free_v2(out->ptr);
    out->ptr = 0;
    return false;
  }
  return true;
}
bool DownloadC64(const DeviceBuffer& buffer, std::vector<cuDoubleComplex>* out) {
  const DriverApi& api = GetDriver();
  out->assign(buffer.bytes / sizeof(cuDoubleComplex),
              cuDoubleComplex{0.0, 0.0});
  if (buffer.bytes == 0) return true;
  return api.memcpy_dtoh_v2(out->data(), buffer.ptr, buffer.bytes) == CUDA_SUCCESS;
}
void FreeDevice(DeviceBuffer* buffer) {
  const DriverApi& api = GetDriver();
  if (buffer->ptr != 0) {
    api.mem_free_v2(buffer->ptr);
    buffer->ptr = 0;
  }
}

// ── 列主序打包 / 解包（与 SA-0115 同款）───────────────────────────────────────
template <typename T>
std::vector<T> PackA(const std::vector<T>& log_a, int m, int k, bool trans, int ld) {
  const int rows = trans ? k : m;
  const int cols = trans ? m : k;
  std::vector<T> storage(static_cast<size_t>(cols) * ld, T{});
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const T v = trans ? log_a[static_cast<size_t>(c) * k + r]
                        : log_a[static_cast<size_t>(r) * k + c];
      storage[static_cast<size_t>(c) * ld + r] = v;
    }
  }
  return storage;
}
template <typename T>
std::vector<T> PackB(const std::vector<T>& log_b, int n, int k, bool trans, int ld) {
  const int rows = trans ? n : k;
  const int cols = trans ? k : n;
  std::vector<T> storage(static_cast<size_t>(cols) * ld, T{});
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const T v = trans ? log_b[static_cast<size_t>(c) * n + r]
                        : log_b[static_cast<size_t>(r) * n + c];
      storage[static_cast<size_t>(c) * ld + r] = v;
    }
  }
  return storage;
}
template <typename T>
std::vector<T> PackC(const std::vector<T>& logical, int m, int n, int ld) {
  std::vector<T> storage(static_cast<size_t>(n) * ld, T{});
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      storage[static_cast<size_t>(j) * ld + i] = logical[static_cast<size_t>(i) * n + j];
    }
  }
  return storage;
}
template <typename T>
std::vector<T> UnpackC(const std::vector<T>& storage, int m, int n, int ld) {
  std::vector<T> logical(static_cast<size_t>(m) * n, T{});
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      logical[static_cast<size_t>(i) * n + j] =
          storage[static_cast<size_t>(j) * ld + i];
    }
  }
  return logical;
}

// ── CPU Karatsuba 参考（fp32/fp64 朴素；与 GPU 流水线同构：U/V 先算再 GEMM）───
template <typename T>
struct Cplx {
  T x, y;
};

template <typename T>
void CpuKaratsuba3m(const std::vector<Cplx<T>>& a, const std::vector<Cplx<T>>& b,
                    const std::vector<Cplx<T>>& c0, int m, int n, int k,
                    Cplx<T> alpha, Cplx<T> beta, std::vector<Cplx<T>>* out) {
  out->assign(static_cast<size_t>(m) * n, Cplx<T>{T(0), T(0)});
  std::vector<T> ar(static_cast<size_t>(m) * k), ai(ar.size());
  std::vector<T> br(static_cast<size_t>(k) * n), bi(br.size());
  for (int i = 0; i < m * k; ++i) {
    ar[i] = a[i].x;
    ai[i] = a[i].y;
  }
  for (int i = 0; i < k * n; ++i) {
    br[i] = b[i].x;
    bi[i] = b[i].y;
  }
  std::vector<T> u(ar.size()), v(br.size());
  for (size_t i = 0; i < ar.size(); ++i) u[i] = ar[i] + ai[i];
  for (size_t i = 0; i < br.size(); ++i) v[i] = br[i] + bi[i];
  std::vector<T> m1(static_cast<size_t>(m) * n), m2(m1.size()), m3(m1.size());
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      T a1 = T(0), a2 = T(0), a3 = T(0);
      for (int p = 0; p < k; ++p) {
        a1 += ar[static_cast<size_t>(i) * k + p] * br[static_cast<size_t>(p) * n + j];
        a2 += ai[static_cast<size_t>(i) * k + p] * bi[static_cast<size_t>(p) * n + j];
        a3 += u[static_cast<size_t>(i) * k + p] * v[static_cast<size_t>(p) * n + j];
      }
      m1[static_cast<size_t>(i) * n + j] = a1;
      m2[static_cast<size_t>(i) * n + j] = a2;
      m3[static_cast<size_t>(i) * n + j] = a3;
    }
  }
  for (int idx = 0; idx < m * n; ++idx) {
    const T p_re = m1[idx] - m2[idx];
    const T p_im = m3[idx] - m1[idx] - m2[idx];
    Cplx<T>& d = (*out)[idx];
    d.x = alpha.x * p_re - alpha.y * p_im + beta.x * c0[idx].x - beta.y * c0[idx].y;
    d.y = alpha.x * p_im + alpha.y * p_re + beta.x * c0[idx].y + beta.y * c0[idx].x;
  }
}

// ── 容差（SA-0116 探针钉死；≥8×/≥23× 裕量）──────────────────────────────────
constexpr double kC3mRtol = 1.0e-2;   // 任务书口径 rtol=1e-2
constexpr double kC3mAtol = 1.0e-3;   // 近零元素兜底（实测 max abs 1.22e-4 → 8×）
constexpr double kZ3mRtol = 1.0e-10;  // fp64 档位（SA-0115 §3 同款）
constexpr double kZ3mAtol = 1.0e-11;  // 实测 max abs 4.26e-13 → 23×

// 逐元素容差比对（复数：re/im 分量各自比）。返回不合法元素个数 + 最大绝对差。
template <typename T>
int CompareCplx(const std::vector<T>& actual, const std::vector<T>& expected,
                double rtol, double atol, double* max_diff) {
  if (actual.size() != expected.size()) {
    if (max_diff) *max_diff = 1e30;
    return 1;
  }
  int bad = 0;
  double worst = 0.0;
  for (size_t i = 0; i < actual.size(); ++i) {
    for (int comp = 0; comp < 2; ++comp) {
      const double got = comp == 0 ? static_cast<double>(actual[i].x)
                                   : static_cast<double>(actual[i].y);
      const double want = comp == 0 ? static_cast<double>(expected[i].x)
                                    : static_cast<double>(expected[i].y);
      const double diff = std::fabs(got - want);
      if (diff > worst) worst = diff;
      if (diff > atol + rtol * std::fabs(want)) ++bad;
    }
  }
  if (max_diff) *max_diff = worst;
  return bad;
}

// 同步句柄当前所在的流。
void SyncHandleStream(cublasHandle_t handle) {
  const DriverApi& api = GetDriver();
  GetStreamFn get_stream =
      OfficialSymbol<GetStreamFn>(kCublasSoname, "cublasGetStream_v2");
  cudaStream_t stream = nullptr;
  if (get_stream != nullptr && get_stream(handle, &stream) == CUBLAS_STATUS_SUCCESS) {
    api.stream_synchronize(reinterpret_cast<CUstream>(stream));
    return;
  }
  api.stream_synchronize(nullptr);
}

// ── 共用前置条件 ──────────────────────────────────────────────────────────────
cublasHandle_t PrepareCommon(std::string* reason) {
  if (ProductHandle() == nullptr) {
    *reason = "找不到（或 dlopen 失败）本项目的产物 libcublas.so.13";
    return nullptr;
  }
  if (HookCgemm3m() == nullptr || HookZgemm3m() == nullptr ||
      ProdC3mLocal() == nullptr || ProdRejectCount() == nullptr) {
    *reason = "产物里没有 3m 钩子（opencuda_cublas_typedgemm_3m_*）";
    return nullptr;
  }
  if (OfficialCgemm3m() == nullptr || OfficialCreate() == nullptr ||
      OfficialDestroy() == nullptr) {
    *reason = "cuBLAS 的改名副本未准备（或符号缺失）";
    return nullptr;
  }
  if (!EnsureCurrentContext()) {
    *reason = "建不出 CUDA 上下文（当前环境没有可用 GPU？）";
    return nullptr;
  }
  cublasHandle_t handle = nullptr;
  if (OfficialCreate()(&handle) != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
    *reason = "cublasCreate_v2 失败";
    return nullptr;
  }
  return handle;
}

// 确定性 LCG + 小整数优先测试值（与 SA-0115 同款 —— 非全 1，SA-0115 坑#1）。
struct Rng {
  uint64_t state = 0x9E3779B97F4A7C15ULL;
  double Next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<double>(state >> 11) / 9007199254740992.0;
  }
  double Range(double lo, double hi) { return lo + (hi - lo) * Next(); }
};

float F32Val(Rng& rng, int i) {
  switch (i % 8) {
    case 0: return 0.0f;
    case 1: return 1.0f;
    case 2: return -1.0f;
    case 3: return 0.5f;
    case 4: return -0.5f;
    case 5: return static_cast<float>(rng.Range(-2.0, 2.0));
    case 6: return static_cast<float>(rng.Range(-1.0, 1.0));
    default: return static_cast<float>(rng.Range(-8.0, 8.0));
  }
}
double F64Val(Rng& rng, int i) {
  switch (i % 8) {
    case 0: return 0.0;
    case 1: return 1.0;
    case 2: return -1.0;
    case 3: return 0.5;
    case 4: return -0.5;
    case 5: return rng.Range(-2.0, 2.0);
    case 6: return rng.Range(-1.0, 1.0);
    default: return rng.Range(-8.0, 8.0);
  }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 0 · binding 申报：10 符号仍 T（本批 binding 不变 —— 接线前强定义在 c.cc/_z.cc）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasTypedGemm3m, BindingTenSymbolsAreStrong) {
  const std::string path = ProductPath();
  if (path.empty()) {
    SKIP_TEST("找不到产物 libcublas.so.13");
  }
  const char* const symbols[] = {
      "cublasCgemm3m",             "cublasCgemm3m_64",
      "cublasCgemm3mBatched",      "cublasCgemm3mBatched_64",
      "cublasCgemm3mStridedBatched", "cublasCgemm3mStridedBatched_64",
      "cublasCgemm3mEx",           "cublasCgemm3mEx_64",
      "cublasZgemm3m",             "cublasZgemm3m_64",
  };
  for (const char* s : symbols) {
    const auto info = QueryDynamicSymbol(path, s);
    EXPECT_EQ(static_cast<int>(info.binding),
              static_cast<int>(SymbolBinding::kGlobal));
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.is_function);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 1 · C 族单次本地：数值（vs 官方 + vs CPU Karatsuba）+ 路由 + 跨运行自洽
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasTypedGemm3m, Cgemm3mLocalMatchesOfficialAndReference) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  auto hook = HookCgemm3m();
  auto official = OfficialCgemm3m();
  auto c3m_local = ProdC3mLocal();
  auto split = HookSplitLaunch();
  auto combine = HookCombineLaunch();
  auto fp32 = ProdFp32Launch();

  struct Case {
    int m, n, k;
    cublasOperation_t ta, tb;
  };
  // 4 形状 × trans 代表组合（探针同集；含跨 64-tile 边界的 65×63×33）。
  const Case cases[] = {
      {16, 12, 20, CUBLAS_OP_N, CUBLAS_OP_N},
      {48, 40, 24, CUBLAS_OP_T, CUBLAS_OP_N},
      {65, 63, 33, CUBLAS_OP_N, CUBLAS_OP_T},
      {128, 96, 72, CUBLAS_OP_T, CUBLAS_OP_T},
  };

  for (const auto& cs : cases) {
    const int m = cs.m, n = cs.n, k = cs.k;
    Rng rng;
    std::vector<cuComplex> log_a(m * k), log_b(k * n), c0(m * n);
    for (int i = 0; i < m * k; ++i)
      log_a[i] = cuComplex{F32Val(rng, i), F32Val(rng, i + 1)};
    for (int i = 0; i < k * n; ++i)
      log_b[i] = cuComplex{F32Val(rng, i), F32Val(rng, i + 3)};
    for (int i = 0; i < m * n; ++i)
      c0[i] = cuComplex{F32Val(rng, i), F32Val(rng, i + 5)};
    const cuComplex alpha{1.25f, 0.5f}, beta{0.5f, -0.25f};

    // leading dimension = 存储矩阵的行数（SA-0116 探针坑：trans 时 ≠ m/n）。
    const int lda = (cs.ta == CUBLAS_OP_T) ? k : m;
    const int ldb = (cs.tb == CUBLAS_OP_T) ? n : k;
    const std::vector<cuComplex> pa = PackA(log_a, m, k, cs.ta == CUBLAS_OP_T, lda);
    const std::vector<cuComplex> pb = PackB(log_b, n, k, cs.tb == CUBLAS_OP_T, ldb);
    const std::vector<cuComplex> pc = PackC(c0, m, n, m);
    DeviceBuffer ba, bb, bc_off, bc_loc, bc_loc2;
    if (!UploadC32(pa, &ba) || !UploadC32(pb, &bb) || !UploadC32(pc, &bc_off) ||
        !UploadC32(pc, &bc_loc) || !UploadC32(pc, &bc_loc2)) {
      OfficialDestroy()(handle);
      SKIP_TEST("设备分配/上传失败");
    }

    // 官方参照。
    const cublasStatus_t rc_off =
        official(handle, cs.ta, cs.tb, m, n, k, &alpha,
                 reinterpret_cast<const cuComplex*>(ba.ptr), lda,
                 reinterpret_cast<const cuComplex*>(bb.ptr), ldb, &beta,
                 reinterpret_cast<cuComplex*>(bc_off.ptr), m);
    SyncHandleStream(handle);
    ASSERT_EQ((int)rc_off, (int)CUBLAS_STATUS_SUCCESS);
    std::vector<cuComplex> raw_off(bc_off.bytes / 8);
    ASSERT_TRUE(DownloadC32(bc_off, &raw_off));
    const std::vector<cuComplex> l_off = UnpackC(raw_off, m, n, m);

    // 本地（钩子）×2（跨运行自洽）。
    const unsigned long long l_before = c3m_local();
    const uint64_t sp_before = split();
    const uint64_t cb_before = combine();
    const uint64_t f32_before = fp32();
    bool done = false;
    const cublasStatus_t rc_loc =
        hook(handle, cs.ta, cs.tb, m, n, k, &alpha,
             reinterpret_cast<const cuComplex*>(ba.ptr), lda,
             reinterpret_cast<const cuComplex*>(bb.ptr), ldb, &beta,
             reinterpret_cast<cuComplex*>(bc_loc.ptr), m, &done);
    SyncHandleStream(handle);
    EXPECT_TRUE(done);
    EXPECT_EQ((int)rc_loc, (int)CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(c3m_local() - l_before, 1ULL);
    EXPECT_EQ(split() - sp_before, 2ULL);       // split A + split B
    EXPECT_EQ(combine() - cb_before, 1ULL);     // combine ×1
    EXPECT_EQ(fp32() - f32_before, 3ULL);       // M1/M2/M3 实数 GEMM ×3
    bool done2 = false;
    hook(handle, cs.ta, cs.tb, m, n, k, &alpha,
         reinterpret_cast<const cuComplex*>(ba.ptr), lda,
         reinterpret_cast<const cuComplex*>(bb.ptr), ldb, &beta,
         reinterpret_cast<cuComplex*>(bc_loc2.ptr), m, &done2);
    SyncHandleStream(handle);

    std::vector<cuComplex> raw_loc(bc_loc.bytes / 8), raw_loc2(bc_loc2.bytes / 8);
    ASSERT_TRUE(DownloadC32(bc_loc, &raw_loc));
    ASSERT_TRUE(DownloadC32(bc_loc2, &raw_loc2));
    // 跨运行自洽：逐位一致。
    EXPECT_EQ(std::memcmp(raw_loc.data(), raw_loc2.data(), raw_loc.size() * 8), 0);
    const std::vector<cuComplex> l_loc = UnpackC(raw_loc, m, n, m);

    // vs 官方（rtol=1e-2/atol=1e-3）。
    double worst = 0.0;
    const int bad_off = CompareCplx(l_loc, l_off, kC3mRtol, kC3mAtol, &worst);
    EXPECT_EQ(bad_off, 0);
    if (bad_off != 0) {
      std::fprintf(stderr, "    %dx%dx%d vs official: %d bad, max|diff|=%.3e\n", m,
                   n, k, bad_off, worst);
    }

    // vs CPU Karatsuba 参考（同容差）。
    std::vector<Cplx<float>> la(m * k), lb(k * n), lc(m * n), lk(m * n);
    for (int i = 0; i < m * k; ++i) la[i] = Cplx<float>{log_a[i].x, log_a[i].y};
    for (int i = 0; i < k * n; ++i) lb[i] = Cplx<float>{log_b[i].x, log_b[i].y};
    for (int i = 0; i < m * n; ++i) lc[i] = Cplx<float>{c0[i].x, c0[i].y};
    CpuKaratsuba3m(la, lb, lc, m, n, k, Cplx<float>{alpha.x, alpha.y},
                   Cplx<float>{beta.x, beta.y}, &lk);
    std::vector<cuComplex> l_cpu(m * n);
    for (int i = 0; i < m * n; ++i)
      l_cpu[i] = cuComplex{lk[i].x, lk[i].y};
    const int bad_cpu = CompareCplx(l_loc, l_cpu, kC3mRtol, kC3mAtol, &worst);
    EXPECT_EQ(bad_cpu, 0);
    if (bad_cpu != 0) {
      std::fprintf(stderr, "    %dx%dx%d vs cpu-karatsuba: %d bad, max|diff|=%.3e\n",
                   m, n, k, bad_cpu, worst);
    }

    FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc_off);
    FreeDevice(&bc_loc); FreeDevice(&bc_loc2);
  }
  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 2 · C 族路由证明：C≡k 精确等式（A/B 全 (1,0)、alpha=(1,0)、beta=(0,0)）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasTypedGemm3m, Cgemm3mRoutingProofCEqualsK) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  auto hook = HookCgemm3m();
  auto c3m_local = ProdC3mLocal();

  const int m = 9, n = 7, k = 11;
  std::vector<cuComplex> a(m * k, cuComplex{1.0f, 0.0f});
  std::vector<cuComplex> b(k * n, cuComplex{1.0f, 0.0f});
  std::vector<cuComplex> c0(m * n, cuComplex{0.0f, 0.0f});
  const cuComplex alpha{1.0f, 0.0f}, beta{0.0f, 0.0f};
  const std::vector<cuComplex> pa = PackA(a, m, k, false, m);
  const std::vector<cuComplex> pb = PackB(b, n, k, false, k);
  const std::vector<cuComplex> pc = PackC(c0, m, n, m);
  DeviceBuffer ba, bb, bc;
  if (!UploadC32(pa, &ba) || !UploadC32(pb, &bb) || !UploadC32(pc, &bc)) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }
  const unsigned long long before = c3m_local();
  bool done = false;
  hook(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
       reinterpret_cast<const cuComplex*>(ba.ptr), m,
       reinterpret_cast<const cuComplex*>(bb.ptr), k, &beta,
       reinterpret_cast<cuComplex*>(bc.ptr), m, &done);
  SyncHandleStream(handle);
  EXPECT_TRUE(done);
  EXPECT_EQ(c3m_local() - before, 1ULL);
  std::vector<cuComplex> raw(pc.size());
  ASSERT_TRUE(DownloadC32(bc, &raw));
  const std::vector<cuComplex> l = UnpackC(raw, m, n, m);
  // C[i][j] = (k, 0) 精确（小整数 fp32 精确表示）。
  int bad = 0;
  for (int i = 0; i < m * n; ++i) {
    if (l[i].x != static_cast<float>(k) || l[i].y != 0.0f) ++bad;
  }
  EXPECT_EQ(bad, 0);
  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc);
  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 3 · Z 族单次本地：数值 + 路由 + 跨运行自洽
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasTypedGemm3m, Zgemm3mLocalMatchesOfficialAndReference) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  auto hook = HookZgemm3m();
  auto official = OfficialZgemm3m();
  auto z3m_local = ProdZ3mLocal();
  auto fp64 = ProdFp64Launch();

  struct Case {
    int m, n, k;
    cublasOperation_t ta, tb;
  };
  const Case cases[] = {
      {16, 12, 20, CUBLAS_OP_N, CUBLAS_OP_N},
      {48, 40, 24, CUBLAS_OP_T, CUBLAS_OP_N},
      {65, 63, 33, CUBLAS_OP_N, CUBLAS_OP_T},
      {128, 96, 72, CUBLAS_OP_T, CUBLAS_OP_T},
  };

  for (const auto& cs : cases) {
    const int m = cs.m, n = cs.n, k = cs.k;
    Rng rng;
    std::vector<cuDoubleComplex> log_a(m * k), log_b(k * n), c0(m * n);
    for (int i = 0; i < m * k; ++i)
      log_a[i] = cuDoubleComplex{F64Val(rng, i), F64Val(rng, i + 1)};
    for (int i = 0; i < k * n; ++i)
      log_b[i] = cuDoubleComplex{F64Val(rng, i), F64Val(rng, i + 3)};
    for (int i = 0; i < m * n; ++i)
      c0[i] = cuDoubleComplex{F64Val(rng, i), F64Val(rng, i + 5)};
    const cuDoubleComplex alpha{1.25, 0.5}, beta{0.5, -0.25};

    const int lda = (cs.ta == CUBLAS_OP_T) ? k : m;
    const int ldb = (cs.tb == CUBLAS_OP_T) ? n : k;
    const std::vector<cuDoubleComplex> pa =
        PackA(log_a, m, k, cs.ta == CUBLAS_OP_T, lda);
    const std::vector<cuDoubleComplex> pb =
        PackB(log_b, n, k, cs.tb == CUBLAS_OP_T, ldb);
    const std::vector<cuDoubleComplex> pc = PackC(c0, m, n, m);
    DeviceBuffer ba, bb, bc_off, bc_loc, bc_loc2;
    if (!UploadC64(pa, &ba) || !UploadC64(pb, &bb) || !UploadC64(pc, &bc_off) ||
        !UploadC64(pc, &bc_loc) || !UploadC64(pc, &bc_loc2)) {
      OfficialDestroy()(handle);
      SKIP_TEST("设备分配/上传失败");
    }

    const cublasStatus_t rc_off =
        official(handle, cs.ta, cs.tb, m, n, k, &alpha,
                 reinterpret_cast<const cuDoubleComplex*>(ba.ptr), lda,
                 reinterpret_cast<const cuDoubleComplex*>(bb.ptr), ldb, &beta,
                 reinterpret_cast<cuDoubleComplex*>(bc_off.ptr), m);
    SyncHandleStream(handle);
    ASSERT_EQ((int)rc_off, (int)CUBLAS_STATUS_SUCCESS);
    std::vector<cuDoubleComplex> raw_off(bc_off.bytes / 16);
    ASSERT_TRUE(DownloadC64(bc_off, &raw_off));
    const std::vector<cuDoubleComplex> l_off = UnpackC(raw_off, m, n, m);

    const unsigned long long z_before = z3m_local();
    const uint64_t f64_before = fp64();
    bool done = false;
    const cublasStatus_t rc_loc =
        hook(handle, cs.ta, cs.tb, m, n, k, &alpha,
             reinterpret_cast<const cuDoubleComplex*>(ba.ptr), lda,
             reinterpret_cast<const cuDoubleComplex*>(bb.ptr), ldb, &beta,
             reinterpret_cast<cuDoubleComplex*>(bc_loc.ptr), m, &done);
    SyncHandleStream(handle);
    EXPECT_TRUE(done);
    EXPECT_EQ((int)rc_loc, (int)CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(z3m_local() - z_before, 1ULL);
    EXPECT_EQ(fp64() - f64_before, 3ULL);  // M1/M2/M3（LaunchGemmFp64）
    bool done2 = false;
    hook(handle, cs.ta, cs.tb, m, n, k, &alpha,
         reinterpret_cast<const cuDoubleComplex*>(ba.ptr), lda,
         reinterpret_cast<const cuDoubleComplex*>(bb.ptr), ldb, &beta,
         reinterpret_cast<cuDoubleComplex*>(bc_loc2.ptr), m, &done2);
    SyncHandleStream(handle);

    std::vector<cuDoubleComplex> raw_loc(bc_loc.bytes / 16),
        raw_loc2(bc_loc2.bytes / 16);
    ASSERT_TRUE(DownloadC64(bc_loc, &raw_loc));
    ASSERT_TRUE(DownloadC64(bc_loc2, &raw_loc2));
    EXPECT_EQ(std::memcmp(raw_loc.data(), raw_loc2.data(), raw_loc.size() * 16), 0);
    const std::vector<cuDoubleComplex> l_loc = UnpackC(raw_loc, m, n, m);

    double worst = 0.0;
    const int bad_off = CompareCplx(l_loc, l_off, kZ3mRtol, kZ3mAtol, &worst);
    EXPECT_EQ(bad_off, 0);
    if (bad_off != 0) {
      std::fprintf(stderr, "    Z %dx%dx%d vs official: %d bad, max|diff|=%.3e\n", m,
                   n, k, bad_off, worst);
    }

    std::vector<Cplx<double>> la(m * k), lb(k * n), lc(m * n), lk(m * n);
    for (int i = 0; i < m * k; ++i) la[i] = Cplx<double>{log_a[i].x, log_a[i].y};
    for (int i = 0; i < k * n; ++i) lb[i] = Cplx<double>{log_b[i].x, log_b[i].y};
    for (int i = 0; i < m * n; ++i) lc[i] = Cplx<double>{c0[i].x, c0[i].y};
    CpuKaratsuba3m(la, lb, lc, m, n, k, Cplx<double>{alpha.x, alpha.y},
                   Cplx<double>{beta.x, beta.y}, &lk);
    std::vector<cuDoubleComplex> l_cpu(m * n);
    for (int i = 0; i < m * n; ++i)
      l_cpu[i] = cuDoubleComplex{lk[i].x, lk[i].y};
    const int bad_cpu = CompareCplx(l_loc, l_cpu, kZ3mRtol, kZ3mAtol, &worst);
    EXPECT_EQ(bad_cpu, 0);

    FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc_off);
    FreeDevice(&bc_loc); FreeDevice(&bc_loc2);
  }
  OfficialDestroy()(handle);
}

TEST(CublasTypedGemm3m, Zgemm3mRoutingProofCEqualsK) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  auto hook = HookZgemm3m();
  auto z3m_local = ProdZ3mLocal();

  const int m = 9, n = 7, k = 11;
  std::vector<cuDoubleComplex> a(m * k, cuDoubleComplex{1.0, 0.0});
  std::vector<cuDoubleComplex> b(k * n, cuDoubleComplex{1.0, 0.0});
  std::vector<cuDoubleComplex> c0(m * n, cuDoubleComplex{0.0, 0.0});
  const cuDoubleComplex alpha{1.0, 0.0}, beta{0.0, 0.0};
  const std::vector<cuDoubleComplex> pa = PackA(a, m, k, false, m);
  const std::vector<cuDoubleComplex> pb = PackB(b, n, k, false, k);
  const std::vector<cuDoubleComplex> pc = PackC(c0, m, n, m);
  DeviceBuffer ba, bb, bc;
  if (!UploadC64(pa, &ba) || !UploadC64(pb, &bb) || !UploadC64(pc, &bc)) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }
  const unsigned long long before = z3m_local();
  bool done = false;
  hook(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
       reinterpret_cast<const cuDoubleComplex*>(ba.ptr), m,
       reinterpret_cast<const cuDoubleComplex*>(bb.ptr), k, &beta,
       reinterpret_cast<cuDoubleComplex*>(bc.ptr), m, &done);
  SyncHandleStream(handle);
  EXPECT_TRUE(done);
  EXPECT_EQ(z3m_local() - before, 1ULL);
  std::vector<cuDoubleComplex> raw(pc.size());
  ASSERT_TRUE(DownloadC64(bc, &raw));
  const std::vector<cuDoubleComplex> l = UnpackC(raw, m, n, m);
  int bad = 0;
  for (int i = 0; i < m * n; ++i) {
    if (l[i].x != static_cast<double>(k) || l[i].y != 0.0) ++bad;
  }
  EXPECT_EQ(bad, 0);
  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc);
  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 4 · 缓冲失败（红线 F）：注入槽位 0 / 槽位 4 → 3m_buf_fail Δ + done=false +
//    C 不变 + 取消注入后池仍健康（清理路径验证）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasTypedGemm3m, Cgemm3mBufferFailInjectForwards) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  auto hook = HookCgemm3m();
  auto inject = HookInjectAllocFail();
  auto reject = ProdRejectCount();
  auto c3m_local = ProdC3mLocal();
  if (inject == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物里没有缓冲失败注入钩子");
  }
  inject(-1);  // 防御：确保初始为关闭。

  const int m = 12, n = 8, k = 10;
  std::vector<cuComplex> a(m * k, cuComplex{1.0f, 0.0f});
  std::vector<cuComplex> b(k * n, cuComplex{1.0f, 0.0f});
  std::vector<cuComplex> c0(m * n, cuComplex{0.25f, -0.5f});
  const cuComplex alpha{1.0f, 0.0f}, beta{0.0f, 0.0f};
  const std::vector<cuComplex> pa = PackA(a, m, k, false, m);
  const std::vector<cuComplex> pb = PackB(b, n, k, false, k);
  const std::vector<cuComplex> pc = PackC(c0, m, n, m);
  DeviceBuffer ba, bb, bc;
  if (!UploadC32(pa, &ba) || !UploadC32(pb, &bb) || !UploadC32(pc, &bc)) {
    inject(-1);
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }

  // 槽位 0：首块缓冲失败 → 什么都没分配 → 3m_buf_fail Δ + done=false + C 不变。
  const unsigned long long bf_before = reject((int)RejectReason::kTypedGemmReject3mBufFail);
  const unsigned long long l_before = c3m_local();
  inject(0);
  bool done = true;
  hook(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
       reinterpret_cast<const cuComplex*>(ba.ptr), m,
       reinterpret_cast<const cuComplex*>(bb.ptr), k, &beta,
       reinterpret_cast<cuComplex*>(bc.ptr), m, &done);
  SyncHandleStream(handle);
  EXPECT_FALSE(done);
  EXPECT_EQ(reject((int)RejectReason::kTypedGemmReject3mBufFail) - bf_before, 1ULL);
  EXPECT_EQ(c3m_local() - l_before, 0ULL);
  std::vector<cuComplex> raw(pc.size());
  ASSERT_TRUE(DownloadC32(bc, &raw));
  EXPECT_EQ(std::memcmp(raw.data(), pc.data(), pc.size() * 8), 0);  // C 不变。

  // 槽位 4：前 4 块已分配 → 第 5 块失败 → 清理（释放前 4 块）→ 同样转发 + C 不变。
  inject(4);
  done = true;
  hook(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
       reinterpret_cast<const cuComplex*>(ba.ptr), m,
       reinterpret_cast<const cuComplex*>(bb.ptr), k, &beta,
       reinterpret_cast<cuComplex*>(bc.ptr), m, &done);
  SyncHandleStream(handle);
  EXPECT_FALSE(done);
  EXPECT_EQ(reject((int)RejectReason::kTypedGemmReject3mBufFail) - bf_before, 2ULL);
  ASSERT_TRUE(DownloadC32(bc, &raw));
  EXPECT_EQ(std::memcmp(raw.data(), pc.data(), pc.size() * 8), 0);

  // 取消注入 → 池仍健康（清理路径没有泄漏/破坏）→ 本地成功 + C≡k。
  inject(-1);
  const unsigned long long l_after = c3m_local();
  done = false;
  hook(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
       reinterpret_cast<const cuComplex*>(ba.ptr), m,
       reinterpret_cast<const cuComplex*>(bb.ptr), k, &beta,
       reinterpret_cast<cuComplex*>(bc.ptr), m, &done);
  SyncHandleStream(handle);
  EXPECT_TRUE(done);
  EXPECT_EQ(c3m_local() - l_after, 1ULL);
  ASSERT_TRUE(DownloadC32(bc, &raw));
  const std::vector<cuComplex> l = UnpackC(raw, m, n, m);
  int bad = 0;
  for (int i = 0; i < m * n; ++i) {
    if (l[i].x != static_cast<float>(k) || l[i].y != 0.0f) ++bad;
  }
  EXPECT_EQ(bad, 0);

  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc);
  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 5 · 准入矩阵：各 reason Δ + done=false + local Δ0（全部实证安全路径）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasTypedGemm3m, Cgemm3mAdmissionMatrix) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  auto hook = HookCgemm3m();
  auto hook_strided = HookCgemm3mStrided();
  auto hook_ex = HookCgemm3mEx();
  auto reject = ProdRejectCount();
  auto c3m_local = ProdC3mLocal();
  auto set_mode = OfficialSetPointerMode();

  const int m = 8, n = 6, k = 10;
  std::vector<cuComplex> a(m * k, cuComplex{1.0f, 0.0f});
  std::vector<cuComplex> b(k * n, cuComplex{1.0f, 0.0f});
  std::vector<cuComplex> c0(m * n, cuComplex{0.0f, 0.0f});
  const cuComplex alpha{1.0f, 0.0f}, beta{0.0f, 0.0f};
  const std::vector<cuComplex> pa = PackA(a, m, k, false, m);
  const std::vector<cuComplex> pb = PackB(b, n, k, false, k);
  const std::vector<cuComplex> pc = PackC(c0, m, n, m);
  DeviceBuffer ba, bb, bc;
  if (!UploadC32(pa, &ba) || !UploadC32(pb, &bb) || !UploadC32(pc, &bc)) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }
  const cuComplex* pa_d = reinterpret_cast<const cuComplex*>(ba.ptr);
  const cuComplex* pb_d = reinterpret_cast<const cuComplex*>(bb.ptr);
  cuComplex* pc_d = reinterpret_cast<cuComplex*>(bc.ptr);

  // 每个子用例：reason Δ+1、done=false、c3m_local Δ0。
  struct Sub {
    RejectReason rr;
    void (*run)(cublasHandle_t, const cuComplex*, const cuComplex*, cuComplex*,
                Hook3mCgemmFn, Hook3mStridedFn, Hook3mExFn,
                SetPointerModeFn, cublasHandle_t);
  };
  bool done = true;

  // null_handle。
  {
    const unsigned long long b0 = reject((int)RejectReason::kTypedGemmRejectNullHandle);
    const unsigned long long l0 = c3m_local();
    done = true;
    hook(nullptr, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, pa_d, m, pb_d, k,
         &beta, pc_d, m, &done);
    EXPECT_FALSE(done);
    EXPECT_EQ(reject((int)RejectReason::kTypedGemmRejectNullHandle) - b0, 1ULL);
    EXPECT_EQ(c3m_local() - l0, 0ULL);
  }
  // null_pointer（A = NULL）。
  {
    const unsigned long long b0 = reject((int)RejectReason::kTypedGemmRejectNullPointer);
    done = true;
    hook(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, nullptr, m, pb_d, k,
         &beta, pc_d, m, &done);
    EXPECT_FALSE(done);
    EXPECT_EQ(reject((int)RejectReason::kTypedGemmRejectNullPointer) - b0, 1ULL);
  }
  // trans_a（CUBLAS_OP_C 不支持）。
  {
    const unsigned long long b0 = reject((int)RejectReason::kTypedGemmRejectTransA);
    done = true;
    hook(handle, CUBLAS_OP_C, CUBLAS_OP_N, m, n, k, &alpha, pa_d, m, pb_d, k,
         &beta, pc_d, m, &done);
    EXPECT_FALSE(done);
    EXPECT_EQ(reject((int)RejectReason::kTypedGemmRejectTransA) - b0, 1ULL);
  }
  // shape_mnk（m=0）。
  {
    const unsigned long long b0 = reject((int)RejectReason::kTypedGemmRejectShapeMnk);
    done = true;
    hook(handle, CUBLAS_OP_N, CUBLAS_OP_N, 0, n, k, &alpha, pa_d, m, pb_d, k,
         &beta, pc_d, m, &done);
    EXPECT_FALSE(done);
    EXPECT_EQ(reject((int)RejectReason::kTypedGemmRejectShapeMnk) - b0, 1ULL);
  }
  // pointer_mode（DEVICE）。
  {
    const unsigned long long b0 = reject((int)RejectReason::kTypedGemmRejectPointerMode);
    ASSERT_EQ((int)set_mode(handle, CUBLAS_POINTER_MODE_DEVICE),
              (int)CUBLAS_STATUS_SUCCESS);
    done = true;
    hook(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, pa_d, m, pb_d, k,
         &beta, pc_d, m, &done);
    EXPECT_FALSE(done);
    EXPECT_EQ(reject((int)RejectReason::kTypedGemmRejectPointerMode) - b0, 1ULL);
    ASSERT_EQ((int)set_mode(handle, CUBLAS_POINTER_MODE_HOST),
              (int)CUBLAS_STATUS_SUCCESS);
  }
  // leading_dim（trans=N 时 lda < m）。
  {
    const unsigned long long b0 = reject((int)RejectReason::kTypedGemmRejectLeadingDim);
    done = true;
    hook(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, pa_d, 1, pb_d, k,
         &beta, pc_d, m, &done);  // lda=1 < m=8
    EXPECT_FALSE(done);
    EXPECT_EQ(reject((int)RejectReason::kTypedGemmRejectLeadingDim) - b0, 1ULL);
  }
  // type（Ex 钩子：R_32F 非准入）。
  {
    const unsigned long long b0 = reject((int)RejectReason::kTypedGemmRejectType);
    done = true;
    hook_ex(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, pa_d, CUDA_R_32F, m,
            pb_d, CUDA_R_32F, k, &beta, pc_d, CUDA_R_32F, m, &done);
    EXPECT_FALSE(done);
    EXPECT_EQ(reject((int)RejectReason::kTypedGemmRejectType) - b0, 1ULL);
  }
  // stride（负）。
  {
    const unsigned long long b0 = reject((int)RejectReason::kTypedGemmRejectStride);
    done = true;
    hook_strided(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, pa_d, m, -1,
                 pb_d, k, -1, &beta, pc_d, m, -1, 3, &done);
    EXPECT_FALSE(done);
    EXPECT_EQ(reject((int)RejectReason::kTypedGemmRejectStride) - b0, 1ULL);
  }
  // batch_count（0）。
  {
    const unsigned long long b0 = reject((int)RejectReason::kTypedGemmRejectBatchCount);
    done = true;
    hook_strided(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, pa_d, m,
                 static_cast<long long>(m) * n, pb_d, k,
                 static_cast<long long>(k) * n, &beta, pc_d, m,
                 static_cast<long long>(m) * n, 0, &done);
    EXPECT_FALSE(done);
    EXPECT_EQ(reject((int)RejectReason::kTypedGemmRejectBatchCount) - b0, 1ULL);
  }

  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc);
  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 6 · Strided 本地（batch=3，C≡k ×3）+ Ex 本地（C_32F，C≡k）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasTypedGemm3m, Cgemm3mStridedAndExLocal) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  auto hook_strided = HookCgemm3mStrided();
  auto hook_ex = HookCgemm3mEx();
  auto c3m_local = ProdC3mLocal();
  auto split = HookSplitLaunch();
  auto combine = HookCombineLaunch();
  if (hook_strided == nullptr || hook_ex == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物里没有 strided/ex 钩子");
  }

  const int m = 9, n = 7, k = 11;
  const int batch = 3;
  std::vector<cuComplex> a(m * k, cuComplex{1.0f, 0.0f});
  std::vector<cuComplex> b(k * n, cuComplex{1.0f, 0.0f});
  std::vector<cuComplex> c0(m * n, cuComplex{0.0f, 0.0f});
  const cuComplex alpha{1.0f, 0.0f}, beta{0.0f, 0.0f};
  // 三批连续布局（stride = 块大小）。
  std::vector<cuComplex> pa(static_cast<size_t>(m) * k * batch);
  std::vector<cuComplex> pb(static_cast<size_t>(k) * n * batch);
  std::vector<cuComplex> pc(static_cast<size_t>(m) * n * batch);
  for (int i = 0; i < batch; ++i) {
    for (int j = 0; j < m * k; ++j) pa[i * m * k + j] = a[j];
    for (int j = 0; j < k * n; ++j) pb[i * k * n + j] = b[j];
    for (int j = 0; j < m * n; ++j) pc[i * m * n + j] = c0[j];
  }
  DeviceBuffer ba, bb, bc;
  if (!UploadC32(pa, &ba) || !UploadC32(pb, &bb) || !UploadC32(pc, &bc)) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }

  // Strided：batch=3 → C≡k ×3 + 计数（local Δ1 / split Δ6 / combine Δ3）。
  const unsigned long long l0 = c3m_local();
  const uint64_t sp0 = split();
  const uint64_t cb0 = combine();
  bool done = false;
  hook_strided(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
               reinterpret_cast<const cuComplex*>(ba.ptr), m,
               static_cast<long long>(m) * k,
               reinterpret_cast<const cuComplex*>(bb.ptr), k,
               static_cast<long long>(k) * n, &beta,
               reinterpret_cast<cuComplex*>(bc.ptr), m,
               static_cast<long long>(m) * n, batch, &done);
  SyncHandleStream(handle);
  EXPECT_TRUE(done);
  EXPECT_EQ(c3m_local() - l0, 1ULL);
  EXPECT_EQ(split() - sp0, 6ULL);
  EXPECT_EQ(combine() - cb0, 3ULL);
  std::vector<cuComplex> raw(bc.bytes / 8);
  ASSERT_TRUE(DownloadC32(bc, &raw));
  int bad = 0;
  for (int i = 0; i < batch * m * n; ++i) {
    if (raw[i].x != static_cast<float>(k) || raw[i].y != 0.0f) ++bad;
  }
  EXPECT_EQ(bad, 0);

  // Ex（C_32F 准入）：C≡k + local Δ1。
  const unsigned long long l1 = c3m_local();
  done = false;
  hook_ex(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
          reinterpret_cast<const void*>(ba.ptr), CUDA_C_32F, m,
          reinterpret_cast<const void*>(bb.ptr), CUDA_C_32F, k, &beta,
          reinterpret_cast<void*>(bc.ptr), CUDA_C_32F, m, &done);
  SyncHandleStream(handle);
  EXPECT_TRUE(done);
  EXPECT_EQ(c3m_local() - l1, 1ULL);
  ASSERT_TRUE(DownloadC32(bc, &raw));
  bad = 0;
  for (int i = 0; i < batch * m * n; ++i) {
    if (raw[i].x != static_cast<float>(k) || raw[i].y != 0.0f) ++bad;
  }
  EXPECT_EQ(bad, 0);

  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc);
  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 7 · 接线后状态（PM 2026-12-10 批准红线 B 有界例外，§7 diff 已应用）：
//    产物的 cublasCgemm3m / cublasZgemm3m 走**本地**（c3m/z3m_local Δ、3m_ep Δ0、
//    C≡k）+ **接线路径缓冲失败回归**（任务 4）：注入槽位 0 → 符号转发（不崩、
//    3m_buf_fail Δ、c3m_local Δ0、rc SUCCESS[官方]、C≡k[官方结果]）；取消注入 →
//    本地再次（清理路径无泄漏/破坏，池健康）。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasTypedGemm3m, ThreeMSymbolsRouteLocalAfterWiring) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  auto product_c = ProductCgemm3m();
  auto product_z = ProductZgemm3m();
  auto reject = ProdRejectCount();
  auto c3m_local = ProdC3mLocal();
  auto z3m_local = ProdZ3mLocal();
  auto inject = HookInjectAllocFail();
  if (product_c == nullptr || product_z == nullptr || inject == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物里没有 3m 符号或注入钩子");
  }
  inject(-1);  // 防御：确保初始为关闭。

  const int m = 8, n = 6, k = 10;
  const cuComplex alpha_c{1.0f, 0.0f}, beta_c{0.0f, 0.0f};
  const cuDoubleComplex alpha_z{1.0, 0.0}, beta_z{0.0, 0.0};
  std::vector<cuComplex> ca(m * k, cuComplex{1.0f, 0.0f});
  std::vector<cuComplex> cb(k * n, cuComplex{1.0f, 0.0f});
  std::vector<cuComplex> cc(m * n, cuComplex{0.0f, 0.0f});
  std::vector<cuDoubleComplex> za(m * k, cuDoubleComplex{1.0, 0.0});
  std::vector<cuDoubleComplex> zb(k * n, cuDoubleComplex{1.0, 0.0});
  std::vector<cuDoubleComplex> zc(m * n, cuDoubleComplex{0.0, 0.0});
  // bca/bcb：接线路径缓冲失败回归的两个独立 C 缓冲。
  DeviceBuffer ba, bb, bc, bca, bcb, bza, bzb, bzc;
  if (!UploadC32(ca, &ba) || !UploadC32(cb, &bb) || !UploadC32(cc, &bc) ||
      !UploadC32(cc, &bca) || !UploadC32(cc, &bcb) ||
      !UploadC64(za, &bza) || !UploadC64(zb, &bzb) || !UploadC64(zc, &bzc)) {
    inject(-1);
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }

  // 1) 合法 → 本地（C 族 + Z 族）：c3m/z3m_local Δ+1、3m_ep Δ0、C≡k。
  const unsigned long long ep0 = reject((int)RejectReason::kTypedGemmReject3mEp);
  const unsigned long long c0 = c3m_local();
  const unsigned long long z0 = z3m_local();
  const cublasStatus_t rc_c =
      product_c(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha_c,
                reinterpret_cast<const cuComplex*>(ba.ptr), m,
                reinterpret_cast<const cuComplex*>(bb.ptr), k, &beta_c,
                reinterpret_cast<cuComplex*>(bc.ptr), m);
  const cublasStatus_t rc_z =
      product_z(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha_z,
                reinterpret_cast<const cuDoubleComplex*>(bza.ptr), m,
                reinterpret_cast<const cuDoubleComplex*>(bzb.ptr), k, &beta_z,
                reinterpret_cast<cuDoubleComplex*>(bzc.ptr), m);
  SyncHandleStream(handle);
  EXPECT_EQ((int)rc_c, (int)CUBLAS_STATUS_SUCCESS);
  EXPECT_EQ((int)rc_z, (int)CUBLAS_STATUS_SUCCESS);
  EXPECT_EQ(c3m_local() - c0, 1ULL);
  EXPECT_EQ(z3m_local() - z0, 1ULL);
  EXPECT_EQ(reject((int)RejectReason::kTypedGemmReject3mEp) - ep0, 0ULL);
  std::vector<cuComplex> raw(bc.bytes / 8);
  ASSERT_TRUE(DownloadC32(bc, &raw));
  int bad = 0;
  for (int i = 0; i < m * n; ++i) {
    if (raw[i].x != static_cast<float>(k) || raw[i].y != 0.0f) ++bad;
  }
  EXPECT_EQ(bad, 0);
  std::vector<cuDoubleComplex> rawz(bzc.bytes / 16);
  ASSERT_TRUE(DownloadC64(bzc, &rawz));
  bad = 0;
  for (int i = 0; i < m * n; ++i) {
    if (rawz[i].x != static_cast<double>(k) || rawz[i].y != 0.0) ++bad;
  }
  EXPECT_EQ(bad, 0);

  // 2) 接线路径缓冲失败回归（任务 4）：注入槽位 0 → 符号转发（不崩）。
  const unsigned long long bf0 =
      reject((int)RejectReason::kTypedGemmReject3mBufFail);
  const unsigned long long c1 = c3m_local();
  inject(0);
  const cublasStatus_t rc_fb =
      product_c(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha_c,
                reinterpret_cast<const cuComplex*>(ba.ptr), m,
                reinterpret_cast<const cuComplex*>(bb.ptr), k, &beta_c,
                reinterpret_cast<cuComplex*>(bca.ptr), m);
  SyncHandleStream(handle);
  EXPECT_EQ((int)rc_fb, (int)CUBLAS_STATUS_SUCCESS);  // 官方转发成功（不崩）。
  EXPECT_EQ(reject((int)RejectReason::kTypedGemmReject3mBufFail) - bf0, 1ULL);
  EXPECT_EQ(c3m_local() - c1, 0ULL);  // 本地未接管。
  std::vector<cuComplex> rawfb(bca.bytes / 8);
  ASSERT_TRUE(DownloadC32(bca, &rawfb));
  bad = 0;
  for (int i = 0; i < m * n; ++i) {
    if (rawfb[i].x != static_cast<float>(k) || rawfb[i].y != 0.0f) ++bad;
  }
  EXPECT_EQ(bad, 0);  // 官方结果正确（C≡k）—— 转发忠实。

  // 3) 取消注入 → 本地再次（清理路径无泄漏/破坏，池健康）。
  inject(-1);
  const unsigned long long c2 = c3m_local();
  const cublasStatus_t rc_ok =
      product_c(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha_c,
                reinterpret_cast<const cuComplex*>(ba.ptr), m,
                reinterpret_cast<const cuComplex*>(bb.ptr), k, &beta_c,
                reinterpret_cast<cuComplex*>(bcb.ptr), m);
  SyncHandleStream(handle);
  EXPECT_EQ((int)rc_ok, (int)CUBLAS_STATUS_SUCCESS);
  EXPECT_EQ(c3m_local() - c2, 1ULL);
  std::vector<cuComplex> rawok(bcb.bytes / 8);
  ASSERT_TRUE(DownloadC32(bcb, &rawok));
  bad = 0;
  for (int i = 0; i < m * n; ++i) {
    if (rawok[i].x != static_cast<float>(k) || rawok[i].y != 0.0f) ++bad;
  }
  EXPECT_EQ(bad, 0);

  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc); FreeDevice(&bca);
  FreeDevice(&bcb); FreeDevice(&bza); FreeDevice(&bzb); FreeDevice(&bzc);
  OfficialDestroy()(handle);
}
