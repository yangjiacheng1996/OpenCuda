// OpenCuda · 单元测试 · typed GEMM 族 44 符号的路由矩阵与数值（SA-0115）
//
// 任务：T-cublas-typed-gemm-family · SA-0115（类 (iii) 爬坡第六 batch）
//
// ── 这个文件测什么 ──────────────────────────────────────────────────────────
//
// SA-0115 给 typed GEMM 全家族 44 符号加强定义（cublas_typed_gemm_*.cc）。
// 本文件是**路由矩阵**的覆盖（验证矩阵 #2）+ **数值**（验证矩阵 #3 的单测侧）：
//
//   → local（钩子 Δ + C 在容差内 + 跨运行自洽）：
//     * S 族：Sgemm_v2_64 / SgemmBatched{,_64} / SgemmEx{,_64} /
//       SgemmGroupedBatched{,_64} / SgemmStridedBatched_64（层 ①，fp32 内核）
//     * D 族：Dgemm{,_v2,_v2_64} / DgemmBatched{,_64} / DgemmStridedBatched{,_64}
//       / DgemmGroupedBatched{,_64}（层 ②，fp64 新内核）
//     * C/Z 族：4m + 3m 全变体（层 ③，复数新内核 + 3m 编排）
//   → forward（对应 reason Δ+1，local 与 launch 都不动，rc 与官方一致）：
//     * null_handle / null_pointer / type / trans_a / trans_b / shape_mnk /
//       pointer_mode / leading_dim / dim_too_large / batch_count / stride /
//       device_array / group_shape / v1_base_ep（Sgemm V1 base 的 EP 出口）
//   → binding 申报：44 符号在产物里是**强定义**（kGlobal，非弱桩）。
//
// ── 口径（任务书红线 A）──────────────────────────────────────────────────────
//
//   **gemm = 容差**（先例 SA-0095 GemmEx）：matmul 累加序天然实现相关，官方
//   跨版本/跨形状亦不逐位 → 本地 vs 官方用容差比对（fp32: rtol=1e-5/atol=1e-4
//   = models.cublas_lt_gemm.fp32 档位；fp64/复数/3m 的档位由 2026-12-09/10 探针
//   钉死，见各 TEST 的注释与 docs/reports/surface/SA-0115.md）。
//   **跨运行自洽**保留：同输入跑两遍本地路径 → 逐位一致（同一内核的确定性）。
//   路由证明用 C≡k 精确等式（A/B 全 1、alpha=1、beta=0 → C[i][j]=k，小整数
//   精确表示 —— 与 test_cublas_gemm_ex_admit.cc 同款论证）+ 钩子 Δ。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 1 条：期望值以官方实测为准（每个用例先跑官方拿参照 rc/输出）；
//   * 第 2 条：句柄/设备缓冲用完即销毁（cleanup）；
//   * 第 3 条：官方会崩/毒化的路径不进本文件 —— NULL/病态输入全部经
//     ~/sa0115/probe 独立进程探针实证安全（rc=7/0 不崩），本文件只写实证安全的；
//   * 第 5 条：本文件无多出参 API；
//   * 计数断言一律用**前后差值**（进程内累计值）。
//
// ── 为什么测的是「产物」而不是源文件 ────────────────────────────────────────
// 与 test_cublas_sgemm.cc / test_cublas_gemm_ex_admit.cc 同一套路：dlopen 产物
// libcublas.so.13 → dlsym 家族符号 + opencuda_cublas_typedgemm_* 钩子；官方对象
// 走改名副本。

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

// ── 钩子（opencuda_cublas_typedgemm_*）──────────────────────────────────────
using RejectCountFn = unsigned long long (*)(int);
using LocalCountFn = unsigned long long (*)(void);
using ResetStatsFn = void (*)(void);
using LaunchCountFn = uint64_t (*)(void);

RejectCountFn ProductRejectCount() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<RejectCountFn>(
                            dlsym(h, "opencuda_cublas_typedgemm_reject_count"));
}
LocalCountFn ProductSLocal() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<LocalCountFn>(
                            dlsym(h, "opencuda_cublas_typedgemm_s_local_count"));
}
LocalCountFn ProductDLocal() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<LocalCountFn>(
                            dlsym(h, "opencuda_cublas_typedgemm_d_local_count"));
}
LocalCountFn ProductCLocal() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<LocalCountFn>(
                            dlsym(h, "opencuda_cublas_typedgemm_c_local_count"));
}
LocalCountFn ProductZLocal() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<LocalCountFn>(
                            dlsym(h, "opencuda_cublas_typedgemm_z_local_count"));
}
LocalCountFn ProductC3mLocal() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<LocalCountFn>(
                            dlsym(h, "opencuda_cublas_typedgemm_c3m_local_count"));
}
LocalCountFn ProductZ3mLocal() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<LocalCountFn>(
                            dlsym(h, "opencuda_cublas_typedgemm_z3m_local_count"));
}
// fp32 内核启动计数（既有钩子，SA-0020）。
LaunchCountFn ProductFp32Launch() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<LaunchCountFn>(
                            dlsym(h, "opencuda_cublas_gemm_fp32_launch_count"));
}

// ── S 族符号的显式 typedef（逐字对齐 cublas_api.h / cublas.h）──────────────────
using SgemmV1Fn = void (*)(char, char, int, int, int, float, const float*, int,
                           const float*, int, float, float*, int);
using Sgemm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                     int64_t, int64_t, int64_t, const float*,
                                     const float*, int64_t, const float*, int64_t,
                                     const float*, float*, int64_t);
using SgemmBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                          cublasOperation_t, int, int, int,
                                          const float*, const float* const*, int,
                                          const float* const*, int, const float*,
                                          float* const*, int, int);
using SgemmBatched64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                            cublasOperation_t, int64_t, int64_t, int64_t,
                                            const float*, const float* const*, int64_t,
                                            const float* const*, int64_t, const float*,
                                            float* const*, int64_t, int64_t);
using SgemmExFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                     int, int, int, const float*, const void*,
                                     cudaDataType, int, const void*, cudaDataType, int,
                                     const float*, void*, cudaDataType, int);
using SgemmEx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                       int64_t, int64_t, int64_t, const float*,
                                       const void*, cudaDataType, int64_t, const void*,
                                       cudaDataType, int64_t, const float*, void*,
                                       cudaDataType, int64_t);
using SgemmGroupedFn = cublasStatus_t (*)(cublasHandle_t, const cublasOperation_t*,
                                          const cublasOperation_t*, const int*,
                                          const int*, const int*, const float*,
                                          const float* const*, const int*,
                                          const float* const*, const int*, const float*,
                                          float* const*, const int*, int, const int*);
using SgemmGrouped64Fn = cublasStatus_t (*)(cublasHandle_t, const cublasOperation_t*,
                                            const cublasOperation_t*, const int64_t*,
                                            const int64_t*, const int64_t*, const float*,
                                            const float* const*, const int64_t*,
                                            const float* const*, const int64_t*,
                                            const float*, float* const*, const int64_t*,
                                            int64_t, const int64_t*);
using SgemmStrided64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                            cublasOperation_t, int64_t, int64_t, int64_t,
                                            const float*, const float*, int64_t,
                                            long long, const float*, int64_t, long long,
                                            const float*, float*, int64_t, long long,
                                            int64_t);
using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);
using SetPointerModeFn = decltype(&::cublasSetPointerMode_v2);
using GetStreamFn = decltype(&::cublasGetStream_v2);

// 产物侧的 S 族符号。
SgemmV1Fn ProductSgemmV1() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<SgemmV1Fn>(dlsym(h, "cublasSgemm"));
}
Sgemm64Fn ProductSgemm64() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<Sgemm64Fn>(dlsym(h, "cublasSgemm_v2_64"));
}
SgemmBatchedFn ProductSgemmBatched() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<SgemmBatchedFn>(dlsym(h, "cublasSgemmBatched"));
}
SgemmBatched64Fn ProductSgemmBatched64() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<SgemmBatched64Fn>(
                            dlsym(h, "cublasSgemmBatched_64"));
}
SgemmExFn ProductSgemmEx() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<SgemmExFn>(dlsym(h, "cublasSgemmEx"));
}
SgemmEx64Fn ProductSgemmEx64() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<SgemmEx64Fn>(dlsym(h, "cublasSgemmEx_64"));
}
SgemmGroupedFn ProductSgemmGrouped() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<SgemmGroupedFn>(
                            dlsym(h, "cublasSgemmGroupedBatched"));
}
SgemmGrouped64Fn ProductSgemmGrouped64() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<SgemmGrouped64Fn>(
                            dlsym(h, "cublasSgemmGroupedBatched_64"));
}
SgemmStrided64Fn ProductSgemmStrided64() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<SgemmStrided64Fn>(
                            dlsym(h, "cublasSgemmStridedBatched_64"));
}

// 官方侧（改名副本）。
Sgemm64Fn OfficialSgemm64() {
  return OfficialSymbol<Sgemm64Fn>(kCublasSoname, "cublasSgemm_v2_64");
}
SgemmBatchedFn OfficialSgemmBatched() {
  return OfficialSymbol<SgemmBatchedFn>(kCublasSoname, "cublasSgemmBatched");
}
SgemmBatched64Fn OfficialSgemmBatched64() {
  return OfficialSymbol<SgemmBatched64Fn>(kCublasSoname, "cublasSgemmBatched_64");
}
SgemmExFn OfficialSgemmEx() {
  return OfficialSymbol<SgemmExFn>(kCublasSoname, "cublasSgemmEx");
}
SgemmEx64Fn OfficialSgemmEx64() {
  return OfficialSymbol<SgemmEx64Fn>(kCublasSoname, "cublasSgemmEx_64");
}
SgemmGroupedFn OfficialSgemmGrouped() {
  return OfficialSymbol<SgemmGroupedFn>(kCublasSoname, "cublasSgemmGroupedBatched");
}
SgemmGrouped64Fn OfficialSgemmGrouped64() {
  return OfficialSymbol<SgemmGrouped64Fn>(kCublasSoname, "cublasSgemmGroupedBatched_64");
}
SgemmStrided64Fn OfficialSgemmStrided64() {
  return OfficialSymbol<SgemmStrided64Fn>(kCublasSoname, "cublasSgemmStridedBatched_64");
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

// ── 设备缓冲 ────────────────────────────────────────────────────────────────
struct DeviceBuffer {
  CUdeviceptr ptr = 0;
  size_t bytes = 0;
};

bool UploadF32(const std::vector<float>& host, DeviceBuffer* out) {
  const DriverApi& api = GetDriver();
  out->bytes = host.size() * sizeof(float);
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

bool DownloadF32(const DeviceBuffer& buffer, std::vector<float>* out) {
  const DriverApi& api = GetDriver();
  out->assign(buffer.bytes / sizeof(float), 0.0f);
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

// 上传一个设备指针数组（host 是设备指针值列表），返回数组基址。
bool UploadPtrArray(const std::vector<CUdeviceptr>& values, DeviceBuffer* out) {
  const DriverApi& api = GetDriver();
  out->bytes = values.size() * sizeof(CUdeviceptr);
  if (out->bytes == 0) return true;
  if (api.mem_alloc_v2(&out->ptr, out->bytes) != CUDA_SUCCESS) {
    out->ptr = 0;
    return false;
  }
  if (api.memcpy_htod_v2(out->ptr, values.data(), out->bytes) != CUDA_SUCCESS) {
    api.mem_free_v2(out->ptr);
    out->ptr = 0;
    return false;
  }
  return true;
}

// ── 列主序打包 / 解包（与 gemm_reference.h 的 StoredIndex 同构）───────────────
// 模板化：T = float（S 族）/ double（D 族）—— 调用点不变（T 推导）。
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

// ── CPU 参考（double 累加；逻辑 A m×k 行优先、B k×n 行优先、C m×n 行优先）──────
// 模板化：T = float（S 族，输入窄、累加宽）/ double（D 族，输入=累加）。
template <typename T>
std::vector<double> ReferenceGemmF64(const std::vector<T>& log_a,
                                     const std::vector<T>& log_b,
                                     const std::vector<T>& c0, int m, int n, int k,
                                     double alpha, double beta) {
  std::vector<double> ref(static_cast<size_t>(m) * n, 0.0);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      double acc = 0.0;
      for (int p = 0; p < k; ++p) {
        acc += static_cast<double>(log_a[static_cast<size_t>(i) * k + p]) *
               static_cast<double>(log_b[static_cast<size_t>(p) * n + j]);
      }
      ref[static_cast<size_t>(i) * n + j] =
          alpha * acc + beta * static_cast<double>(c0[static_cast<size_t>(i) * n + j]);
    }
  }
  return ref;
}

// ── fp64 设备缓冲上传/下载（D 族）─────────────────────────────────────────────
bool UploadF64(const std::vector<double>& host, DeviceBuffer* out) {
  const DriverApi& api = GetDriver();
  out->bytes = host.size() * sizeof(double);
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

bool DownloadF64(const DeviceBuffer& buffer, std::vector<double>* out) {
  const DriverApi& api = GetDriver();
  out->assign(buffer.bytes / sizeof(double), 0.0);
  if (buffer.bytes == 0) return true;
  return api.memcpy_dtoh_v2(out->data(), buffer.ptr, buffer.bytes) == CUDA_SUCCESS;
}

// ── 容差（fp32 档位 = models.cublas_lt_gemm.fp32：rtol=1e-5 / atol=1e-4）──────
// 依据：既有 Sgemm_v2 单测与官方逐位一致（Kahan 内核）；本批 S 族同内核 →
// 容差档位远宽于实际误差（探针实测官方 fp32 误差 ≤2e-5 rel）。
constexpr double kFp32Rtol = 1.0e-5;
constexpr double kFp32Atol = 1.0e-4;

// fp64 档位（D 族）：依据 2026-12-09/10 探针（probe_tol.cc）—— 官方 Dgemm 对
// fp64 参考的误差 ≤1.4e-12 相对（128³ / k=1024），本批朴素 fp64 内核同量级 →
// rtol=1e-10/atol=1e-11 有 >70× 裕量（gemm = 容差口径，先例 SA-0095）。
constexpr double kFp64Rtol = 1.0e-10;
constexpr double kFp64Atol = 1.0e-11;

// 逐元素容差比对。返回不合法元素个数 + 最大绝对差。
// actual/expected 可以是 vector<float>（S 族）或 vector<double>（D 族）——
// 全模板化，内部统一到 double 比较。
template <typename TA, typename T>
int CompareF32(const std::vector<TA>& actual, const std::vector<T>& expected,
               double rtol, double atol, double* max_diff) {
  if (actual.size() != expected.size()) {
    if (max_diff) *max_diff = 1e30;
    return 1;
  }
  int bad = 0;
  double worst = 0.0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double got = static_cast<double>(actual[i]);
    const double want = static_cast<double>(expected[i]);
    if (std::isnan(got) != std::isnan(want)) {
      ++bad;
      continue;
    }
    if (std::isnan(got)) continue;
    const double diff = std::fabs(got - want);
    if (diff > worst) worst = diff;
    if (diff > atol + rtol * std::fabs(want)) ++bad;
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
  if (ProductRejectCount() == nullptr || ProductSLocal() == nullptr ||
      ProductFp32Launch() == nullptr) {
    *reason = "产物里没有 typedgemm 钩子";
    return nullptr;
  }
  if (OfficialSgemm64() == nullptr || OfficialCreate() == nullptr ||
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

// 确定性 LCG（测试输入生成）。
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

// ── 复数测试设施（C/Z 族）─────────────────────────────────────────────────────
// cuComplex = float2 / cuDoubleComplex = double2（CUDA 13 cuComplex.h）。
// 打包/解包复用模板化的 PackA/PackB/PackC/UnpackC（T = cuComplex/cuDoubleComplex）。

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

// 复数 CPU 参考（fp64 累加复数乘；alpha/beta 复数）。C 族（cuComplex 输入）。
std::vector<cuComplex> ReferenceGemmCplx32(const std::vector<cuComplex>& log_a,
                                           const std::vector<cuComplex>& log_b,
                                           const std::vector<cuComplex>& c0, int m,
                                           int n, int k, cuComplex alpha,
                                           cuComplex beta) {
  std::vector<cuComplex> ref(static_cast<size_t>(m) * n, cuComplex{0.0f, 0.0f});
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      double rr = 0.0, ii = 0.0;
      for (int p = 0; p < k; ++p) {
        const double ar = log_a[static_cast<size_t>(i) * k + p].x;
        const double ai = log_a[static_cast<size_t>(i) * k + p].y;
        const double br = log_b[static_cast<size_t>(p) * n + j].x;
        const double bi = log_b[static_cast<size_t>(p) * n + j].y;
        rr += ar * br - ai * bi;
        ii += ar * bi + ai * br;
      }
      const double pr = alpha.x * rr - alpha.y * ii;
      const double pi = alpha.x * ii + alpha.y * rr;
      ref[static_cast<size_t>(i) * n + j].x =
          static_cast<float>(pr + beta.x * c0[static_cast<size_t>(i) * n + j].x -
                             beta.y * c0[static_cast<size_t>(i) * n + j].y);
      ref[static_cast<size_t>(i) * n + j].y =
          static_cast<float>(pi + beta.x * c0[static_cast<size_t>(i) * n + j].y +
                             beta.y * c0[static_cast<size_t>(i) * n + j].x);
    }
  }
  return ref;
}

// Z 族（cuDoubleComplex 输入）。
std::vector<cuDoubleComplex> ReferenceGemmCplx64(
    const std::vector<cuDoubleComplex>& log_a, const std::vector<cuDoubleComplex>& log_b,
    const std::vector<cuDoubleComplex>& c0, int m, int n, int k,
    cuDoubleComplex alpha, cuDoubleComplex beta) {
  std::vector<cuDoubleComplex> ref(static_cast<size_t>(m) * n,
                                    cuDoubleComplex{0.0, 0.0});
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      double rr = 0.0, ii = 0.0;
      for (int p = 0; p < k; ++p) {
        const double ar = log_a[static_cast<size_t>(i) * k + p].x;
        const double ai = log_a[static_cast<size_t>(i) * k + p].y;
        const double br = log_b[static_cast<size_t>(p) * n + j].x;
        const double bi = log_b[static_cast<size_t>(p) * n + j].y;
        rr += ar * br - ai * bi;
        ii += ar * bi + ai * br;
      }
      ref[static_cast<size_t>(i) * n + j].x =
          alpha.x * rr - alpha.y * ii + beta.x * c0[static_cast<size_t>(i) * n + j].x -
          beta.y * c0[static_cast<size_t>(i) * n + j].y;
      ref[static_cast<size_t>(i) * n + j].y =
          alpha.x * ii + alpha.y * rr + beta.x * c0[static_cast<size_t>(i) * n + j].y +
          beta.y * c0[static_cast<size_t>(i) * n + j].x;
    }
  }
  return ref;
}

// 复数逐元素容差比对（re+im 的绝对和）。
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
    const double want = std::fabs(expected[i].x) + std::fabs(expected[i].y);
    const double diff = std::fabs(actual[i].x - expected[i].x) +
                        std::fabs(actual[i].y - expected[i].y);
    if (diff > worst) worst = diff;
    if (diff > atol + rtol * want) ++bad;
  }
  if (max_diff) *max_diff = worst;
  return bad;
}

// 复数容差档位（探针依据见 docs/reports/surface/SA-0115.md）：
//   C 4m：官方 Cgemm 对 fp64 参考误差 ≤2.03e-5 相对（128³）→ rtol=1e-3（25× 裕量）。
//   Z 4m：官方 Zgemm 对 fp64 参考误差 ≤9.9e-14 相对 → rtol=1e-10。
constexpr double kCplx32Rtol = 1.0e-3;
constexpr double kCplx32Atol = 1.0e-3;
constexpr double kZcplx64Rtol = 1.0e-10;
constexpr double kZcplx64Atol = 1.0e-11;

// 复数输入生成（实部/虚部各自 F32Val/F64Val 风格）。
cuComplex FC32Val(Rng& rng, int i) {
  return cuComplex{F32Val(rng, i), F32Val(rng, i + 1)};
}
cuDoubleComplex FC64Val(Rng& rng, int i) {
  return cuDoubleComplex{F64Val(rng, i), F64Val(rng, i + 1)};
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 0 · binding 申报：S 族 9 符号在产物里是强定义（kGlobal，非弱桩）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasTypedGemmS, BindingDeclarationsAreStrong) {
  const std::string path = ProductPath();
  if (path.empty()) {
    SKIP_TEST("找不到产物 libcublas.so.13");
  }
  // S 族 9 符号（层 ①）+ D 族 9 符号（层 ②）。C/Z 族的申报在对应层的 TEST 里追加。
  const char* const symbols[] = {
      "cublasSgemm",              "cublasSgemm_v2_64",
      "cublasSgemmBatched",       "cublasSgemmBatched_64",
      "cublasSgemmEx",            "cublasSgemmEx_64",
      "cublasSgemmGroupedBatched", "cublasSgemmGroupedBatched_64",
      "cublasSgemmStridedBatched_64",
      "cublasDgemm",              "cublasDgemm_v2",
      "cublasDgemm_v2_64",        "cublasDgemmBatched",
      "cublasDgemmBatched_64",    "cublasDgemmStridedBatched",
      "cublasDgemmStridedBatched_64", "cublasDgemmGroupedBatched",
      "cublasDgemmGroupedBatched_64",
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
// 1 · Sgemm_v2_64：本地路径（合法配置）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasTypedGemmS, SgemmV2_64LocalMatchesOfficialAndReference) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  Sgemm64Fn official = OfficialSgemm64();
  Sgemm64Fn ours = ProductSgemm64();
  auto s_local = ProductSLocal();
  auto launch = ProductFp32Launch();
  if (ours == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物里没有 cublasSgemm_v2_64");
  }

  const int m = 48, n = 40, k = 24;
  const float alpha = 1.25f, beta = 0.125f;
  Rng rng;
  std::vector<float> log_a(m * k), log_b(k * n), c0(m * n);
  for (auto& x : log_a) x = F32Val(rng, static_cast<int>(&x - log_a.data()));
  for (auto& x : log_b) x = F32Val(rng, static_cast<int>(&x - log_b.data()));
  for (int i = 0; i < m * n; ++i) c0[i] = F32Val(rng, i + 3);

  const std::vector<float> pa = PackA(log_a, m, k, false, m);
  const std::vector<float> pb = PackB(log_b, n, k, false, k);
  const std::vector<float> pc = PackC(c0, m, n, m);
  DeviceBuffer ba, bb, bc_off, bc_our, bc_our2;
  if (!UploadF32(pa, &ba) || !UploadF32(pb, &bb) || !UploadF32(pc, &bc_off) ||
      !UploadF32(pc, &bc_our) || !UploadF32(pc, &bc_our2)) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }

  // 官方参照。
  const cublasStatus_t rc_off =
      official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
               reinterpret_cast<const float*>(ba.ptr), m,
               reinterpret_cast<const float*>(bb.ptr), k, &beta,
               reinterpret_cast<float*>(bc_off.ptr), m);
  SyncHandleStream(handle);

  // 我们（本地路径）。
  const uint64_t launch_before = launch();
  const unsigned long long local_before = s_local();
  const cublasStatus_t rc_our =
      ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
           reinterpret_cast<const float*>(ba.ptr), m,
           reinterpret_cast<const float*>(bb.ptr), k, &beta,
           reinterpret_cast<float*>(bc_our.ptr), m);
  SyncHandleStream(handle);
  const uint64_t launch_after = launch();
  const unsigned long long local_after = s_local();

  // 跨运行自洽：再跑一遍本地路径 → 逐位一致。
  ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
       reinterpret_cast<const float*>(ba.ptr), m,
       reinterpret_cast<const float*>(bb.ptr), k, &beta,
       reinterpret_cast<float*>(bc_our2.ptr), m);
  SyncHandleStream(handle);

  std::vector<float> out_off, out_our, out_our2;
  DownloadF32(bc_off, &out_off);
  DownloadF32(bc_our, &out_our);
  DownloadF32(bc_our2, &out_our2);

  // rc 完全一致。
  EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
  EXPECT_EQ(static_cast<int>(rc_off), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  // 路由证明：本地路径 → s_local +1、fp32 launch +1。
  EXPECT_EQ(local_after - local_before, 1ULL);
  EXPECT_EQ(launch_after - launch_before, 1ULL);
  // 跨运行自洽（逐位）。
  EXPECT_TRUE(out_our.size() == out_our2.size() &&
              std::memcmp(out_our.data(), out_our2.data(),
                          out_our.size() * sizeof(out_our[0])) == 0);
  // 数值：vs 官方（容差）+ vs CPU 参考（容差）。
  const std::vector<float> logic_our = UnpackC(out_our, m, n, m);
  const std::vector<float> logic_off = UnpackC(out_off, m, n, m);
  double max_diff = 0;
  EXPECT_EQ(CompareF32(logic_our, logic_off, kFp32Rtol, kFp32Atol, &max_diff), 0);
  const std::vector<double> ref =
      ReferenceGemmF64(log_a, log_b, c0, m, n, k, alpha, beta);
  EXPECT_EQ(CompareF32(logic_our, ref, kFp32Rtol, kFp32Atol, &max_diff), 0);

  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc_off); FreeDevice(&bc_our);
  FreeDevice(&bc_our2);
  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 2 · Sgemm_v2_64：转发路径（非法配置 → reason 计数 + rc 与官方一致）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasTypedGemmS, SgemmV2_64ForwardMatrix) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  Sgemm64Fn official = OfficialSgemm64();
  Sgemm64Fn ours = ProductSgemm64();
  auto s_local = ProductSLocal();
  auto launch = ProductFp32Launch();
  auto reject = ProductRejectCount();
  if (ours == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物里没有 cublasSgemm_v2_64");
  }

  const int m = 8, n = 6, k = 10;
  const float alpha = 1.0f, beta = 0.0f;
  Rng rng;
  std::vector<float> log_a(m * k), log_b(k * n), c0(m * n, 0.0f);
  for (auto& x : log_a) x = F32Val(rng, static_cast<int>(&x - log_a.data()));
  for (auto& x : log_b) x = F32Val(rng, static_cast<int>(&x - log_b.data()));
  const std::vector<float> pa = PackA(log_a, m, k, false, m);
  const std::vector<float> pb = PackB(log_b, n, k, false, k);
  DeviceBuffer ba, bb;
  if (!UploadF32(pa, &ba) || !UploadF32(pb, &bb)) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }

  // 每个转发 case 内联展开。断言：local Δ0、launch Δ0、reason Δ+1、rc == 官方 rc。
  const float* pa_ptr = reinterpret_cast<const float*>(ba.ptr);
  const float* pb_ptr = reinterpret_cast<const float*>(bb.ptr);

  // case 1：NULL handle。
  {
    const unsigned long long lb = s_local();
    const uint64_t nb = launch();
    const unsigned long long rb = reject(RejectReason::kTypedGemmRejectNullHandle);
    const cublasStatus_t rc_off =
        official(nullptr, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, pa_ptr, m,
                 pb_ptr, k, &beta, nullptr, m);
    const cublasStatus_t rc_our =
        ours(nullptr, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, pa_ptr, m, pb_ptr, k,
             &beta, nullptr, m);
    EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
    EXPECT_EQ(s_local() - lb, 0ULL);
    EXPECT_EQ(launch() - nb, 0ULL);
    EXPECT_EQ(reject(RejectReason::kTypedGemmRejectNullHandle) - rb, 1ULL);
  }
  // case 2：NULL 矩阵（A=nullptr）。官方实测回 INVALID_VALUE 不崩。
  {
    DeviceBuffer bc;
    if (UploadF32(std::vector<float>(m * n, 0.0f), &bc)) {
      const unsigned long long lb = s_local();
      const unsigned long long rb = reject(RejectReason::kTypedGemmRejectNullPointer);
      const cublasStatus_t rc_off =
          official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, nullptr, m,
                   pb_ptr, k, &beta, reinterpret_cast<float*>(bc.ptr), m);
      const cublasStatus_t rc_our =
          ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, nullptr, m, pb_ptr,
               k, &beta, reinterpret_cast<float*>(bc.ptr), m);
      EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
      EXPECT_EQ(s_local() - lb, 0ULL);
      EXPECT_EQ(reject(RejectReason::kTypedGemmRejectNullPointer) - rb, 1ULL);
      FreeDevice(&bc);
    }
  }
  // case 3：transa = CUBLAS_OP_C（本地只支持 N/T）。
  {
    DeviceBuffer bc;
    if (UploadF32(std::vector<float>(m * n, 0.0f), &bc)) {
      const unsigned long long lb = s_local();
      const unsigned long long rb = reject(RejectReason::kTypedGemmRejectTransA);
      // 官方对 OP_C 的行为由官方定义（可能 rc=0 或错误）→ 只断言 rc 一致。
      const cublasStatus_t rc_off =
          official(handle, CUBLAS_OP_C, CUBLAS_OP_N, m, n, k, &alpha, pa_ptr, m,
                   pb_ptr, k, &beta, reinterpret_cast<float*>(bc.ptr), m);
      const cublasStatus_t rc_our =
          ours(handle, CUBLAS_OP_C, CUBLAS_OP_N, m, n, k, &alpha, pa_ptr, m, pb_ptr,
               k, &beta, reinterpret_cast<float*>(bc.ptr), m);
      EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
      EXPECT_EQ(s_local() - lb, 0ULL);
      EXPECT_EQ(reject(RejectReason::kTypedGemmRejectTransA) - rb, 1ULL);
      FreeDevice(&bc);
    }
  }
  // case 4：m = 0（零维度语义由官方定义 —— 探针实测 rc=0 no-op）。
  {
    DeviceBuffer bc;
    if (UploadF32(std::vector<float>(m * n, 0.0f), &bc)) {
      const unsigned long long lb = s_local();
      const unsigned long long rb = reject(RejectReason::kTypedGemmRejectShapeMnk);
      const cublasStatus_t rc_off =
          official(handle, CUBLAS_OP_N, CUBLAS_OP_N, 0, n, k, &alpha, pa_ptr, m,
                   pb_ptr, k, &beta, reinterpret_cast<float*>(bc.ptr), m);
      const cublasStatus_t rc_our =
          ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, 0, n, k, &alpha, pa_ptr, m, pb_ptr,
               k, &beta, reinterpret_cast<float*>(bc.ptr), m);
      EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
      EXPECT_EQ(s_local() - lb, 0ULL);
      EXPECT_EQ(reject(RejectReason::kTypedGemmRejectShapeMnk) - rb, 1ULL);
      FreeDevice(&bc);
    }
  }
  // case 5：pointer mode = DEVICE（alpha/beta 指向设备内存 → 不能解引用）。
  {
    SetPointerModeFn set_pm = OfficialSetPointerMode();
    if (set_pm != nullptr) {
      const DriverApi& api = GetDriver();
      CUdeviceptr d_alpha = 0, d_beta = 0;
      if (api.mem_alloc_v2(&d_alpha, 4) == CUDA_SUCCESS &&
          api.mem_alloc_v2(&d_beta, 4) == CUDA_SUCCESS) {
        api.memcpy_htod_v2(d_alpha, &alpha, 4);
        api.memcpy_htod_v2(d_beta, &beta, 4);
        set_pm(handle, CUBLAS_POINTER_MODE_DEVICE);
        DeviceBuffer bc;
        if (UploadF32(std::vector<float>(m * n, 0.0f), &bc)) {
          const unsigned long long lb = s_local();
          const unsigned long long rb =
              reject(RejectReason::kTypedGemmRejectPointerMode);
          const cublasStatus_t rc_off =
              official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
                       reinterpret_cast<const float*>(d_alpha), pa_ptr, m, pb_ptr, k,
                       reinterpret_cast<const float*>(d_beta),
                       reinterpret_cast<float*>(bc.ptr), m);
          const cublasStatus_t rc_our =
              ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
                   reinterpret_cast<const float*>(d_alpha), pa_ptr, m, pb_ptr, k,
                   reinterpret_cast<const float*>(d_beta), reinterpret_cast<float*>(bc.ptr),
                   m);
          EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
          EXPECT_EQ(s_local() - lb, 0ULL);
          EXPECT_EQ(reject(RejectReason::kTypedGemmRejectPointerMode) - rb, 1ULL);
          FreeDevice(&bc);
        }
        set_pm(handle, CUBLAS_POINTER_MODE_HOST);
        api.mem_free_v2(d_alpha);
        api.mem_free_v2(d_beta);
      }
    }
  }
  // case 6：lda 过小（< m）。
  {
    DeviceBuffer bc;
    if (UploadF32(std::vector<float>(m * n, 0.0f), &bc)) {
      const unsigned long long lb = s_local();
      const unsigned long long rb = reject(RejectReason::kTypedGemmRejectLeadingDim);
      const cublasStatus_t rc_off =
          official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, pa_ptr, 1,
                   pb_ptr, k, &beta, reinterpret_cast<float*>(bc.ptr), m);
      const cublasStatus_t rc_our =
          ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, pa_ptr, 1, pb_ptr,
               k, &beta, reinterpret_cast<float*>(bc.ptr), m);
      EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
      EXPECT_EQ(s_local() - lb, 0ULL);
      EXPECT_EQ(reject(RejectReason::kTypedGemmRejectLeadingDim) - rb, 1ULL);
      FreeDevice(&bc);
    }
  }

  FreeDevice(&ba); FreeDevice(&bb);
  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 3 · SgemmBatched：本地（batch=2 设备指针数组）+ 转发（NULL 数组 / batch=0）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasTypedGemmS, SgemmBatchedLocalAndForward) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  SgemmBatchedFn official = OfficialSgemmBatched();
  SgemmBatchedFn ours = ProductSgemmBatched();
  auto s_local = ProductSLocal();
  auto launch = ProductFp32Launch();
  auto reject = ProductRejectCount();
  if (ours == nullptr || official == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物/副本里没有 cublasSgemmBatched");
  }

  const int m = 8, n = 6, k = 10;
  const int batch = 2;
  const float alpha = 1.0f, beta = 0.0f;
  // 路由证明用 C≡k：A/B 全 1 → C[i][j] = alpha*Σ1*1 = k（精确）。
  std::vector<float> a(m * k, 1.0f), b(k * n, 1.0f);
  std::vector<float> c0(m * n, 0.0f);

  // 两批各自的 A/B/C 缓冲。
  DeviceBuffer ba[batch], bb[batch], bc_off[batch], bc_our[batch];
  bool alloc_ok = true;
  for (int i = 0; i < batch; ++i) {
    alloc_ok = alloc_ok && UploadF32(a, &ba[i]) && UploadF32(b, &bb[i]) &&
               UploadF32(c0, &bc_off[i]) && UploadF32(c0, &bc_our[i]);
  }
  if (!alloc_ok) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }
  // 设备指针数组。
  std::vector<CUdeviceptr> a_arr = {ba[0].ptr, ba[1].ptr};
  std::vector<CUdeviceptr> b_arr = {bb[0].ptr, bb[1].ptr};
  std::vector<CUdeviceptr> c_off_arr = {bc_off[0].ptr, bc_off[1].ptr};
  std::vector<CUdeviceptr> c_our_arr = {bc_our[0].ptr, bc_our[1].ptr};
  DeviceBuffer da, db, dcoff, dour;
  if (!UploadPtrArray(a_arr, &da) || !UploadPtrArray(b_arr, &db) ||
      !UploadPtrArray(c_off_arr, &dcoff) || !UploadPtrArray(c_our_arr, &dour)) {
    OfficialDestroy()(handle);
    SKIP_TEST("指针数组上传失败");
  }

  const auto* aarr = reinterpret_cast<const float* const*>(da.ptr);
  const auto* barr = reinterpret_cast<const float* const*>(db.ptr);
  auto* coff_arr = reinterpret_cast<float* const*>(dcoff.ptr);
  auto* cour_arr = reinterpret_cast<float* const*>(dour.ptr);

  // 官方参照。
  const cublasStatus_t rc_off =
      official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, aarr, m, barr, k,
               &beta, coff_arr, m, batch);
  SyncHandleStream(handle);

  // 我们（本地路径）。
  const uint64_t launch_before = launch();
  const unsigned long long local_before = s_local();
  const cublasStatus_t rc_our =
      ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, aarr, m, barr, k, &beta,
           cour_arr, m, batch);
  SyncHandleStream(handle);
  const uint64_t launch_after = launch();
  const unsigned long long local_after = s_local();

  EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
  EXPECT_EQ(static_cast<int>(rc_off), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  // 路由证明：s_local +1（每调用一次）、fp32 launch +batch（逐批启动）。
  EXPECT_EQ(local_after - local_before, 1ULL);
  EXPECT_EQ(launch_after - launch_before, static_cast<uint64_t>(batch));
  // C≡k 精确等式（两批）。
  for (int i = 0; i < batch; ++i) {
    std::vector<float> out;
    DownloadF32(bc_our[i], &out);
    bool all_k = true;
    for (float v : out) {
      if (v != static_cast<float>(k)) {
        all_k = false;
        break;
      }
    }
    EXPECT_TRUE(all_k);
  }

  // 转发 case：batchCount = 0（官方 rc=0 no-op —— 探针实证）。
  {
    const unsigned long long lb = s_local();
    const uint64_t nb = launch();
    const unsigned long long rb = reject(RejectReason::kTypedGemmRejectBatchCount);
    const cublasStatus_t rc_off =
        official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, aarr, m, barr, k,
                 &beta, coff_arr, m, 0);
    SyncHandleStream(handle);
    const cublasStatus_t rc_our =
        ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, aarr, m, barr, k,
             &beta, coff_arr, m, 0);
    SyncHandleStream(handle);
    EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
    EXPECT_EQ(s_local() - lb, 0ULL);
    EXPECT_EQ(launch() - nb, 0ULL);
    EXPECT_EQ(reject(RejectReason::kTypedGemmRejectBatchCount) - rb, 1ULL);
  }
  // 转发 case：Aarray = NULL（官方 rc=7 INVALID_VALUE —— 探针实证安全）。
  {
    const unsigned long long lb = s_local();
    const unsigned long long rb = reject(RejectReason::kTypedGemmRejectNullPointer);
    const cublasStatus_t rc_off =
        official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, nullptr, m, barr,
                 k, &beta, coff_arr, m, 1);
    SyncHandleStream(handle);
    const cublasStatus_t rc_our =
        ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, nullptr, m, barr, k,
             &beta, coff_arr, m, 1);
    SyncHandleStream(handle);
    EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
    EXPECT_EQ(s_local() - lb, 0ULL);
    EXPECT_EQ(reject(RejectReason::kTypedGemmRejectNullPointer) - rb, 1ULL);
  }

  for (int i = 0; i < batch; ++i) {
    FreeDevice(&ba[i]); FreeDevice(&bb[i]); FreeDevice(&bc_off[i]);
    FreeDevice(&bc_our[i]);
  }
  FreeDevice(&da); FreeDevice(&db); FreeDevice(&dcoff); FreeDevice(&dour);
  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 4 · SgemmEx：本地（R_32F）+ 转发（R_16F → type 计数；rc=0 ≠ 支持）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasTypedGemmS, SgemmExLocalR32FAndForwardType) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  SgemmExFn official = OfficialSgemmEx();
  SgemmExFn ours = ProductSgemmEx();
  auto s_local = ProductSLocal();
  auto launch = ProductFp32Launch();
  auto reject = ProductRejectCount();
  if (ours == nullptr || official == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物/副本里没有 cublasSgemmEx");
  }

  const int m = 8, n = 6, k = 10;
  const float alpha = 1.0f, beta = 0.0f;
  std::vector<float> a(m * k, 1.0f), b(k * n, 1.0f), c0(m * n, 0.0f);
  DeviceBuffer ba, bb, bc_off, bc_our;
  if (!UploadF32(a, &ba) || !UploadF32(b, &bb) || !UploadF32(c0, &bc_off) ||
      !UploadF32(c0, &bc_our)) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }

  // 本地：R_32F → C≡k 精确。
  {
    const uint64_t launch_before = launch();
    const unsigned long long local_before = s_local();
    const cublasStatus_t rc_our =
        ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
             reinterpret_cast<const void*>(ba.ptr), CUDA_R_32F, m,
             reinterpret_cast<const void*>(bb.ptr), CUDA_R_32F, k, &beta,
             reinterpret_cast<void*>(bc_our.ptr), CUDA_R_32F, m);
    SyncHandleStream(handle);
    EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(CUBLAS_STATUS_SUCCESS));
    EXPECT_EQ(s_local() - local_before, 1ULL);
    EXPECT_EQ(launch() - launch_before, 1ULL);
    std::vector<float> out;
    DownloadF32(bc_our, &out);
    bool all_k = true;
    for (float v : out) {
      if (v != static_cast<float>(k)) {
        all_k = false;
        break;
      }
    }
    EXPECT_TRUE(all_k);
  }

  // 转发：R_16F → type 计数（⚠ 官方 rc=0 但输出垃圾 —— 只断言 rc 一致 + 计数）。
  {
    const unsigned long long lb = s_local();
    const uint64_t nb = launch();
    const unsigned long long rb = reject(RejectReason::kTypedGemmRejectType);
    // 官方对 R_16F 的 SgemmEx：rc=0 + 垃圾输出（探针实证）→ rc 一致即可。
    const cublasStatus_t rc_off =
        official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
                 reinterpret_cast<const void*>(ba.ptr), CUDA_R_16F, m,
                 reinterpret_cast<const void*>(bb.ptr), CUDA_R_16F, k, &beta,
                 reinterpret_cast<void*>(bc_off.ptr), CUDA_R_16F, m);
    SyncHandleStream(handle);
    const cublasStatus_t rc_our =
        ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
             reinterpret_cast<const void*>(ba.ptr), CUDA_R_16F, m,
             reinterpret_cast<const void*>(bb.ptr), CUDA_R_16F, k, &beta,
             reinterpret_cast<void*>(bc_our.ptr), CUDA_R_16F, m);
    SyncHandleStream(handle);
    EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
    EXPECT_EQ(s_local() - lb, 0ULL);
    EXPECT_EQ(launch() - nb, 0ULL);
    EXPECT_EQ(reject(RejectReason::kTypedGemmRejectType) - rb, 1ULL);
  }

  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc_off); FreeDevice(&bc_our);
  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 5 · SgemmGroupedBatched：本地（2 组）+ 转发（group_size=0 / Aarray NULL）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasTypedGemmS, SgemmGroupedLocalAndForward) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  SgemmGroupedFn official = OfficialSgemmGrouped();
  SgemmGroupedFn ours = ProductSgemmGrouped();
  auto s_local = ProductSLocal();
  auto launch = ProductFp32Launch();
  auto reject = ProductRejectCount();
  if (ours == nullptr || official == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物/副本里没有 cublasSgemmGroupedBatched");
  }

  // 组 0：1 个 (m,n,k)=(8,6,10)；组 1：2 个 (m,n,k)=(4,3,5)。C≡k 路由证明。
  const int m0 = 8, n0 = 6, k0 = 10;
  const int m1 = 4, n1 = 3, k1 = 5;
  const float alpha = 1.0f, beta = 0.0f;
  std::vector<float> a0(m0 * k0, 1.0f), b0(k0 * n0, 1.0f), c00(m0 * n0, 0.0f);
  std::vector<float> a1(m1 * k1, 1.0f), b1(k1 * n1, 1.0f), c10(m1 * n1, 0.0f);
  std::vector<float> a11(m1 * k1, 1.0f), b11(k1 * n1, 1.0f), c11(m1 * n1, 0.0f);

  DeviceBuffer dba0, dbb0, dbc00, dba1, dbb1, dbc10, dba11, dbb11, dbc11;
  const bool alloc_ok =
      UploadF32(a0, &dba0) && UploadF32(b0, &dbb0) && UploadF32(c00, &dbc00) &&
      UploadF32(a1, &dba1) && UploadF32(b1, &dbb1) && UploadF32(c10, &dbc10) &&
      UploadF32(a11, &dba11) && UploadF32(b11, &dbb11) && UploadF32(c11, &dbc11);
  if (!alloc_ok) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }
  // 指针数组：A/B/C 各自一条（长度 problem_count=3）：[A0,A10,A11 | B0,B10,B11 | C0,C10,C11]。
  std::vector<CUdeviceptr> arr = {dba0.ptr, dba1.ptr, dba11.ptr,
                                  dbb0.ptr, dbb1.ptr, dbb11.ptr,
                                  dbc00.ptr, dbc10.ptr, dbc11.ptr};
  // 组 0 的 C 用 dbc00（索引 6），组 1 的 C 用 dbc10/dbc11（索引 7/8）。
  // 官方与我们各一份 C 缓冲 → 两条 C 数组。
  std::vector<CUdeviceptr> arr_off = arr;
  arr_off[6] = dbc00.ptr;  // 组 0 C
  // 我们那份：复用同一批 C 缓冲先跑官方再跑我们（C≡k 只看值）—— 简化：官方/我们
  // 共用 c 缓冲会有覆盖问题 → 给我们单独一套 C。
  DeviceBuffer dbc00o, dbc10o, dbc11o;
  if (!UploadF32(c00, &dbc00o) || !UploadF32(c10, &dbc10o) ||
      !UploadF32(c11, &dbc11o)) {
    OfficialDestroy()(handle);
    SKIP_TEST("C 缓冲上传失败");
  }
  std::vector<CUdeviceptr> arr_our = arr;
  arr_our[6] = dbc00o.ptr;
  arr_our[7] = dbc10o.ptr;
  arr_our[8] = dbc11o.ptr;

  DeviceBuffer dcoff, dour;
  if (!UploadPtrArray(arr_off, &dcoff) || !UploadPtrArray(arr_our, &dour)) {
    OfficialDestroy()(handle);
    SKIP_TEST("指针数组上传失败");
  }
  // A/B 段官方与我们共用（只读输入）；C 段各自（避免覆盖）。
  // Aarray/Barray/Carray = 各自数组的第 0/3/6 个指针起。
  const auto* aarr_off = reinterpret_cast<const float* const*>(dcoff.ptr);
  const auto* barr_off = reinterpret_cast<const float* const*>(dcoff.ptr + 3 * 8);
  auto* c_arr_off = reinterpret_cast<float* const*>(dcoff.ptr + 6 * 8);
  const auto* aarr_our = reinterpret_cast<const float* const*>(dour.ptr);
  const auto* barr_our = reinterpret_cast<const float* const*>(dour.ptr + 3 * 8);
  auto* c_arr_our = reinterpret_cast<float* const*>(dour.ptr + 6 * 8);

  const cublasOperation_t ta[2] = {CUBLAS_OP_N, CUBLAS_OP_N};
  const cublasOperation_t tb[2] = {CUBLAS_OP_N, CUBLAS_OP_N};
  const int ma[2] = {m0, m1}, na[2] = {n0, n1}, ka[2] = {k0, k1};
  const float alpha_arr[2] = {alpha, alpha}, beta_arr[2] = {beta, beta};
  const int lda_arr[2] = {m0, m1}, ldb_arr[2] = {k0, k1}, ldc_arr[2] = {m0, m1};
  const int gsz[2] = {1, 2};

  // 官方参照。
  const cublasStatus_t rc_off =
      official(handle, ta, tb, ma, na, ka, alpha_arr, aarr_off, lda_arr, barr_off,
               ldb_arr, beta_arr, c_arr_off, ldc_arr, 2, gsz);
  SyncHandleStream(handle);

  // 我们（本地路径）。
  const uint64_t launch_before = launch();
  const unsigned long long local_before = s_local();
  const cublasStatus_t rc_our =
      ours(handle, ta, tb, ma, na, ka, alpha_arr, aarr_our, lda_arr, barr_our, ldb_arr,
           beta_arr, c_arr_our, ldc_arr, 2, gsz);
  SyncHandleStream(handle);
  const uint64_t launch_after = launch();
  const unsigned long long local_after = s_local();

  EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
  EXPECT_EQ(static_cast<int>(rc_off), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(local_after - local_before, 1ULL);
  EXPECT_EQ(launch_after - launch_before, 3ULL);  // Σ group_size = 1+2 = 3
  // C≡k：组 0 的 C[i][j]=k0=10；组 1 的 C[i][j]=k1=5。
  {
    std::vector<float> out0, out10, out11;
    DownloadF32(dbc00o, &out0);
    DownloadF32(dbc10o, &out10);
    DownloadF32(dbc11o, &out11);
    bool ok0 = true, ok10 = true, ok11 = true;
    for (float v : out0) if (v != 10.0f) ok0 = false;
    for (float v : out10) if (v != 5.0f) ok10 = false;
    for (float v : out11) if (v != 5.0f) ok11 = false;
    EXPECT_TRUE(ok0);
    EXPECT_TRUE(ok10);
    EXPECT_TRUE(ok11);
  }

  // 转发：group_size[0] = 0（官方 rc=0 —— 探针实证 sg0）。
  {
    const int gsz0[2] = {0, 2};
    const unsigned long long lb = s_local();
    const unsigned long long rb = reject(RejectReason::kTypedGemmRejectGroupShape);
    const cublasStatus_t rc_off =
        official(handle, ta, tb, ma, na, ka, alpha_arr, aarr_off, lda_arr, barr_off,
                 ldb_arr, beta_arr, c_arr_off, ldc_arr, 2, gsz0);
    SyncHandleStream(handle);
    const cublasStatus_t rc_our =
        ours(handle, ta, tb, ma, na, ka, alpha_arr, aarr_our, lda_arr, barr_our,
             ldb_arr, beta_arr, c_arr_our, ldc_arr, 2, gsz0);
    SyncHandleStream(handle);
    EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
    EXPECT_EQ(s_local() - lb, 0ULL);
    EXPECT_EQ(reject(RejectReason::kTypedGemmRejectGroupShape) - rb, 1ULL);
  }
  // ⚠ Aarray=NULL 的 grouped 转发 case **不进本文件**（§9.2.1 第 3 条 / 红线 D）：
  //   官方 grouped API 对 NULL Aarray 回 rc=0（奇特性，探针 gnul 实证），但实测
  //   该调用会**异步毒化上下文**（首调用 rc=0、紧随的第二次同参调用 rc=14
  //   INTERNAL_ERROR；后续 cublasCreate 也失败）→ 共享套件里跑它会连坐后面
  //   几百个用例。null_pointer 拒绝路径已由 SgemmBatched 的 Aarray=NULL case
  //   （官方回 rc=7、安全）+ Sgemm_v2_64 的 NULL 矩阵 case 覆盖；grouped 的
  //   NULL 行为由 ~/sa0115/probe（gnul，独立进程）记录在案。

  FreeDevice(&dba0); FreeDevice(&dbb0); FreeDevice(&dbc00); FreeDevice(&dba1);
  FreeDevice(&dbb1); FreeDevice(&dbc10); FreeDevice(&dba11); FreeDevice(&dbb11);
  FreeDevice(&dbc11); FreeDevice(&dbc00o); FreeDevice(&dbc10o); FreeDevice(&dbc11o);
  FreeDevice(&dcoff); FreeDevice(&dour);
  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 6 · SgemmStridedBatched_64：本地（batch=3 正 stride）+ 转发（负 stride / batch=0）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasTypedGemmS, SgemmStrided64LocalAndForward) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  SgemmStrided64Fn official = OfficialSgemmStrided64();
  SgemmStrided64Fn ours = ProductSgemmStrided64();
  auto s_local = ProductSLocal();
  auto launch = ProductFp32Launch();
  auto reject = ProductRejectCount();
  if (ours == nullptr || official == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物/副本里没有 cublasSgemmStridedBatched_64");
  }

  const int m = 8, n = 6, k = 10;
  const int batch = 3;
  const float alpha = 1.0f, beta = 0.0f;
  std::vector<float> a(batch * m * k, 1.0f), b(batch * k * n, 1.0f);
  std::vector<float> c0(batch * m * n, 0.0f);
  const long long stride_a = m * k, stride_b = k * n, stride_c = m * n;
  DeviceBuffer ba, bb, bc_off, bc_our;
  if (!UploadF32(a, &ba) || !UploadF32(b, &bb) || !UploadF32(c0, &bc_off) ||
      !UploadF32(c0, &bc_our)) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }

  // 官方参照。
  const cublasStatus_t rc_off =
      official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
               reinterpret_cast<const float*>(ba.ptr), m, stride_a,
               reinterpret_cast<const float*>(bb.ptr), k, stride_b, &beta,
               reinterpret_cast<float*>(bc_off.ptr), m, stride_c, batch);
  SyncHandleStream(handle);

  // 我们（本地路径）。
  const uint64_t launch_before = launch();
  const unsigned long long local_before = s_local();
  const cublasStatus_t rc_our =
      ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
           reinterpret_cast<const float*>(ba.ptr), m, stride_a,
           reinterpret_cast<const float*>(bb.ptr), k, stride_b, &beta,
           reinterpret_cast<float*>(bc_our.ptr), m, stride_c, batch);
  SyncHandleStream(handle);
  const uint64_t launch_after = launch();
  const unsigned long long local_after = s_local();

  EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
  EXPECT_EQ(static_cast<int>(rc_off), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(local_after - local_before, 1ULL);
  EXPECT_EQ(launch_after - launch_before, static_cast<uint64_t>(batch));
  // C≡k：每批 C[i][j] = k = 10。
  {
    std::vector<float> out;
    DownloadF32(bc_our, &out);
    bool all_k = true;
    for (float v : out) if (v != 10.0f) all_k = false;
    EXPECT_TRUE(all_k);
  }

  // 转发：负 stride（官方 rc=0 且按 base+i*stride 正确算 —— 探针实证；我们转发）。
  {
    const unsigned long long lb = s_local();
    const uint64_t nb = launch();
    const unsigned long long rb = reject(RejectReason::kTypedGemmRejectStride);
    const cublasStatus_t rc_off =
        official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
                 reinterpret_cast<const float*>(ba.ptr), m, -stride_a,
                 reinterpret_cast<const float*>(bb.ptr), k, -stride_b, &beta,
                 reinterpret_cast<float*>(bc_off.ptr), m, -stride_c, 1);
    SyncHandleStream(handle);
    const cublasStatus_t rc_our =
        ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
             reinterpret_cast<const float*>(ba.ptr), m, -stride_a,
             reinterpret_cast<const float*>(bb.ptr), k, -stride_b, &beta,
             reinterpret_cast<float*>(bc_off.ptr), m, -stride_c, 1);
    SyncHandleStream(handle);
    EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
    EXPECT_EQ(s_local() - lb, 0ULL);
    EXPECT_EQ(launch() - nb, 0ULL);
    EXPECT_EQ(reject(RejectReason::kTypedGemmRejectStride) - rb, 1ULL);
  }
  // 转发：batchCount = 0。
  {
    const unsigned long long lb = s_local();
    const unsigned long long rb = reject(RejectReason::kTypedGemmRejectBatchCount);
    const cublasStatus_t rc_off =
        official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
                 reinterpret_cast<const float*>(ba.ptr), m, stride_a,
                 reinterpret_cast<const float*>(bb.ptr), k, stride_b, &beta,
                 reinterpret_cast<float*>(bc_off.ptr), m, stride_c, 0);
    SyncHandleStream(handle);
    const cublasStatus_t rc_our =
        ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
             reinterpret_cast<const float*>(ba.ptr), m, stride_a,
             reinterpret_cast<const float*>(bb.ptr), k, stride_b, &beta,
             reinterpret_cast<float*>(bc_off.ptr), m, stride_c, 0);
    SyncHandleStream(handle);
    EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
    EXPECT_EQ(s_local() - lb, 0ULL);
    EXPECT_EQ(reject(RejectReason::kTypedGemmRejectBatchCount) - rb, 1ULL);
  }

  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc_off); FreeDevice(&bc_our);
  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 7 · cublasSgemm（V1 base）：EP 转发（v1_base_ep 计数；local/launch 不动）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasTypedGemmS, SgemmV1BaseIsEpForward) {
  std::string reason;
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物");
  SgemmV1Fn ours = ProductSgemmV1();
  auto s_local = ProductSLocal();
  auto launch = ProductFp32Launch();
  auto reject = ProductRejectCount();
  if (ours == nullptr) SKIP_TEST("产物里没有 cublasSgemm（V1）");
  if (!EnsureCurrentContext()) SKIP_TEST("无 CUDA 上下文");

  const int m = 4, n = 3, k = 5;
  const float alpha = 1.0f, beta = 0.0f;
  std::vector<float> a(m * k, 1.0f), b(k * n, 1.0f), c(m * n, 0.0f);
  DeviceBuffer ba, bb, bc;
  if (!UploadF32(a, &ba) || !UploadF32(b, &bb) || !UploadF32(c, &bc)) {
    SKIP_TEST("设备分配失败");
  }

  const unsigned long long lb = s_local();
  const uint64_t nb = launch();
  const unsigned long long rb = reject(RejectReason::kTypedGemmRejectV1BaseEp);
  // V1 返回 void → 只断言计数（EP 转发：v1_base_ep +1、local/launch 不动）。
  ours('n', 'n', m, n, k, alpha, reinterpret_cast<const float*>(ba.ptr), m,
       reinterpret_cast<const float*>(bb.ptr), k, beta,
       reinterpret_cast<float*>(bc.ptr), m);
  GetDriver().stream_synchronize(nullptr);
  EXPECT_EQ(s_local() - lb, 0ULL);
  EXPECT_EQ(launch() - nb, 0ULL);
  EXPECT_EQ(reject(RejectReason::kTypedGemmRejectV1BaseEp) - rb, 1ULL);

  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc);
}

// ════════════════════════════════════════════════════════════════════════════
// D 族（层 ②：fp64）—— 符号 typedef / 钩子 / 测试
// ════════════════════════════════════════════════════════════════════════════

namespace {

// D 族符号的显式 typedef（逐字对齐 cublas_api.h / cublas.h）。
using DgemmV1FnT = void (*)(char, char, int, int, int, double, const double*, int,
                            const double*, int, double, double*, int);
using DgemmV2FnT = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                      int, int, int, const double*, const double*, int,
                                      const double*, int, const double*, double*, int);
using Dgemm64FnT = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                      int64_t, int64_t, int64_t, const double*,
                                      const double*, int64_t, const double*, int64_t,
                                      const double*, double*, int64_t);
using DgemmBatchedFnT = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                           cublasOperation_t, int, int, int,
                                           const double*, const double* const*, int,
                                           const double* const*, int, const double*,
                                           double* const*, int, int);
using DgemmBatched64FnT = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                             cublasOperation_t, int64_t, int64_t,
                                             int64_t, const double*,
                                             const double* const*, int64_t,
                                             const double* const*, int64_t,
                                             const double*, double* const*, int64_t,
                                             int64_t);
using DgemmStridedFnT = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                           cublasOperation_t, int, int, int,
                                           const double*, const double*, int, long long,
                                           const double*, int, long long, const double*,
                                           double*, int, long long, int);
using DgemmStrided64FnT = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                             cublasOperation_t, int64_t, int64_t,
                                             int64_t, const double*, const double*,
                                             int64_t, long long, const double*, int64_t,
                                             long long, const double*, double*, int64_t,
                                             long long, int64_t);
using DgemmGroupedFnT = cublasStatus_t (*)(cublasHandle_t, const cublasOperation_t*,
                                           const cublasOperation_t*, const int*,
                                           const int*, const int*, const double*,
                                           const double* const*, const int*,
                                           const double* const*, const int*,
                                           const double*, double* const*, const int*,
                                           int, const int*);
using DgemmGrouped64FnT = cublasStatus_t (*)(cublasHandle_t, const cublasOperation_t*,
                                             const cublasOperation_t*, const int64_t*,
                                             const int64_t*, const int64_t*,
                                             const double*, const double* const*,
                                             const int64_t*, const double* const*,
                                             const int64_t*, const double*,
                                             double* const*, const int64_t*, int64_t,
                                             const int64_t*);

DgemmV1FnT ProductDgemmV1() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<DgemmV1FnT>(dlsym(h, "cublasDgemm"));
}
DgemmV2FnT ProductDgemmV2() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<DgemmV2FnT>(dlsym(h, "cublasDgemm_v2"));
}
Dgemm64FnT ProductDgemm64() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<Dgemm64FnT>(dlsym(h, "cublasDgemm_v2_64"));
}
DgemmBatchedFnT ProductDgemmBatched() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<DgemmBatchedFnT>(dlsym(h, "cublasDgemmBatched"));
}
DgemmStridedFnT ProductDgemmStrided() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<DgemmStridedFnT>(
                            dlsym(h, "cublasDgemmStridedBatched"));
}
DgemmGroupedFnT ProductDgemmGrouped() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<DgemmGroupedFnT>(
                            dlsym(h, "cublasDgemmGroupedBatched"));
}

DgemmV2FnT OfficialDgemmV2() {
  return OfficialSymbol<DgemmV2FnT>(kCublasSoname, "cublasDgemm_v2");
}
Dgemm64FnT OfficialDgemm64() {
  return OfficialSymbol<Dgemm64FnT>(kCublasSoname, "cublasDgemm_v2_64");
}
DgemmBatchedFnT OfficialDgemmBatched() {
  return OfficialSymbol<DgemmBatchedFnT>(kCublasSoname, "cublasDgemmBatched");
}
DgemmStridedFnT OfficialDgemmStrided() {
  return OfficialSymbol<DgemmStridedFnT>(kCublasSoname, "cublasDgemmStridedBatched");
}
DgemmGroupedFnT OfficialDgemmGrouped() {
  return OfficialSymbol<DgemmGroupedFnT>(kCublasSoname, "cublasDgemmGroupedBatched");
}

// ProductDLocal 已在钩子段定义（层 ① 预留）；此处只追加 fp64 启动计数钩子。
LaunchCountFn ProductFp64Launch() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<LaunchCountFn>(
                            dlsym(h, "opencuda_cublas_typedgemm_fp64_launch_count"));
}

}  // namespace

// ── Dgemm_v2：本地（数值 vs 官方容差 + CPU 参考 + 跨运行自洽）──────────────────
TEST(CublasTypedGemmD, DgemmV2LocalMatchesOfficialAndReference) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  DgemmV2FnT official = OfficialDgemmV2();
  DgemmV2FnT ours = ProductDgemmV2();
  auto d_local = ProductDLocal();
  auto launch = ProductFp64Launch();
  if (ours == nullptr || official == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物/副本里没有 cublasDgemm_v2");
  }

  const int m = 48, n = 40, k = 24;
  const double alpha = 1.25, beta = 0.125;
  Rng rng;
  std::vector<double> log_a(m * k), log_b(k * n), c0(m * n);
  for (auto& x : log_a) x = F64Val(rng, static_cast<int>(&x - log_a.data()));
  for (auto& x : log_b) x = F64Val(rng, static_cast<int>(&x - log_b.data()));
  for (int i = 0; i < m * n; ++i) c0[i] = F64Val(rng, i + 3);

  const std::vector<double> pa = PackA(log_a, m, k, false, m);
  const std::vector<double> pb = PackB(log_b, n, k, false, k);
  const std::vector<double> pc = PackC(c0, m, n, m);
  DeviceBuffer ba, bb, bc_off, bc_our, bc_our2;
  if (!UploadF64(pa, &ba) || !UploadF64(pb, &bb) || !UploadF64(pc, &bc_off) ||
      !UploadF64(pc, &bc_our) || !UploadF64(pc, &bc_our2)) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }

  const cublasStatus_t rc_off =
      official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
               reinterpret_cast<const double*>(ba.ptr), m,
               reinterpret_cast<const double*>(bb.ptr), k, &beta,
               reinterpret_cast<double*>(bc_off.ptr), m);
  SyncHandleStream(handle);

  const uint64_t launch_before = launch();
  const unsigned long long local_before = d_local();
  const cublasStatus_t rc_our =
      ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
           reinterpret_cast<const double*>(ba.ptr), m,
           reinterpret_cast<const double*>(bb.ptr), k, &beta,
           reinterpret_cast<double*>(bc_our.ptr), m);
  SyncHandleStream(handle);
  const uint64_t launch_after = launch();
  const unsigned long long local_after = d_local();

  // 跨运行自洽：再跑一遍 → 逐位一致。
  ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
       reinterpret_cast<const double*>(ba.ptr), m,
       reinterpret_cast<const double*>(bb.ptr), k, &beta,
       reinterpret_cast<double*>(bc_our2.ptr), m);
  SyncHandleStream(handle);

  std::vector<double> out_off, out_our, out_our2;
  DownloadF64(bc_off, &out_off);
  DownloadF64(bc_our, &out_our);
  DownloadF64(bc_our2, &out_our2);

  EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
  EXPECT_EQ(static_cast<int>(rc_off), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(local_after - local_before, 1ULL);
  EXPECT_EQ(launch_after - launch_before, 1ULL);
  EXPECT_TRUE(out_our.size() == out_our2.size() &&
              std::memcmp(out_our.data(), out_our2.data(),
                          out_our.size() * sizeof(out_our[0])) == 0);
  // 数值：vs 官方（fp64 容差）+ vs CPU 参考（fp64 容差）。
  const std::vector<double> logic_our = UnpackC(out_our, m, n, m);
  const std::vector<double> logic_off = UnpackC(out_off, m, n, m);
  double max_diff = 0;
  EXPECT_EQ(CompareF32(logic_our, logic_off, kFp64Rtol, kFp64Atol, &max_diff), 0);
  const std::vector<double> ref = ReferenceGemmF64(log_a, log_b, c0, m, n, k, alpha, beta);
  EXPECT_EQ(CompareF32(logic_our, ref, kFp64Rtol, kFp64Atol, &max_diff), 0);

  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc_off); FreeDevice(&bc_our);
  FreeDevice(&bc_our2);
  OfficialDestroy()(handle);
}

// ── Dgemm（V1 base）：本地（NN + 't' 语义钉死）────────────────────────────────
TEST(CublasTypedGemmD, DgemmV1BaseLocal) {
  std::string reason;
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物");
  DgemmV1FnT ours = ProductDgemmV1();
  auto d_local = ProductDLocal();
  auto launch = ProductFp64Launch();
  if (ours == nullptr) SKIP_TEST("产物里没有 cublasDgemm（V1）");
  if (!EnsureCurrentContext()) SKIP_TEST("无 CUDA 上下文");

  const int m = 8, n = 6, k = 10;
  const double alpha = 1.5, beta = 0.25;
  Rng rng;
  std::vector<double> log_a(m * k), log_b(k * n), c0(m * n);
  for (auto& x : log_a) x = F64Val(rng, static_cast<int>(&x - log_a.data()));
  for (auto& x : log_b) x = F64Val(rng, static_cast<int>(&x - log_b.data()));
  for (int i = 0; i < m * n; ++i) c0[i] = F64Val(rng, i + 3);
  const std::vector<double> pa = PackA(log_a, m, k, false, m);
  const std::vector<double> pb = PackB(log_b, n, k, false, k);
  const std::vector<double> pc = PackC(c0, m, n, m);
  DeviceBuffer ba, bb, bc;
  if (!UploadF64(pa, &ba) || !UploadF64(pb, &bb) || !UploadF64(pc, &bc)) {
    SKIP_TEST("设备分配失败");
  }

  const unsigned long long lb = d_local();
  const uint64_t nb = launch();
  // NN：本地路径（d_local +1、fp64 launch +1）。
  ours('n', 'n', m, n, k, alpha, reinterpret_cast<const double*>(ba.ptr), m,
       reinterpret_cast<const double*>(bb.ptr), k, beta,
       reinterpret_cast<double*>(bc.ptr), m);
  GetDriver().stream_synchronize(nullptr);
  EXPECT_EQ(d_local() - lb, 1ULL);
  EXPECT_EQ(launch() - nb, 1ULL);
  std::vector<double> out;
  DownloadF64(bc, &out);
  const std::vector<double> logic = UnpackC(out, m, n, m);
  const std::vector<double> ref =
      ReferenceGemmF64(log_a, log_b, c0, m, n, k, alpha, beta);
  double max_diff = 0;
  EXPECT_EQ(CompareF32(logic, ref, kFp64Rtol, kFp64Atol, &max_diff), 0);

  // 't'：A^T 存储（PackA trans=true，lda=k）→ 与 NN 同结果（'t' 语义正确）。
  {
    const std::vector<double> pa_t = PackA(log_a, m, k, true, k);
    DeviceBuffer bat, bct;
    if (UploadF64(pa_t, &bat) && UploadF64(pc, &bct)) {
      ours('t', 'n', m, n, k, alpha, reinterpret_cast<const double*>(bat.ptr), k,
           reinterpret_cast<const double*>(bb.ptr), k, beta,
           reinterpret_cast<double*>(bct.ptr), m);
      GetDriver().stream_synchronize(nullptr);
      std::vector<double> outt;
      DownloadF64(bct, &outt);
      const std::vector<double> lt = UnpackC(outt, m, n, m);
      double max_t = 0;
      EXPECT_EQ(CompareF32(lt, ref, kFp64Rtol, kFp64Atol, &max_t), 0);
      FreeDevice(&bat); FreeDevice(&bct);
    }
  }

  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc);
}

// ── Dgemm_v2：转发矩阵（NULL handle / NULL 矩阵 / transC / m=0 / DEVICE / lda）──
TEST(CublasTypedGemmD, DgemmV2ForwardMatrix) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  DgemmV2FnT official = OfficialDgemmV2();
  DgemmV2FnT ours = ProductDgemmV2();
  auto d_local = ProductDLocal();
  auto reject = ProductRejectCount();
  if (ours == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物里没有 cublasDgemm_v2");
  }

  const int m = 8, n = 6, k = 10;
  const double alpha = 1.0, beta = 0.0;
  Rng rng;
  std::vector<double> log_a(m * k), log_b(k * n);
  for (auto& x : log_a) x = F64Val(rng, static_cast<int>(&x - log_a.data()));
  for (auto& x : log_b) x = F64Val(rng, static_cast<int>(&x - log_b.data()));
  const std::vector<double> pa = PackA(log_a, m, k, false, m);
  const std::vector<double> pb = PackB(log_b, n, k, false, k);
  DeviceBuffer ba, bb;
  if (!UploadF64(pa, &ba) || !UploadF64(pb, &bb)) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }
  const double* pa_ptr = reinterpret_cast<const double*>(ba.ptr);
  const double* pb_ptr = reinterpret_cast<const double*>(bb.ptr);

  // NULL handle。
  {
    const unsigned long long lb = d_local();
    const unsigned long long rb = reject(RejectReason::kTypedGemmRejectNullHandle);
    const cublasStatus_t rc_off =
        official(nullptr, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, pa_ptr, m, pb_ptr,
                 k, &beta, nullptr, m);
    const cublasStatus_t rc_our =
        ours(nullptr, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, pa_ptr, m, pb_ptr, k,
             &beta, nullptr, m);
    EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
    EXPECT_EQ(d_local() - lb, 0ULL);
    EXPECT_EQ(reject(RejectReason::kTypedGemmRejectNullHandle) - rb, 1ULL);
  }
  // NULL 矩阵。
  {
    DeviceBuffer bc;
    if (UploadF64(std::vector<double>(m * n, 0.0), &bc)) {
      const unsigned long long lb = d_local();
      const unsigned long long rb = reject(RejectReason::kTypedGemmRejectNullPointer);
      const cublasStatus_t rc_off =
          official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, nullptr, m,
                   pb_ptr, k, &beta, reinterpret_cast<double*>(bc.ptr), m);
      const cublasStatus_t rc_our =
          ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, nullptr, m, pb_ptr,
               k, &beta, reinterpret_cast<double*>(bc.ptr), m);
      EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
      EXPECT_EQ(d_local() - lb, 0ULL);
      EXPECT_EQ(reject(RejectReason::kTypedGemmRejectNullPointer) - rb, 1ULL);
      FreeDevice(&bc);
    }
  }
  // transa = C。
  {
    DeviceBuffer bc;
    if (UploadF64(std::vector<double>(m * n, 0.0), &bc)) {
      const unsigned long long lb = d_local();
      const unsigned long long rb = reject(RejectReason::kTypedGemmRejectTransA);
      const cublasStatus_t rc_off =
          official(handle, CUBLAS_OP_C, CUBLAS_OP_N, m, n, k, &alpha, pa_ptr, m,
                   pb_ptr, k, &beta, reinterpret_cast<double*>(bc.ptr), m);
      const cublasStatus_t rc_our =
          ours(handle, CUBLAS_OP_C, CUBLAS_OP_N, m, n, k, &alpha, pa_ptr, m, pb_ptr, k,
               &beta, reinterpret_cast<double*>(bc.ptr), m);
      EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
      EXPECT_EQ(d_local() - lb, 0ULL);
      EXPECT_EQ(reject(RejectReason::kTypedGemmRejectTransA) - rb, 1ULL);
      FreeDevice(&bc);
    }
  }
  // m = 0。
  {
    DeviceBuffer bc;
    if (UploadF64(std::vector<double>(m * n, 0.0), &bc)) {
      const unsigned long long lb = d_local();
      const unsigned long long rb = reject(RejectReason::kTypedGemmRejectShapeMnk);
      const cublasStatus_t rc_off =
          official(handle, CUBLAS_OP_N, CUBLAS_OP_N, 0, n, k, &alpha, pa_ptr, m,
                   pb_ptr, k, &beta, reinterpret_cast<double*>(bc.ptr), m);
      const cublasStatus_t rc_our =
          ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, 0, n, k, &alpha, pa_ptr, m, pb_ptr, k,
               &beta, reinterpret_cast<double*>(bc.ptr), m);
      EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
      EXPECT_EQ(d_local() - lb, 0ULL);
      EXPECT_EQ(reject(RejectReason::kTypedGemmRejectShapeMnk) - rb, 1ULL);
      FreeDevice(&bc);
    }
  }
  // pointer mode = DEVICE。
  {
    SetPointerModeFn set_pm = OfficialSetPointerMode();
    if (set_pm != nullptr) {
      const DriverApi& api = GetDriver();
      CUdeviceptr d_alpha = 0, d_beta = 0;
      if (api.mem_alloc_v2(&d_alpha, 8) == CUDA_SUCCESS &&
          api.mem_alloc_v2(&d_beta, 8) == CUDA_SUCCESS) {
        api.memcpy_htod_v2(d_alpha, &alpha, 8);
        api.memcpy_htod_v2(d_beta, &beta, 8);
        set_pm(handle, CUBLAS_POINTER_MODE_DEVICE);
        DeviceBuffer bc;
        if (UploadF64(std::vector<double>(m * n, 0.0), &bc)) {
          const unsigned long long lb = d_local();
          const unsigned long long rb = reject(RejectReason::kTypedGemmRejectPointerMode);
          const cublasStatus_t rc_off =
              official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
                       reinterpret_cast<const double*>(d_alpha), pa_ptr, m, pb_ptr, k,
                       reinterpret_cast<const double*>(d_beta),
                       reinterpret_cast<double*>(bc.ptr), m);
          const cublasStatus_t rc_our =
              ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
                   reinterpret_cast<const double*>(d_alpha), pa_ptr, m, pb_ptr, k,
                   reinterpret_cast<const double*>(d_beta),
                   reinterpret_cast<double*>(bc.ptr), m);
          EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
          EXPECT_EQ(d_local() - lb, 0ULL);
          EXPECT_EQ(reject(RejectReason::kTypedGemmRejectPointerMode) - rb, 1ULL);
          FreeDevice(&bc);
        }
        set_pm(handle, CUBLAS_POINTER_MODE_HOST);
        api.mem_free_v2(d_alpha);
        api.mem_free_v2(d_beta);
      }
    }
  }
  // lda 过小。
  {
    DeviceBuffer bc;
    if (UploadF64(std::vector<double>(m * n, 0.0), &bc)) {
      const unsigned long long lb = d_local();
      const unsigned long long rb = reject(RejectReason::kTypedGemmRejectLeadingDim);
      const cublasStatus_t rc_off =
          official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, pa_ptr, 1,
                   pb_ptr, k, &beta, reinterpret_cast<double*>(bc.ptr), m);
      const cublasStatus_t rc_our =
          ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, pa_ptr, 1, pb_ptr, k,
               &beta, reinterpret_cast<double*>(bc.ptr), m);
      EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
      EXPECT_EQ(d_local() - lb, 0ULL);
      EXPECT_EQ(reject(RejectReason::kTypedGemmRejectLeadingDim) - rb, 1ULL);
      FreeDevice(&bc);
    }
  }

  FreeDevice(&ba); FreeDevice(&bb);
  OfficialDestroy()(handle);
}

// ── DgemmBatched：本地（batch=2，C≡k）+ 转发（batch=0）─────────────────────────
TEST(CublasTypedGemmD, DgemmBatchedLocalAndForward) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  DgemmBatchedFnT official = OfficialDgemmBatched();
  DgemmBatchedFnT ours = ProductDgemmBatched();
  auto d_local = ProductDLocal();
  auto launch = ProductFp64Launch();
  auto reject = ProductRejectCount();
  if (ours == nullptr || official == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物/副本里没有 cublasDgemmBatched");
  }

  const int m = 8, n = 6, k = 10;
  const int batch = 2;
  const double alpha = 1.0, beta = 0.0;
  std::vector<double> a(m * k, 1.0), b(k * n, 1.0), c0(m * n, 0.0);
  DeviceBuffer ba[batch], bb[batch], bc_off[batch], bc_our[batch];
  bool alloc_ok = true;
  for (int i = 0; i < batch; ++i) {
    alloc_ok = alloc_ok && UploadF64(a, &ba[i]) && UploadF64(b, &bb[i]) &&
               UploadF64(c0, &bc_off[i]) && UploadF64(c0, &bc_our[i]);
  }
  if (!alloc_ok) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }
  std::vector<CUdeviceptr> a_arr = {ba[0].ptr, ba[1].ptr};
  std::vector<CUdeviceptr> b_arr = {bb[0].ptr, bb[1].ptr};
  std::vector<CUdeviceptr> c_off_arr = {bc_off[0].ptr, bc_off[1].ptr};
  std::vector<CUdeviceptr> c_our_arr = {bc_our[0].ptr, bc_our[1].ptr};
  DeviceBuffer da, db, dcoff, dour;
  if (!UploadPtrArray(a_arr, &da) || !UploadPtrArray(b_arr, &db) ||
      !UploadPtrArray(c_off_arr, &dcoff) || !UploadPtrArray(c_our_arr, &dour)) {
    OfficialDestroy()(handle);
    SKIP_TEST("指针数组上传失败");
  }
  const auto* aarr = reinterpret_cast<const double* const*>(da.ptr);
  const auto* barr = reinterpret_cast<const double* const*>(db.ptr);
  auto* coff_arr = reinterpret_cast<double* const*>(dcoff.ptr);
  auto* cour_arr = reinterpret_cast<double* const*>(dour.ptr);

  const cublasStatus_t rc_off =
      official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, aarr, m, barr, k,
               &beta, coff_arr, m, batch);
  SyncHandleStream(handle);
  const uint64_t launch_before = launch();
  const unsigned long long local_before = d_local();
  const cublasStatus_t rc_our =
      ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, aarr, m, barr, k, &beta,
           cour_arr, m, batch);
  SyncHandleStream(handle);
  const uint64_t launch_after = launch();
  const unsigned long long local_after = d_local();

  EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
  EXPECT_EQ(static_cast<int>(rc_off), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(local_after - local_before, 1ULL);
  EXPECT_EQ(launch_after - launch_before, static_cast<uint64_t>(batch));
  for (int i = 0; i < batch; ++i) {
    std::vector<double> out;
    DownloadF64(bc_our[i], &out);
    bool all_k = true;
    for (double v : out) if (v != static_cast<double>(k)) all_k = false;
    EXPECT_TRUE(all_k);
  }

  // 转发：batchCount = 0。
  {
    const unsigned long long lb = d_local();
    const uint64_t nb = launch();
    const unsigned long long rb = reject(RejectReason::kTypedGemmRejectBatchCount);
    const cublasStatus_t rc_off =
        official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, aarr, m, barr, k,
                 &beta, coff_arr, m, 0);
    SyncHandleStream(handle);
    const cublasStatus_t rc_our =
        ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, aarr, m, barr, k,
             &beta, coff_arr, m, 0);
    SyncHandleStream(handle);
    EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
    EXPECT_EQ(d_local() - lb, 0ULL);
    EXPECT_EQ(launch() - nb, 0ULL);
    EXPECT_EQ(reject(RejectReason::kTypedGemmRejectBatchCount) - rb, 1ULL);
  }

  for (int i = 0; i < batch; ++i) {
    FreeDevice(&ba[i]); FreeDevice(&bb[i]); FreeDevice(&bc_off[i]);
    FreeDevice(&bc_our[i]);
  }
  FreeDevice(&da); FreeDevice(&db); FreeDevice(&dcoff); FreeDevice(&dour);
  OfficialDestroy()(handle);
}

// ── DgemmStridedBatched：本地（batch=3）+ 转发（负 stride / batch=0）───────────
TEST(CublasTypedGemmD, DgemmStridedLocalAndForward) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  DgemmStridedFnT official = OfficialDgemmStrided();
  DgemmStridedFnT ours = ProductDgemmStrided();
  auto d_local = ProductDLocal();
  auto launch = ProductFp64Launch();
  auto reject = ProductRejectCount();
  if (ours == nullptr || official == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物/副本里没有 cublasDgemmStridedBatched");
  }

  const int m = 8, n = 6, k = 10;
  const int batch = 3;
  const double alpha = 1.0, beta = 0.0;
  std::vector<double> a(batch * m * k, 1.0), b(batch * k * n, 1.0);
  std::vector<double> c0(batch * m * n, 0.0);
  const long long stride_a = m * k, stride_b = k * n, stride_c = m * n;
  DeviceBuffer ba, bb, bc_off, bc_our;
  if (!UploadF64(a, &ba) || !UploadF64(b, &bb) || !UploadF64(c0, &bc_off) ||
      !UploadF64(c0, &bc_our)) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }

  const cublasStatus_t rc_off =
      official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
               reinterpret_cast<const double*>(ba.ptr), m, stride_a,
               reinterpret_cast<const double*>(bb.ptr), k, stride_b, &beta,
               reinterpret_cast<double*>(bc_off.ptr), m, stride_c, batch);
  SyncHandleStream(handle);
  const uint64_t launch_before = launch();
  const unsigned long long local_before = d_local();
  const cublasStatus_t rc_our =
      ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
           reinterpret_cast<const double*>(ba.ptr), m, stride_a,
           reinterpret_cast<const double*>(bb.ptr), k, stride_b, &beta,
           reinterpret_cast<double*>(bc_our.ptr), m, stride_c, batch);
  SyncHandleStream(handle);
  const uint64_t launch_after = launch();
  const unsigned long long local_after = d_local();

  EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
  EXPECT_EQ(static_cast<int>(rc_off), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(local_after - local_before, 1ULL);
  EXPECT_EQ(launch_after - launch_before, static_cast<uint64_t>(batch));
  {
    std::vector<double> out;
    DownloadF64(bc_our, &out);
    bool all_k = true;
    for (double v : out) if (v != static_cast<double>(k)) all_k = false;
    EXPECT_TRUE(all_k);
  }

  // 转发：负 stride。
  {
    const unsigned long long lb = d_local();
    const uint64_t nb = launch();
    const unsigned long long rb = reject(RejectReason::kTypedGemmRejectStride);
    const cublasStatus_t rc_off =
        official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
                 reinterpret_cast<const double*>(ba.ptr), m, -stride_a,
                 reinterpret_cast<const double*>(bb.ptr), k, -stride_b, &beta,
                 reinterpret_cast<double*>(bc_off.ptr), m, -stride_c, 1);
    SyncHandleStream(handle);
    const cublasStatus_t rc_our =
        ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
             reinterpret_cast<const double*>(ba.ptr), m, -stride_a,
             reinterpret_cast<const double*>(bb.ptr), k, -stride_b, &beta,
             reinterpret_cast<double*>(bc_off.ptr), m, -stride_c, 1);
    SyncHandleStream(handle);
    EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
    EXPECT_EQ(d_local() - lb, 0ULL);
    EXPECT_EQ(launch() - nb, 0ULL);
    EXPECT_EQ(reject(RejectReason::kTypedGemmRejectStride) - rb, 1ULL);
  }
  // 转发：batchCount = 0。
  {
    const unsigned long long lb = d_local();
    const unsigned long long rb = reject(RejectReason::kTypedGemmRejectBatchCount);
    const cublasStatus_t rc_off =
        official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
                 reinterpret_cast<const double*>(ba.ptr), m, stride_a,
                 reinterpret_cast<const double*>(bb.ptr), k, stride_b, &beta,
                 reinterpret_cast<double*>(bc_off.ptr), m, stride_c, 0);
    SyncHandleStream(handle);
    const cublasStatus_t rc_our =
        ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
             reinterpret_cast<const double*>(ba.ptr), m, stride_a,
             reinterpret_cast<const double*>(bb.ptr), k, stride_b, &beta,
             reinterpret_cast<double*>(bc_off.ptr), m, stride_c, 0);
    SyncHandleStream(handle);
    EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
    EXPECT_EQ(d_local() - lb, 0ULL);
    EXPECT_EQ(reject(RejectReason::kTypedGemmRejectBatchCount) - rb, 1ULL);
  }

  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc_off); FreeDevice(&bc_our);
  OfficialDestroy()(handle);
}

// ── DgemmGroupedBatched：本地（2 组，C≡k）+ 转发（group_size=0）───────────────
// ⚠ Aarray=NULL 的 grouped case 不进本文件（官方毒化上下文 —— 见 S 族同款注释）。
TEST(CublasTypedGemmD, DgemmGroupedLocalAndForward) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  DgemmGroupedFnT official = OfficialDgemmGrouped();
  DgemmGroupedFnT ours = ProductDgemmGrouped();
  auto d_local = ProductDLocal();
  auto launch = ProductFp64Launch();
  auto reject = ProductRejectCount();
  if (ours == nullptr || official == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物/副本里没有 cublasDgemmGroupedBatched");
  }

  const int m0 = 8, n0 = 6, k0 = 10;
  const int m1 = 4, n1 = 3, k1 = 5;
  const double alpha = 1.0, beta = 0.0;
  std::vector<double> a0(m0 * k0, 1.0), b0(k0 * n0, 1.0), c00(m0 * n0, 0.0);
  std::vector<double> a1(m1 * k1, 1.0), b1(k1 * n1, 1.0), c10(m1 * n1, 0.0);
  std::vector<double> a11(m1 * k1, 1.0), b11(k1 * n1, 1.0), c11(m1 * n1, 0.0);
  DeviceBuffer dba0, dbb0, dbc00, dba1, dbb1, dbc10, dba11, dbb11, dbc11;
  const bool alloc_ok =
      UploadF64(a0, &dba0) && UploadF64(b0, &dbb0) && UploadF64(c00, &dbc00) &&
      UploadF64(a1, &dba1) && UploadF64(b1, &dbb1) && UploadF64(c10, &dbc10) &&
      UploadF64(a11, &dba11) && UploadF64(b11, &dbb11) && UploadF64(c11, &dbc11);
  if (!alloc_ok) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }
  // 我们那份 C 缓冲（官方/我们各一份，避免覆盖）。
  DeviceBuffer dbc00o, dbc10o, dbc11o;
  if (!UploadF64(c00, &dbc00o) || !UploadF64(c10, &dbc10o) ||
      !UploadF64(c11, &dbc11o)) {
    OfficialDestroy()(handle);
    SKIP_TEST("C 缓冲上传失败");
  }
  std::vector<CUdeviceptr> arr_off = {dba0.ptr, dba1.ptr, dba11.ptr,
                                      dbb0.ptr, dbb1.ptr, dbb11.ptr,
                                      dbc00.ptr, dbc10.ptr, dbc11.ptr};
  std::vector<CUdeviceptr> arr_our = {dba0.ptr, dba1.ptr, dba11.ptr,
                                      dbb0.ptr, dbb1.ptr, dbb11.ptr,
                                      dbc00o.ptr, dbc10o.ptr, dbc11o.ptr};
  DeviceBuffer dcoff, dour;
  if (!UploadPtrArray(arr_off, &dcoff) || !UploadPtrArray(arr_our, &dour)) {
    OfficialDestroy()(handle);
    SKIP_TEST("指针数组上传失败");
  }
  const auto* aarr_off = reinterpret_cast<const double* const*>(dcoff.ptr);
  const auto* barr_off = reinterpret_cast<const double* const*>(dcoff.ptr + 3 * 8);
  auto* c_arr_off = reinterpret_cast<double* const*>(dcoff.ptr + 6 * 8);
  const auto* aarr_our = reinterpret_cast<const double* const*>(dour.ptr);
  const auto* barr_our = reinterpret_cast<const double* const*>(dour.ptr + 3 * 8);
  auto* c_arr_our = reinterpret_cast<double* const*>(dour.ptr + 6 * 8);

  const cublasOperation_t ta[2] = {CUBLAS_OP_N, CUBLAS_OP_N};
  const cublasOperation_t tb[2] = {CUBLAS_OP_N, CUBLAS_OP_N};
  const int ma[2] = {m0, m1}, na[2] = {n0, n1}, ka[2] = {k0, k1};
  const double alpha_arr[2] = {alpha, alpha}, beta_arr[2] = {beta, beta};
  const int lda_arr[2] = {m0, m1}, ldb_arr[2] = {k0, k1}, ldc_arr[2] = {m0, m1};
  const int gsz[2] = {1, 2};

  const cublasStatus_t rc_off =
      official(handle, ta, tb, ma, na, ka, alpha_arr, aarr_off, lda_arr, barr_off,
               ldb_arr, beta_arr, c_arr_off, ldc_arr, 2, gsz);
  SyncHandleStream(handle);
  const uint64_t launch_before = launch();
  const unsigned long long local_before = d_local();
  const cublasStatus_t rc_our =
      ours(handle, ta, tb, ma, na, ka, alpha_arr, aarr_our, lda_arr, barr_our, ldb_arr,
           beta_arr, c_arr_our, ldc_arr, 2, gsz);
  SyncHandleStream(handle);
  const uint64_t launch_after = launch();
  const unsigned long long local_after = d_local();

  EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
  EXPECT_EQ(static_cast<int>(rc_off), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(local_after - local_before, 1ULL);
  EXPECT_EQ(launch_after - launch_before, 3ULL);
  {
    std::vector<double> out0, out10, out11;
    DownloadF64(dbc00o, &out0);
    DownloadF64(dbc10o, &out10);
    DownloadF64(dbc11o, &out11);
    bool ok0 = true, ok10 = true, ok11 = true;
    for (double v : out0) if (v != 10.0) ok0 = false;
    for (double v : out10) if (v != 5.0) ok10 = false;
    for (double v : out11) if (v != 5.0) ok11 = false;
    EXPECT_TRUE(ok0);
    EXPECT_TRUE(ok10);
    EXPECT_TRUE(ok11);
  }

  // 转发：group_size[0] = 0。
  {
    const int gsz0[2] = {0, 2};
    const unsigned long long lb = d_local();
    const unsigned long long rb = reject(RejectReason::kTypedGemmRejectGroupShape);
    const cublasStatus_t rc_off =
        official(handle, ta, tb, ma, na, ka, alpha_arr, aarr_off, lda_arr, barr_off,
                 ldb_arr, beta_arr, c_arr_off, ldc_arr, 2, gsz0);
    SyncHandleStream(handle);
    const cublasStatus_t rc_our =
        ours(handle, ta, tb, ma, na, ka, alpha_arr, aarr_our, lda_arr, barr_our,
             ldb_arr, beta_arr, c_arr_our, ldc_arr, 2, gsz0);
    SyncHandleStream(handle);
    EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
    EXPECT_EQ(d_local() - lb, 0ULL);
    EXPECT_EQ(reject(RejectReason::kTypedGemmRejectGroupShape) - rb, 1ULL);
  }

  FreeDevice(&dba0); FreeDevice(&dbb0); FreeDevice(&dbc00); FreeDevice(&dba1);
  FreeDevice(&dbb1); FreeDevice(&dbc10); FreeDevice(&dba11); FreeDevice(&dbb11);
  FreeDevice(&dbc11); FreeDevice(&dbc00o); FreeDevice(&dbc10o); FreeDevice(&dbc11o);
  FreeDevice(&dcoff); FreeDevice(&dour);
  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// C/Z 族（层 ③：复数）—— 符号 typedef / 钩子 / 测试
// ════════════════════════════════════════════════════════════════════════════

namespace {

// C 族符号的显式 typedef（逐字对齐 cublas_api.h / cublas.h）。
using CgemmV1FnT = void (*)(char, char, int, int, int, cuComplex, const cuComplex*,
                            int, const cuComplex*, int, cuComplex, cuComplex*, int);
using CgemmV2FnT = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                      int, int, int, const cuComplex*, const cuComplex*,
                                      int, const cuComplex*, int, const cuComplex*,
                                      cuComplex*, int);
using CgemmExFnT = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                      int, int, int, const cuComplex*, const void*,
                                      cudaDataType, int, const void*, cudaDataType, int,
                                      const cuComplex*, void*, cudaDataType, int);
using CgemmBatchedFnT = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                           cublasOperation_t, int, int, int,
                                           const cuComplex*, const cuComplex* const*,
                                           int, const cuComplex* const*, int,
                                           const cuComplex*, cuComplex* const*, int,
                                           int);
using CgemmStridedFnT = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                           cublasOperation_t, int, int, int,
                                           const cuComplex*, const cuComplex*, int,
                                           long long, const cuComplex*, int, long long,
                                           const cuComplex*, cuComplex*, int, long long,
                                           int);
using Cgemm3mFnT = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                      int, int, int, const cuComplex*, const cuComplex*,
                                      int, const cuComplex*, int, const cuComplex*,
                                      cuComplex*, int);
// Z 族。
using ZgemmV1FnT = void (*)(char, char, int, int, int, cuDoubleComplex,
                            const cuDoubleComplex*, int, const cuDoubleComplex*, int,
                            cuDoubleComplex, cuDoubleComplex*, int);
using ZgemmV2FnT = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                      int, int, int, const cuDoubleComplex*,
                                      const cuDoubleComplex*, int, const cuDoubleComplex*,
                                      int, const cuDoubleComplex*, cuDoubleComplex*, int);
using ZgemmBatchedFnT = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                           cublasOperation_t, int, int, int,
                                           const cuDoubleComplex*,
                                           const cuDoubleComplex* const*, int,
                                           const cuDoubleComplex* const*, int,
                                           const cuDoubleComplex*,
                                           cuDoubleComplex* const*, int, int);
using ZgemmStridedFnT = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                           cublasOperation_t, int, int, int,
                                           const cuDoubleComplex*, const cuDoubleComplex*,
                                           int, long long, const cuDoubleComplex*, int,
                                           long long, const cuDoubleComplex*,
                                           cuDoubleComplex*, int, long long, int);
using Zgemm3mFnT = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                      int, int, int, const cuDoubleComplex*,
                                      const cuDoubleComplex*, int, const cuDoubleComplex*,
                                      int, const cuDoubleComplex*, cuDoubleComplex*, int);

CgemmV2FnT ProductCgemmV2() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr : reinterpret_cast<CgemmV2FnT>(dlsym(h, "cublasCgemm_v2"));
}
CgemmExFnT ProductCgemmEx() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr : reinterpret_cast<CgemmExFnT>(dlsym(h, "cublasCgemmEx"));
}
CgemmBatchedFnT ProductCgemmBatched() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<CgemmBatchedFnT>(dlsym(h, "cublasCgemmBatched"));
}
Cgemm3mFnT ProductCgemm3m() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr : reinterpret_cast<Cgemm3mFnT>(dlsym(h, "cublasCgemm3m"));
}
ZgemmV2FnT ProductZgemmV2() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr : reinterpret_cast<ZgemmV2FnT>(dlsym(h, "cublasZgemm_v2"));
}
ZgemmBatchedFnT ProductZgemmBatched() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<ZgemmBatchedFnT>(dlsym(h, "cublasZgemmBatched"));
}
Zgemm3mFnT ProductZgemm3m() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr : reinterpret_cast<Zgemm3mFnT>(dlsym(h, "cublasZgemm3m"));
}

CgemmV2FnT OfficialCgemmV2() {
  return OfficialSymbol<CgemmV2FnT>(kCublasSoname, "cublasCgemm_v2");
}
CgemmExFnT OfficialCgemmEx() {
  return OfficialSymbol<CgemmExFnT>(kCublasSoname, "cublasCgemmEx");
}
CgemmBatchedFnT OfficialCgemmBatched() {
  return OfficialSymbol<CgemmBatchedFnT>(kCublasSoname, "cublasCgemmBatched");
}
Cgemm3mFnT OfficialCgemm3m() {
  return OfficialSymbol<Cgemm3mFnT>(kCublasSoname, "cublasCgemm3m");
}
ZgemmV2FnT OfficialZgemmV2() {
  return OfficialSymbol<ZgemmV2FnT>(kCublasSoname, "cublasZgemm_v2");
}
ZgemmBatchedFnT OfficialZgemmBatched() {
  return OfficialSymbol<ZgemmBatchedFnT>(kCublasSoname, "cublasZgemmBatched");
}
Zgemm3mFnT OfficialZgemm3m() {
  return OfficialSymbol<Zgemm3mFnT>(kCublasSoname, "cublasZgemm3m");
}

// ProductCLocal / ProductZLocal 已在钩子段定义；此处追加复数启动计数钩子。
LaunchCountFn ProductCplx32Launch() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<LaunchCountFn>(
                            dlsym(h, "opencuda_cublas_typedgemm_cplx32_launch_count"));
}
LaunchCountFn ProductZcplx64Launch() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<LaunchCountFn>(
                            dlsym(h, "opencuda_cublas_typedgemm_zcplx64_launch_count"));
}

}  // namespace

// ── C/Z binding 申报：26 符号在产物里是强定义 ───────────────────────────────────
TEST(CublasTypedGemmCZ, BindingDeclarationsAreStrong) {
  const std::string path = ProductPath();
  if (path.empty()) {
    SKIP_TEST("找不到产物 libcublas.so.13");
  }
  const char* const symbols[] = {
      // C 族 17。
      "cublasCgemm",              "cublasCgemm_v2",
      "cublasCgemm_v2_64",        "cublasCgemmEx",
      "cublasCgemmEx_64",         "cublasCgemmBatched",
      "cublasCgemmBatched_64",    "cublasCgemmStridedBatched",
      "cublasCgemmStridedBatched_64", "cublasCgemm3m",
      "cublasCgemm3m_64",         "cublasCgemm3mEx",
      "cublasCgemm3mEx_64",       "cublasCgemm3mBatched",
      "cublasCgemm3mBatched_64",  "cublasCgemm3mStridedBatched",
      "cublasCgemm3mStridedBatched_64",
      // Z 族 9。
      "cublasZgemm",              "cublasZgemm_v2",
      "cublasZgemm_v2_64",        "cublasZgemmBatched",
      "cublasZgemmBatched_64",    "cublasZgemmStridedBatched",
      "cublasZgemmStridedBatched_64", "cublasZgemm3m",
      "cublasZgemm3m_64",
  };
  for (const char* s : symbols) {
    const auto info = QueryDynamicSymbol(path, s);
    EXPECT_EQ(static_cast<int>(info.binding),
              static_cast<int>(SymbolBinding::kGlobal));
    EXPECT_TRUE(info.defined);
  }
}

// ── Cgemm_v2：本地（数值 vs 官方容差 + CPU 参考 + 跨运行自洽）──────────────────
TEST(CublasTypedGemmC, CgemmV2LocalMatchesOfficialAndReference) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  CgemmV2FnT official = OfficialCgemmV2();
  CgemmV2FnT ours = ProductCgemmV2();
  auto c_local = ProductCLocal();
  auto launch = ProductCplx32Launch();
  if (ours == nullptr || official == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物/副本里没有 cublasCgemm_v2");
  }

  const int m = 32, n = 24, k = 16;
  const cuComplex alpha{1.25f, 0.5f}, beta{0.5f, -0.25f};
  Rng rng;
  std::vector<cuComplex> log_a(m * k), log_b(k * n), c0(m * n);
  for (int i = 0; i < m * k; ++i) log_a[i] = FC32Val(rng, i);
  for (int i = 0; i < k * n; ++i) log_b[i] = FC32Val(rng, i + 2);
  for (int i = 0; i < m * n; ++i) c0[i] = FC32Val(rng, i + 4);

  const std::vector<cuComplex> pa = PackA(log_a, m, k, false, m);
  const std::vector<cuComplex> pb = PackB(log_b, n, k, false, k);
  const std::vector<cuComplex> pc = PackC(c0, m, n, m);
  DeviceBuffer ba, bb, bc_off, bc_our, bc_our2;
  if (!UploadC32(pa, &ba) || !UploadC32(pb, &bb) || !UploadC32(pc, &bc_off) ||
      !UploadC32(pc, &bc_our) || !UploadC32(pc, &bc_our2)) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }

  const cublasStatus_t rc_off =
      official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
               reinterpret_cast<const cuComplex*>(ba.ptr), m,
               reinterpret_cast<const cuComplex*>(bb.ptr), k, &beta,
               reinterpret_cast<cuComplex*>(bc_off.ptr), m);
  SyncHandleStream(handle);
  const uint64_t launch_before = launch();
  const unsigned long long local_before = c_local();
  const cublasStatus_t rc_our =
      ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
           reinterpret_cast<const cuComplex*>(ba.ptr), m,
           reinterpret_cast<const cuComplex*>(bb.ptr), k, &beta,
           reinterpret_cast<cuComplex*>(bc_our.ptr), m);
  SyncHandleStream(handle);
  const uint64_t launch_after = launch();
  const unsigned long long local_after = c_local();
  ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
       reinterpret_cast<const cuComplex*>(ba.ptr), m,
       reinterpret_cast<const cuComplex*>(bb.ptr), k, &beta,
       reinterpret_cast<cuComplex*>(bc_our2.ptr), m);
  SyncHandleStream(handle);

  std::vector<cuComplex> out_off, out_our, out_our2;
  DownloadC32(bc_off, &out_off);
  DownloadC32(bc_our, &out_our);
  DownloadC32(bc_our2, &out_our2);

  EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
  EXPECT_EQ(static_cast<int>(rc_off), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(local_after - local_before, 1ULL);
  EXPECT_EQ(launch_after - launch_before, 1ULL);
  EXPECT_TRUE(out_our.size() == out_our2.size() &&
              std::memcmp(out_our.data(), out_our2.data(),
                          out_our.size() * sizeof(out_our[0])) == 0);
  const std::vector<cuComplex> logic_our = UnpackC(out_our, m, n, m);
  const std::vector<cuComplex> logic_off = UnpackC(out_off, m, n, m);
  double max_diff = 0;
  EXPECT_EQ(CompareCplx(logic_our, logic_off, kCplx32Rtol, kCplx32Atol, &max_diff), 0);
  const std::vector<cuComplex> ref =
      ReferenceGemmCplx32(log_a, log_b, c0, m, n, k, alpha, beta);
  EXPECT_EQ(CompareCplx(logic_our, ref, kCplx32Rtol, kCplx32Atol, &max_diff), 0);

  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc_off); FreeDevice(&bc_our);
  FreeDevice(&bc_our2);
  OfficialDestroy()(handle);
}

// ── CgemmEx：本地（C_32F，C≡k 复数）+ 转发（R_32F → type）──────────────────────
TEST(CublasTypedGemmC, CgemmExLocalC32FAndForwardType) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  CgemmExFnT official = OfficialCgemmEx();
  CgemmExFnT ours = ProductCgemmEx();
  auto c_local = ProductCLocal();
  auto launch = ProductCplx32Launch();
  auto reject = ProductRejectCount();
  if (ours == nullptr || official == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物/副本里没有 cublasCgemmEx");
  }

  const int m = 8, n = 6, k = 10;
  const cuComplex alpha{1.0f, 0.0f}, beta{0.0f, 0.0f};
  std::vector<cuComplex> a(m * k, cuComplex{1.0f, 0.0f});
  std::vector<cuComplex> b(k * n, cuComplex{1.0f, 0.0f});
  std::vector<cuComplex> c0(m * n, cuComplex{0.0f, 0.0f});
  DeviceBuffer ba, bb, bc_our;
  if (!UploadC32(a, &ba) || !UploadC32(b, &bb) || !UploadC32(c0, &bc_our)) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }

  {
    const uint64_t launch_before = launch();
    const unsigned long long local_before = c_local();
    const cublasStatus_t rc_our =
        ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, reinterpret_cast<const void*>(ba.ptr), CUDA_C_32F, m,
             reinterpret_cast<const void*>(bb.ptr), CUDA_C_32F, k, &beta, reinterpret_cast<void*>(bc_our.ptr), CUDA_C_32F, m);
    SyncHandleStream(handle);
    EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(CUBLAS_STATUS_SUCCESS));
    EXPECT_EQ(c_local() - local_before, 1ULL);
    EXPECT_EQ(launch() - launch_before, 1ULL);
    std::vector<cuComplex> out;
    DownloadC32(bc_our, &out);
    bool ok = true;
    for (const cuComplex& v : out) {
      if (v.x != static_cast<float>(k) || v.y != 0.0f) ok = false;
    }
    EXPECT_TRUE(ok);
  }
  {
    const unsigned long long lb = c_local();
    const uint64_t nb = launch();
    const unsigned long long rb = reject(RejectReason::kTypedGemmRejectType);
    DeviceBuffer bc_off;
    if (UploadC32(c0, &bc_off)) {
      const cublasStatus_t rc_off =
          official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
                   reinterpret_cast<const void*>(ba.ptr),
                   CUDA_R_32F, m, reinterpret_cast<const void*>(bb.ptr), CUDA_R_32F, k, &beta, reinterpret_cast<void*>(bc_off.ptr), CUDA_R_32F,
                   m);
      SyncHandleStream(handle);
      const cublasStatus_t rc_our =
          ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, reinterpret_cast<const void*>(ba.ptr), CUDA_R_32F,
               m, reinterpret_cast<const void*>(bb.ptr), CUDA_R_32F, k, &beta, reinterpret_cast<void*>(bc_off.ptr), CUDA_R_32F, m);
      SyncHandleStream(handle);
      EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
      EXPECT_EQ(c_local() - lb, 0ULL);
      EXPECT_EQ(launch() - nb, 0ULL);
      EXPECT_EQ(reject(RejectReason::kTypedGemmRejectType) - rb, 1ULL);
      FreeDevice(&bc_off);
    }
  }

  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc_our);
  OfficialDestroy()(handle);
}

// ── CgemmBatched：本地（batch=2，C≡k 复数）─────────────────────────────────────
TEST(CublasTypedGemmC, CgemmBatchedLocal) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  CgemmBatchedFnT ours = ProductCgemmBatched();
  auto c_local = ProductCLocal();
  auto launch = ProductCplx32Launch();
  if (ours == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物里没有 cublasCgemmBatched");
  }

  const int m = 8, n = 6, k = 10;
  const int batch = 2;
  const cuComplex alpha{1.0f, 0.0f}, beta{0.0f, 0.0f};
  std::vector<cuComplex> a(m * k, cuComplex{1.0f, 0.0f});
  std::vector<cuComplex> b(k * n, cuComplex{1.0f, 0.0f});
  std::vector<cuComplex> c0(m * n, cuComplex{0.0f, 0.0f});
  DeviceBuffer ba[batch], bb[batch], bc_our[batch];
  bool alloc_ok = true;
  for (int i = 0; i < batch; ++i) {
    alloc_ok = alloc_ok && UploadC32(a, &ba[i]) && UploadC32(b, &bb[i]) &&
               UploadC32(c0, &bc_our[i]);
  }
  if (!alloc_ok) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }
  std::vector<CUdeviceptr> a_arr = {ba[0].ptr, ba[1].ptr};
  std::vector<CUdeviceptr> b_arr = {bb[0].ptr, bb[1].ptr};
  std::vector<CUdeviceptr> c_arr = {bc_our[0].ptr, bc_our[1].ptr};
  DeviceBuffer da, db, dc;
  if (!UploadPtrArray(a_arr, &da) || !UploadPtrArray(b_arr, &db) ||
      !UploadPtrArray(c_arr, &dc)) {
    OfficialDestroy()(handle);
    SKIP_TEST("指针数组上传失败");
  }
  const auto* aarr = reinterpret_cast<const cuComplex* const*>(da.ptr);
  const auto* barr = reinterpret_cast<const cuComplex* const*>(db.ptr);
  auto* carr = reinterpret_cast<cuComplex* const*>(dc.ptr);

  const uint64_t launch_before = launch();
  const unsigned long long local_before = c_local();
  const cublasStatus_t rc_our =
      ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, aarr, m, barr, k, &beta,
           carr, m, batch);
  SyncHandleStream(handle);
  const uint64_t launch_after = launch();
  const unsigned long long local_after = c_local();

  EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(local_after - local_before, 1ULL);
  EXPECT_EQ(launch_after - launch_before, static_cast<uint64_t>(batch));
  for (int i = 0; i < batch; ++i) {
    std::vector<cuComplex> out;
    DownloadC32(bc_our[i], &out);
    bool ok = true;
    for (const cuComplex& v : out) {
      if (v.x != static_cast<float>(k) || v.y != 0.0f) ok = false;
    }
    EXPECT_TRUE(ok);
  }

  for (int i = 0; i < batch; ++i) {
    FreeDevice(&ba[i]); FreeDevice(&bb[i]); FreeDevice(&bc_our[i]);
  }
  FreeDevice(&da); FreeDevice(&db); FreeDevice(&dc);
  OfficialDestroy()(handle);
}

// ── Cgemm3m：本地（SA-0116 接线后：local 计数 Δ + C≡k 精确 + 与官方逐位 + 跨运行自洽）──
TEST(CublasTypedGemmC, Cgemm3mRoutesLocalAfterWiring) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  Cgemm3mFnT official = OfficialCgemm3m();
  Cgemm3mFnT ours = ProductCgemm3m();
  auto c_local = ProductCLocal();
  auto c3m_local = ProductC3mLocal();
  auto reject = ProductRejectCount();
  if (ours == nullptr || official == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物/副本里没有 cublasCgemm3m");
  }

  const int m = 8, n = 6, k = 10;
  const cuComplex alpha{1.0f, 0.0f}, beta{0.0f, 0.0f};
  std::vector<cuComplex> a(m * k, cuComplex{1.0f, 0.0f});
  std::vector<cuComplex> b(k * n, cuComplex{1.0f, 0.0f});
  std::vector<cuComplex> c0(m * n, cuComplex{0.0f, 0.0f});
  DeviceBuffer ba, bb, bc_off, bc_our, bc_our2;
  if (!UploadC32(a, &ba) || !UploadC32(b, &bb) || !UploadC32(c0, &bc_off) ||
      !UploadC32(c0, &bc_our) || !UploadC32(c0, &bc_our2)) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }

  // 官方参照（独立 C 缓冲）。
  const cublasStatus_t rc_off =
      official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
               reinterpret_cast<const cuComplex*>(ba.ptr), m,
               reinterpret_cast<const cuComplex*>(bb.ptr), k, &beta,
               reinterpret_cast<cuComplex*>(bc_off.ptr), m);
  SyncHandleStream(handle);

  const unsigned long long lb = c_local();
  const unsigned long long l3 = c3m_local();
  const unsigned long long rb = reject(RejectReason::kTypedGemmReject3mEp);
  const cublasStatus_t rc_our =
      ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
           reinterpret_cast<const cuComplex*>(ba.ptr), m,
           reinterpret_cast<const cuComplex*>(bb.ptr), k, &beta,
           reinterpret_cast<cuComplex*>(bc_our.ptr), m);
  SyncHandleStream(handle);
  // 本地路由（第一遍调用后）：恰好一次 local；3m_ep 不动（接线后合法调用不再计 EP）。
  EXPECT_EQ(c_local() - lb, 1ULL);
  EXPECT_EQ(c3m_local() - l3, 1ULL);
  EXPECT_EQ(reject(RejectReason::kTypedGemmReject3mEp) - rb, 0ULL);
  // 跨运行自洽（第二遍，独立缓冲）。
  const cublasStatus_t rc_our2 =
      ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
           reinterpret_cast<const cuComplex*>(ba.ptr), m,
           reinterpret_cast<const cuComplex*>(bb.ptr), k, &beta,
           reinterpret_cast<cuComplex*>(bc_our2.ptr), m);
  SyncHandleStream(handle);

  EXPECT_EQ(static_cast<int>(rc_off), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(static_cast<int>(rc_our2), static_cast<int>(CUBLAS_STATUS_SUCCESS));

  // 数值：C≡k 精确（A/B 全 (1,0)、alpha=(1,0)、beta=(0,0) → C[i][j]=(k,0)）；
  // 与官方逐位一致；跨运行逐位一致。
  std::vector<cuComplex> raw_off(bc_off.bytes / 8), raw_our(bc_our.bytes / 8),
      raw_our2(bc_our2.bytes / 8);
  ASSERT_TRUE(DownloadC32(bc_off, &raw_off));
  ASSERT_TRUE(DownloadC32(bc_our, &raw_our));
  ASSERT_TRUE(DownloadC32(bc_our2, &raw_our2));
  int bad = 0;
  for (int i = 0; i < m * n; ++i) {
    if (raw_our[i].x != static_cast<float>(k) || raw_our[i].y != 0.0f) ++bad;
  }
  EXPECT_EQ(bad, 0);
  EXPECT_EQ(std::memcmp(raw_our.data(), raw_off.data(), raw_our.size() * 8), 0);
  EXPECT_EQ(std::memcmp(raw_our.data(), raw_our2.data(), raw_our.size() * 8), 0);

  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc_off);
  FreeDevice(&bc_our); FreeDevice(&bc_our2);
  OfficialDestroy()(handle);
}

// ── Zgemm_v2：本地（数值 vs 官方容差 + CPU 参考 + 跨运行自洽）──────────────────
TEST(CublasTypedGemmZ, ZgemmV2LocalMatchesOfficialAndReference) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  ZgemmV2FnT official = OfficialZgemmV2();
  ZgemmV2FnT ours = ProductZgemmV2();
  auto z_local = ProductZLocal();
  auto launch = ProductZcplx64Launch();
  if (ours == nullptr || official == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物/副本里没有 cublasZgemm_v2");
  }

  const int m = 32, n = 24, k = 16;
  const cuDoubleComplex alpha{1.25, 0.5}, beta{0.5, -0.25};
  Rng rng;
  std::vector<cuDoubleComplex> log_a(m * k), log_b(k * n), c0(m * n);
  for (int i = 0; i < m * k; ++i) log_a[i] = FC64Val(rng, i);
  for (int i = 0; i < k * n; ++i) log_b[i] = FC64Val(rng, i + 2);
  for (int i = 0; i < m * n; ++i) c0[i] = FC64Val(rng, i + 4);

  const std::vector<cuDoubleComplex> pa = PackA(log_a, m, k, false, m);
  const std::vector<cuDoubleComplex> pb = PackB(log_b, n, k, false, k);
  const std::vector<cuDoubleComplex> pc = PackC(c0, m, n, m);
  DeviceBuffer ba, bb, bc_off, bc_our, bc_our2;
  if (!UploadC64(pa, &ba) || !UploadC64(pb, &bb) || !UploadC64(pc, &bc_off) ||
      !UploadC64(pc, &bc_our) || !UploadC64(pc, &bc_our2)) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }

  const cublasStatus_t rc_off =
      official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
               reinterpret_cast<const cuDoubleComplex*>(ba.ptr), m,
               reinterpret_cast<const cuDoubleComplex*>(bb.ptr), k, &beta,
               reinterpret_cast<cuDoubleComplex*>(bc_off.ptr), m);
  SyncHandleStream(handle);
  const uint64_t launch_before = launch();
  const unsigned long long local_before = z_local();
  const cublasStatus_t rc_our =
      ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
           reinterpret_cast<const cuDoubleComplex*>(ba.ptr), m,
           reinterpret_cast<const cuDoubleComplex*>(bb.ptr), k, &beta,
           reinterpret_cast<cuDoubleComplex*>(bc_our.ptr), m);
  SyncHandleStream(handle);
  const uint64_t launch_after = launch();
  const unsigned long long local_after = z_local();
  ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
       reinterpret_cast<const cuDoubleComplex*>(ba.ptr), m,
       reinterpret_cast<const cuDoubleComplex*>(bb.ptr), k, &beta,
       reinterpret_cast<cuDoubleComplex*>(bc_our2.ptr), m);
  SyncHandleStream(handle);

  std::vector<cuDoubleComplex> out_off, out_our, out_our2;
  DownloadC64(bc_off, &out_off);
  DownloadC64(bc_our, &out_our);
  DownloadC64(bc_our2, &out_our2);

  EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(rc_off));
  EXPECT_EQ(static_cast<int>(rc_off), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(local_after - local_before, 1ULL);
  EXPECT_EQ(launch_after - launch_before, 1ULL);
  EXPECT_TRUE(out_our.size() == out_our2.size() &&
              std::memcmp(out_our.data(), out_our2.data(),
                          out_our.size() * sizeof(out_our[0])) == 0);
  const std::vector<cuDoubleComplex> logic_our = UnpackC(out_our, m, n, m);
  const std::vector<cuDoubleComplex> logic_off = UnpackC(out_off, m, n, m);
  double max_diff = 0;
  EXPECT_EQ(CompareCplx(logic_our, logic_off, kZcplx64Rtol, kZcplx64Atol, &max_diff), 0);
  const std::vector<cuDoubleComplex> ref =
      ReferenceGemmCplx64(log_a, log_b, c0, m, n, k, alpha, beta);
  EXPECT_EQ(CompareCplx(logic_our, ref, kZcplx64Rtol, kZcplx64Atol, &max_diff), 0);

  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc_off); FreeDevice(&bc_our);
  FreeDevice(&bc_our2);
  OfficialDestroy()(handle);
}

// ── ZgemmBatched：本地（batch=2，C≡k 复数）─────────────────────────────────────
TEST(CublasTypedGemmZ, ZgemmBatchedLocal) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  ZgemmBatchedFnT ours = ProductZgemmBatched();
  auto z_local = ProductZLocal();
  auto launch = ProductZcplx64Launch();
  if (ours == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物里没有 cublasZgemmBatched");
  }

  const int m = 8, n = 6, k = 10;
  const int batch = 2;
  const cuDoubleComplex alpha{1.0, 0.0}, beta{0.0, 0.0};
  std::vector<cuDoubleComplex> a(m * k, cuDoubleComplex{1.0, 0.0});
  std::vector<cuDoubleComplex> b(k * n, cuDoubleComplex{1.0, 0.0});
  std::vector<cuDoubleComplex> c0(m * n, cuDoubleComplex{0.0, 0.0});
  DeviceBuffer ba[batch], bb[batch], bc_our[batch];
  bool alloc_ok = true;
  for (int i = 0; i < batch; ++i) {
    alloc_ok = alloc_ok && UploadC64(a, &ba[i]) && UploadC64(b, &bb[i]) &&
               UploadC64(c0, &bc_our[i]);
  }
  if (!alloc_ok) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }
  std::vector<CUdeviceptr> a_arr = {ba[0].ptr, ba[1].ptr};
  std::vector<CUdeviceptr> b_arr = {bb[0].ptr, bb[1].ptr};
  std::vector<CUdeviceptr> c_arr = {bc_our[0].ptr, bc_our[1].ptr};
  DeviceBuffer da, db, dc;
  if (!UploadPtrArray(a_arr, &da) || !UploadPtrArray(b_arr, &db) ||
      !UploadPtrArray(c_arr, &dc)) {
    OfficialDestroy()(handle);
    SKIP_TEST("指针数组上传失败");
  }
  const auto* aarr = reinterpret_cast<const cuDoubleComplex* const*>(da.ptr);
  const auto* barr = reinterpret_cast<const cuDoubleComplex* const*>(db.ptr);
  auto* carr = reinterpret_cast<cuDoubleComplex* const*>(dc.ptr);

  const uint64_t launch_before = launch();
  const unsigned long long local_before = z_local();
  const cublasStatus_t rc_our =
      ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, aarr, m, barr, k, &beta,
           carr, m, batch);
  SyncHandleStream(handle);
  const uint64_t launch_after = launch();
  const unsigned long long local_after = z_local();

  EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(local_after - local_before, 1ULL);
  EXPECT_EQ(launch_after - launch_before, static_cast<uint64_t>(batch));
  for (int i = 0; i < batch; ++i) {
    std::vector<cuDoubleComplex> out;
    DownloadC64(bc_our[i], &out);
    bool ok = true;
    for (const cuDoubleComplex& v : out) {
      if (v.x != static_cast<double>(k) || v.y != 0.0) ok = false;
    }
    EXPECT_TRUE(ok);
  }

  for (int i = 0; i < batch; ++i) {
    FreeDevice(&ba[i]); FreeDevice(&bb[i]); FreeDevice(&bc_our[i]);
  }
  FreeDevice(&da); FreeDevice(&db); FreeDevice(&dc);
  OfficialDestroy()(handle);
}

// ── Zgemm3m：本地（SA-0116 接线后：local 计数 Δ + C≡k 精确 + 与官方逐位 + 跨运行自洽）──
TEST(CublasTypedGemmZ, Zgemm3mRoutesLocalAfterWiring) {
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) SKIP_TEST(reason);
  Zgemm3mFnT official = OfficialZgemm3m();
  Zgemm3mFnT ours = ProductZgemm3m();
  auto z_local = ProductZLocal();
  auto z3m_local = ProductZ3mLocal();
  auto reject = ProductRejectCount();
  if (ours == nullptr || official == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("产物/副本里没有 cublasZgemm3m");
  }

  const int m = 8, n = 6, k = 10;
  const cuDoubleComplex alpha{1.0, 0.0}, beta{0.0, 0.0};
  std::vector<cuDoubleComplex> a(m * k, cuDoubleComplex{1.0, 0.0});
  std::vector<cuDoubleComplex> b(k * n, cuDoubleComplex{1.0, 0.0});
  std::vector<cuDoubleComplex> c0(m * n, cuDoubleComplex{0.0, 0.0});
  DeviceBuffer ba, bb, bc_off, bc_our, bc_our2;
  if (!UploadC64(a, &ba) || !UploadC64(b, &bb) || !UploadC64(c0, &bc_off) ||
      !UploadC64(c0, &bc_our) || !UploadC64(c0, &bc_our2)) {
    OfficialDestroy()(handle);
    SKIP_TEST("设备分配/上传失败");
  }

  // 官方参照（独立 C 缓冲）。
  const cublasStatus_t rc_off =
      official(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
               reinterpret_cast<const cuDoubleComplex*>(ba.ptr), m,
               reinterpret_cast<const cuDoubleComplex*>(bb.ptr), k, &beta,
               reinterpret_cast<cuDoubleComplex*>(bc_off.ptr), m);
  SyncHandleStream(handle);

  const unsigned long long lb = z_local();
  const unsigned long long l3 = z3m_local();
  const unsigned long long rb = reject(RejectReason::kTypedGemmReject3mEp);
  const cublasStatus_t rc_our =
      ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
           reinterpret_cast<const cuDoubleComplex*>(ba.ptr), m,
           reinterpret_cast<const cuDoubleComplex*>(bb.ptr), k, &beta,
           reinterpret_cast<cuDoubleComplex*>(bc_our.ptr), m);
  SyncHandleStream(handle);
  // 本地路由（第一遍调用后）：恰好一次 local；3m_ep 不动。
  EXPECT_EQ(z_local() - lb, 1ULL);
  EXPECT_EQ(z3m_local() - l3, 1ULL);
  EXPECT_EQ(reject(RejectReason::kTypedGemmReject3mEp) - rb, 0ULL);
  // 跨运行自洽（第二遍，独立缓冲）。
  const cublasStatus_t rc_our2 =
      ours(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
           reinterpret_cast<const cuDoubleComplex*>(ba.ptr), m,
           reinterpret_cast<const cuDoubleComplex*>(bb.ptr), k, &beta,
           reinterpret_cast<cuDoubleComplex*>(bc_our2.ptr), m);
  SyncHandleStream(handle);

  EXPECT_EQ(static_cast<int>(rc_off), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(static_cast<int>(rc_our), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(static_cast<int>(rc_our2), static_cast<int>(CUBLAS_STATUS_SUCCESS));

  // 数值：C≡k 精确（fp64）；与官方逐位一致；跨运行逐位一致。
  std::vector<cuDoubleComplex> raw_off(bc_off.bytes / 16),
      raw_our(bc_our.bytes / 16), raw_our2(bc_our2.bytes / 16);
  ASSERT_TRUE(DownloadC64(bc_off, &raw_off));
  ASSERT_TRUE(DownloadC64(bc_our, &raw_our));
  ASSERT_TRUE(DownloadC64(bc_our2, &raw_our2));
  int bad = 0;
  for (int i = 0; i < m * n; ++i) {
    if (raw_our[i].x != static_cast<double>(k) || raw_our[i].y != 0.0) ++bad;
  }
  EXPECT_EQ(bad, 0);
  EXPECT_EQ(std::memcmp(raw_our.data(), raw_off.data(), raw_our.size() * 16), 0);
  EXPECT_EQ(std::memcmp(raw_our.data(), raw_our2.data(), raw_our.size() * 16), 0);

  FreeDevice(&ba); FreeDevice(&bb); FreeDevice(&bc_off);
  FreeDevice(&bc_our); FreeDevice(&bc_our2);
  OfficialDestroy()(handle);
}