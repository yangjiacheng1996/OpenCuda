// OpenCuda · 单元测试 · 经典 **批量** GEMM（cublasSgemmStridedBatched）与
//                             经典 **GEMV**（cublasSgemv_v2）的入口行为
//
// 任务：T-m2-classic-gemm-more · SA-0021
//
// ── 这个文件测什么 ──────────────────────────────────────────────────────────
//
// SA-0020 把 cublasSgemm_v2 改成「自研内核优先，不支持则转发」。
// 本轮把**同一颗内核**用到另外两个经典入口上：
//
//   1. cublasSgemmStridedBatched —— 批量 GEMM（transformer 的 QKᵀ / PV 就是它）
//   2. cublasSgemv_v2             —— GEMV（LLM 自回归解码每一步一次）
//
// 验证**入口的分派行为**：
//
//   1. **支持的配置** → 走**本地路径**（自研内核），数值与官方一致；
//   2. **不支持的配置** → **原样转发**给官方，返回值与数值都与官方一致。
//
// ── 怎么证明「走的是本地路径」而不是「走的是转发路径」────────────────────────
//
// ⚠️ **光看结果区分不了**：本地路径必须与官方一致才有意义 → 返回值与数值
//    都一样。所以本文件用产物导出的观测钩子
//    `opencuda_cublas_gemm_fp32_launch_count()`（src/libcudart/cublas/
//    cublas_gemm_probe.cc）—— 它统计「本地路径实际启动过多少次内核」。
//    本地路径 +1（批量 GEMM 是 **batchCount 次**）；转发路径**不变**。
//
//    ⚠️ 这个钩子的名字**不能**与 libcublasLt 那边的
//    `opencuda_gemm_fp32_launch_count` 相同 —— 三个产物的导出符号集必须
//    两两不相交（scripts/build.sh 的产物体检会判 FAIL）。
//
// ⚠️ 句柄都用**官方改名副本**创建（cublas_test_support.h 的 OfficialSymbol
//    那一套）—— 我们的实现读的是同一批对象，转发路径也是转到同一份官方
//    实现 → 两侧完全可比。
//
// ⚠️ **不要**在单测里替换任何官方库（本文件不碰 lib/ 目录）。
//
// ⚠️ **不要**写「指针指向非法设备地址」的用例 —— 官方会段错误。
//    本文件只写官方**实测安全**的退化输入：NULL handle（官方返回
//    NOT_INITIALIZED）与 NULL 矩阵（官方返回 INVALID_VALUE），两者都实测过不崩。
//
// ── 列主序（经典 API 恒定列主序）──────────────────────────────────────────
//
//   C = alpha * op(A) * op(B) + beta * C
//
//   矩阵     存储形状（**列主序**）             ld 的下限
//   ───────  ──────────────────────────────────   ─────────
//   A        transa == N → m×k                   lda ≥ m
//            transa == T → k×m                   lda ≥ k
//   B        transb == N → k×n                   ldb ≥ k
//            transb == T → n×k                   ldb ≥ n
//   C        m×n                                ldc ≥ m
//
// 列主序的线性下标 = 行 + 列 * ld。
//
// ── GEMV 的形状约定（**官方实测**，不是照抄文档）────────────────────────────
//
// ⚠️ **trans == T 时 m 与 n 的角色互换**（实测，见
//    src/libcudart/cublas/cublas_sgemv_v2.cc 的文件头）：
//
//   A  **两种 trans 下都是 m×n 的列主序矩阵**，lda ≥ m；
//   trans == N → y[i] = alpha * sum_{j<n} A(i,j)·x[j] + beta·y[i]，i ∈ [0,m)
//                 （x 长度 n，y 长度 m）
//   trans == T → y[j] = alpha * sum_{i<m} A(i,j)·x[i] + beta·y[j]，j ∈ [0,n)
//                 （x 长度 m，y 长度 n）
//
// ⚠️ 本文件**不用** gemm_reference.h 的 BuildInputs 来打包 —— 它只能生成
//    「正好等于行数」的 ld；这里要支持带余量的 ld 与**逐批不同的数据**
//    （批次数据必须不同，否则「stride 写错」这个 bug 根本测不出来）→
//    所以自己写一份打包函数；两者的一致性由
//    PackingMatchesReferenceBuildInputs 这个用例守着。

#include <cublas_api.h>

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
#include "kernels/gemm_reference.h"
#include "kernels/gemm_tolerance.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::kCublasSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::kernel_test::BuildInputs;
using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::Element;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;
using opencuda::kernel_test::LoadFp32Tolerance;
using opencuda::kernel_test::ProbeLayout;
using opencuda::kernel_test::ReferenceGemm;
using opencuda::kernel_test::ResolveLayout;
using opencuda::kernel_test::StoredIndex;
using opencuda::kernel_test::Tolerance;

// ── 产物定位（与 test_cublas_sgemm.cc 同一套路）──────────────────────────────

// 产物与本测试可执行文件在同一个目录（CMake 的输出目录）。
std::string ExecutableDir() {
  char buffer[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
  if (n <= 0) {
    return std::string();
  }
  buffer[n] = '\0';
  const std::string path(buffer);
  const size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) {
    return std::string();
  }
  return path.substr(0, slash);
}

// 经典 API 住在 **libcublas.so.13**（不是 libcublasLt.so.13）。
std::string ProductPath() {
  const std::string dir = ExecutableDir();
  if (dir.empty()) {
    return std::string();
  }
  const std::string path = dir + "/libcublas.so.13";
  return opencuda::common::FileExists(path) ? path : std::string();
}

// 载入产物（进程内只载一次）。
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

// 产物里的两个经典入口（我们的实现）。
using ProductStridedBatchedFn = decltype(&::cublasSgemmStridedBatched);
using ProductGenvFn = decltype(&::cublasSgemv_v2);

ProductStridedBatchedFn ProductStridedBatched() {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<ProductStridedBatchedFn>(
      dlsym(handle, "cublasSgemmStridedBatched"));
}

ProductGenvFn ProductGenv() {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<ProductGenvFn>(dlsym(handle, "cublasSgemv_v2"));
}

// 产物里的观测钩子：本地路径实际启动过多少次内核。
using LaunchCountFn = uint64_t (*)(void);
LaunchCountFn ProductLaunchCount() {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<LaunchCountFn>(
      dlsym(handle, "opencuda_cublas_gemm_fp32_launch_count"));
}

// ── 官方那一份的裸函数指针（从改名副本里 dlsym）─────────────────────────────
using StridedBatchedFn = decltype(&::cublasSgemmStridedBatched);
using GenvFn = decltype(&::cublasSgemv_v2);
using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);
using GetStreamFn = decltype(&::cublasGetStream_v2);

StridedBatchedFn OfficialStridedBatched() {
  return OfficialSymbol<StridedBatchedFn>(kCublasSoname, "cublasSgemmStridedBatched");
}
GenvFn OfficialGenv() {
  return OfficialSymbol<GenvFn>(kCublasSoname, "cublasSgemv_v2");
}
CreateFn OfficialCreate() {
  return OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2");
}
DestroyFn OfficialDestroy() {
  return OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2");
}
GetStreamFn OfficialGetStream() {
  return OfficialSymbol<GetStreamFn>(kCublasSoname, "cublasGetStream_v2");
}

// 同步句柄当前所在的流（官方 GEMM 是异步的 → 读回前必须同步）。
void SyncHandleStream(cublasHandle_t handle) {
  const DriverApi& api = GetDriver();
  GetStreamFn get_stream = OfficialGetStream();
  cudaStream_t stream = nullptr;
  if (get_stream != nullptr && get_stream(handle, &stream) == CUBLAS_STATUS_SUCCESS) {
    api.stream_synchronize(reinterpret_cast<CUstream>(stream));
    return;
  }
  api.stream_synchronize(nullptr);
}

// ── 列主序的存储打包 / 解包 ────────────────────────────────────────────────
//
// ⚠️ **下标约定来自 gemm_reference.h 的 StoredIndex()**（COL → 列 * ld + 行），
//    那是从验收探针抄来的判据 —— 不在这里另写一份「看起来更自然」的公式。
//
// PackA / PackB 与 gemm_reference.h 的 BuildInputs **逐字同构**
// （BuildInputs 只能用「正好等于行数」的 ld；这里要支持带余量的 ld，
//  所以另写一份 —— 两者的一致性由 PackingMatchesReferenceBuildInputs 守着）。

// A 的存储缓冲（列主序，ld = lda）。
//   trans_a == false → A 存成 m×k，存储 (r,c) ← 逻辑 A(r,c)
//   trans_a == true  → A 存成 k×m，存储 (r,c) ← 逻辑 A(c,r)
std::vector<float> PackA(const std::vector<float>& log_a, int m, int k, bool trans_a,
                         int ld) {
  const int rows = trans_a ? k : m;
  const int cols = trans_a ? m : k;
  std::vector<float> storage(static_cast<size_t>(cols) * ld, 0.0f);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const float value = trans_a ? log_a[static_cast<size_t>(c) * k + r]
                                  : log_a[static_cast<size_t>(r) * k + c];
      storage[static_cast<size_t>(StoredIndex(CUBLASLT_ORDER_COL, ld, r, c))] = value;
    }
  }
  return storage;
}

// B 的存储缓冲（列主序，ld = ldb）。
//   trans_b == false → B 存成 k×n，存储 (r,c) ← 逻辑 B(r,c)
//   trans_b == true  → B 存成 n×k，存储 (r,c) ← 逻辑 B(c,r)
std::vector<float> PackB(const std::vector<float>& log_b, int n, int k, bool trans_b,
                         int ld) {
  const int rows = trans_b ? n : k;
  const int cols = trans_b ? k : n;
  std::vector<float> storage(static_cast<size_t>(cols) * ld, 0.0f);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const float value = trans_b ? log_b[static_cast<size_t>(c) * n + r]
                                  : log_b[static_cast<size_t>(r) * n + c];
      storage[static_cast<size_t>(StoredIndex(CUBLASLT_ORDER_COL, ld, r, c))] = value;
    }
  }
  return storage;
}

// C 的存储缓冲（列主序，ld = ldc）。logical 是**行优先**的 m×n。
std::vector<float> PackC(const std::vector<float>& logical, int m, int n, int ld) {
  std::vector<float> storage(static_cast<size_t>(n) * ld, 0.0f);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      storage[static_cast<size_t>(StoredIndex(CUBLASLT_ORDER_COL, ld, i, j))] =
          logical[static_cast<size_t>(i) * n + j];
    }
  }
  return storage;
}

// C 的存储缓冲 → **行优先**的 m×n。
std::vector<float> UnpackC(const std::vector<float>& storage, int m, int n, int ld) {
  std::vector<float> logical(static_cast<size_t>(m) * n, 0.0f);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      logical[static_cast<size_t>(i) * n + j] =
          storage[static_cast<size_t>(StoredIndex(CUBLASLT_ORDER_COL, ld, i, j))];
    }
  }
  return logical;
}

// 把一块矩阵写进「整批缓冲」的对应位置（偏移单位：**元素**）。
void ScatterMatrix(std::vector<float>* buffer, long long offset_elements,
                   const std::vector<float>& matrix) {
  for (size_t i = 0; i < matrix.size(); ++i) {
    (*buffer)[static_cast<size_t>(offset_elements) + i] = matrix[i];
  }
}

// ── 设备端的一块内存 ────────────────────────────────────────────────────────
struct DeviceBuffer {
  CUdeviceptr ptr = 0;
  size_t bytes = 0;
};

bool UploadToDevice(const std::vector<float>& host, DeviceBuffer* out) {
  const DriverApi& api = GetDriver();
  out->bytes = host.size() * sizeof(float);
  if (out->bytes == 0) {
    return true;
  }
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

bool DownloadFromDevice(const DeviceBuffer& buffer, std::vector<float>* out) {
  const DriverApi& api = GetDriver();
  out->assign(buffer.bytes / sizeof(float), 0.0f);
  if (buffer.bytes == 0) {
    return true;
  }
  return api.memcpy_dtoh_v2(out->data(), buffer.ptr, buffer.bytes) == CUDA_SUCCESS;
}

void FreeDevice(DeviceBuffer* buffer) {
  const DriverApi& api = GetDriver();
  if (buffer->ptr != 0) {
    api.mem_free_v2(buffer->ptr);
    buffer->ptr = 0;
  }
}

// 两个缓冲的最大绝对差（长度必须相同）。
double MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return 0.0;
  }
  double worst = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double diff = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (diff > worst) {
      worst = diff;
    }
  }
  return worst;
}

// 与官方的最大**相对**差（分母取官方的绝对值；官方为 0 时用 1 兜底）。
double MaxRelDiff(const std::vector<float>& ours, const std::vector<float>& official) {
  if (ours.size() != official.size()) {
    return 0.0;
  }
  double worst = 0.0;
  for (size_t i = 0; i < ours.size(); ++i) {
    const double ref = static_cast<double>(official[i]);
    const double diff = std::fabs(static_cast<double>(ours[i]) - ref);
    const double denom = std::fabs(ref) > 0.0 ? std::fabs(ref) : 1.0;
    const double rel = diff / denom;
    if (rel > worst) {
      worst = rel;
    }
  }
  return worst;
}

// 逐元素比对（容差 fp32 档位）。返回不合法的元素个数。
int CompareBuffers(const std::vector<float>& actual, const std::vector<float>& expected,
                   const Tolerance& tolerance, std::string* message, double* max_diff) {
  if (actual.size() != expected.size()) {
    *message = "长度不一致";
    return 1;
  }
  int bad = 0;
  double worst = 0.0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double got = actual[i];
    const double want = expected[i];
    if (std::isnan(got) || std::isnan(want)) {
      if (std::isnan(got) != std::isnan(want)) {
        if (bad == 0) {
          *message = "第 " + std::to_string(i) + " 个元素 NaN 不一致";
        }
        ++bad;
      }
      continue;
    }
    const double diff = std::fabs(got - want);
    if (diff > worst) {
      worst = diff;
    }
    const double limit = tolerance.atol + tolerance.rtol * std::fabs(want);
    if (diff > limit) {
      if (bad == 0) {
        *message = "第 " + std::to_string(i) + " 个元素超差：实际 " +
                   std::to_string(got) + "，期望 " + std::to_string(want);
      }
      ++bad;
    }
  }
  if (max_diff != nullptr) {
    *max_diff = worst;
  }
  return bad;
}

// ── 批量 GEMM 的用例配置 ────────────────────────────────────────────────────
struct BatchCase {
  int m = 64;
  int n = 48;
  int k = 32;
  int batch_count = 2;
  bool trans_a = false;
  bool trans_b = false;
  float alpha = 1.5f;
  float beta = 0.25f;
  int lda_extra = 0;   // lda = a_rows + lda_extra
  int ldb_extra = 0;
  int ldc_extra = 0;
  bool share_a = false;   // strideA = 0（多批共享同一块 A）
  bool share_b = false;   // strideB = 0
};

int BatchA_rows(const BatchCase& c) { return c.trans_a ? c.k : c.m; }
int BatchA_cols(const BatchCase& c) { return c.trans_a ? c.m : c.k; }
int BatchB_rows(const BatchCase& c) { return c.trans_b ? c.n : c.k; }
int BatchB_cols(const BatchCase& c) { return c.trans_b ? c.k : c.n; }

// 一个批量用例跑完之后的观察点。
struct BatchOutcome {
  bool ready = false;
  std::string skip_reason;
  cublasStatus_t official_rc = CUBLAS_STATUS_SUCCESS;
  cublasStatus_t our_rc = CUBLAS_STATUS_SUCCESS;
  uint64_t local_launches = 0;
  bool bitwise_equal = false;
  int bad_vs_reference = 0;
  double max_abs_diff = 0.0;              // 与主机 CPU 参考
  double max_abs_diff_vs_official = 0.0;  // 与官方
  double max_rel_diff_vs_official = 0.0;  // 与官方
  double sum_abs_diff_vs_official = 0.0;  // 聚合量（ADR-003 §4.2：只看逐元素会漏）
};

// 主流程：官方那份 vs 我们那份（批量 GEMM）。
bool RunBatchCase(const BatchCase& config, cublasHandle_t handle,
                  StridedBatchedFn official_fn, StridedBatchedFn our_fn,
                  LaunchCountFn launch_count, const Tolerance& tolerance,
                  BatchOutcome* out) {
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    out->skip_reason = "CUDA 驱动不可用";
    return false;
  }

  const int lda = BatchA_rows(config) + config.lda_extra;
  const int ldb = BatchB_rows(config) + config.ldb_extra;
  const int ldc = config.m + config.ldc_extra;
  const int a_cols = BatchA_cols(config);
  const int b_cols = BatchB_cols(config);

  // stride 的单位是**元素个数**（官方公开文档）。
  const long long stride_a =
      config.share_a ? 0 : static_cast<long long>(lda) * a_cols;
  const long long stride_b =
      config.share_b ? 0 : static_cast<long long>(ldb) * b_cols;
  const long long stride_c = static_cast<long long>(ldc) * config.n;

  // 整块缓冲的元素数：最后一个批次也要放得下。
  const size_t a_elems = config.share_a
                             ? static_cast<size_t>(a_cols) * lda
                             : static_cast<size_t>(config.batch_count - 1) * stride_a +
                                   static_cast<size_t>(a_cols) * lda;
  const size_t b_elems = config.share_b
                             ? static_cast<size_t>(b_cols) * ldb
                             : static_cast<size_t>(config.batch_count - 1) * stride_b +
                                   static_cast<size_t>(b_cols) * ldb;
  const size_t c_elems = static_cast<size_t>(config.batch_count - 1) * stride_c +
                         static_cast<size_t>(config.n) * ldc;

  std::vector<float> a_host(a_elems, 0.0f);
  std::vector<float> b_host(b_elems, 0.0f);
  std::vector<float> c_host(c_elems, 0.0f);

  // 逻辑矩阵（数据生成与下标约定都来自 gemm_reference.h）。
  const ProbeLayout lay = ResolveLayout(config.m, config.n, config.k,
                                         /*row_major=*/false, config.trans_a,
                                         config.trans_b);

  // ⚠️ **每一批的数据必须不同** —— 否则「stride 写错」这个 bug 根本测不出来
  //    （所有批次都算同一个矩阵，结果照样「对」）。
  //
  // ⚠️ 但 **stride == 0 时所有批次共享同一块矩阵** → 那一批的数据必须**相同**
  //    （否则参考值与实际输入对不上）。
  std::vector<std::vector<float>> log_a_per_batch;
  std::vector<std::vector<float>> log_b_per_batch;
  std::vector<std::vector<float>> c_logical_per_batch;
  for (int i = 0; i < config.batch_count; ++i) {
    const int seed_a = config.share_a ? 1 : (i + 1);
    const int seed_b = config.share_b ? 1 : (i + 1);
    std::vector<float> log_a(static_cast<size_t>(config.m) * config.k, 0.0f);
    for (size_t j = 0; j < log_a.size(); ++j) {
      log_a[j] = Element(static_cast<int>(j) + 1000 * seed_a);
    }
    std::vector<float> log_b(static_cast<size_t>(config.k) * config.n, 0.0f);
    for (size_t j = 0; j < log_b.size(); ++j) {
      log_b[j] = Element(static_cast<int>(j) + 2000 * seed_b);
    }
    std::vector<float> c_logical(static_cast<size_t>(config.m) * config.n, 0.0f);
    for (size_t j = 0; j < c_logical.size(); ++j) {
      c_logical[j] = Element(static_cast<int>(j) + 3000 * (i + 1));
    }

    // 打包进整块缓冲的对应位置。
    // ⚠️ **设备指针偏移按【字节】算** —— CUdeviceptr 是字节地址（SA-0020 踩过）。
    //    这里算的是**主机**缓冲的元素偏移，设备侧在调用时再加字节偏移。
    ScatterMatrix(&a_host, config.share_a ? 0 : i * stride_a,
                  PackA(log_a, config.m, config.k, config.trans_a, lda));
    ScatterMatrix(&b_host, config.share_b ? 0 : i * stride_b,
                  PackB(log_b, config.n, config.k, config.trans_b, ldb));
    ScatterMatrix(&c_host, i * stride_c, PackC(c_logical, config.m, config.n, ldc));

    log_a_per_batch.push_back(log_a);
    log_b_per_batch.push_back(log_b);
    c_logical_per_batch.push_back(c_logical);
  }

  DeviceBuffer d_a;
  DeviceBuffer d_b;
  DeviceBuffer d_c_official;
  DeviceBuffer d_c_ours;
  if (!UploadToDevice(a_host, &d_a) || !UploadToDevice(b_host, &d_b) ||
      !UploadToDevice(c_host, &d_c_official) || !UploadToDevice(c_host, &d_c_ours)) {
    FreeDevice(&d_a);
    FreeDevice(&d_b);
    FreeDevice(&d_c_official);
    FreeDevice(&d_c_ours);
    out->skip_reason = "cuMemAlloc_v2 / cuMemcpyHtoD_v2 失败";
    return false;
  }

  const cublasOperation_t op_a = config.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_b = config.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;

  // 先跑官方那份。
  out->official_rc = official_fn(handle, op_a, op_b, config.m, config.n, config.k,
                                 &config.alpha, reinterpret_cast<const float*>(d_a.ptr),
                                 lda, stride_a, reinterpret_cast<const float*>(d_b.ptr),
                                 ldb, stride_b, &config.beta,
                                 reinterpret_cast<float*>(d_c_official.ptr), ldc, stride_c,
                                 config.batch_count);
  SyncHandleStream(handle);

  // 再跑我们那份。
  const uint64_t before = launch_count();
  out->our_rc = our_fn(handle, op_a, op_b, config.m, config.n, config.k, &config.alpha,
                        reinterpret_cast<const float*>(d_a.ptr), lda, stride_a,
                        reinterpret_cast<const float*>(d_b.ptr), ldb, stride_b,
                        &config.beta, reinterpret_cast<float*>(d_c_ours.ptr), ldc,
                        stride_c, config.batch_count);
  const uint64_t after = launch_count();
  SyncHandleStream(handle);
  out->local_launches = after - before;

  std::vector<float> official_back;
  std::vector<float> our_back;
  const bool official_read = DownloadFromDevice(d_c_official, &official_back);
  const bool our_read = DownloadFromDevice(d_c_ours, &our_back);

  if (official_read && our_read) {
    out->bitwise_equal =
        official_back.size() == our_back.size() &&
        std::memcmp(official_back.data(), our_back.data(),
                    official_back.size() * sizeof(float)) == 0;
    out->max_abs_diff_vs_official = MaxAbsDiff(our_back, official_back);
    out->max_rel_diff_vs_official = MaxRelDiff(our_back, official_back);

    // 聚合量（ADR-003 §4.2：只比逐元素会放过「每个元素都差一点」的误差）。
    double sum_official = 0.0;
    double sum_ours = 0.0;
    for (size_t i = 0; i < official_back.size(); ++i) {
      sum_official += static_cast<double>(official_back[i]);
      sum_ours += static_cast<double>(our_back[i]);
    }
    out->sum_abs_diff_vs_official = std::fabs(sum_ours - sum_official);

    // 与**主机 CPU 参考**比（容差来自 tests/differential/tolerance.json）。
    double worst = 0.0;
    int bad = 0;
    for (int i = 0; i < config.batch_count; ++i) {
      const std::vector<float> c_raw_unpadded =
          PackC(c_logical_per_batch[i], config.m, config.n, config.m);
      std::vector<float> expected;
      ReferenceGemm(lay, config.m, config.n, config.k, log_a_per_batch[i],
                    log_b_per_batch[i], config.alpha, config.beta,
                    config.beta != 0.0f ? &c_raw_unpadded : nullptr, &expected);
      const std::vector<float> expected_logical =
          UnpackC(expected, config.m, config.n, lay.d_ld);

      // 取回第 i 批的输出（设备缓冲里按 stride_c 切）。
      const size_t offset = static_cast<size_t>(i) * stride_c;
      const std::vector<float> batch_storage(our_back.begin() + offset,
                                             our_back.begin() + offset +
                                                 static_cast<size_t>(config.n) * ldc);
      const std::vector<float> our_logical =
          UnpackC(batch_storage, config.m, config.n, ldc);

      std::string message;
      double diff = 0.0;
      bad += CompareBuffers(our_logical, expected_logical, tolerance, &message, &diff);
      if (diff > worst) {
        worst = diff;
      }
    }
    out->bad_vs_reference = bad;
    out->max_abs_diff = worst;
  }

  FreeDevice(&d_a);
  FreeDevice(&d_b);
  FreeDevice(&d_c_official);
  FreeDevice(&d_c_ours);
  out->ready = true;
  return true;
}

// 断言一个「本地路径」的批量用例。
//
// 返回 false → 前置条件不满足（调用方应当 SKIP_TEST 并给出 reason）。
bool ExpectLocalBatchCase(const BatchCase& config, cublasHandle_t handle,
                           StridedBatchedFn official_fn, StridedBatchedFn our_fn,
                           LaunchCountFn launch_count, const Tolerance& tolerance,
                           const char* label, std::string* skip_reason) {
  BatchOutcome outcome;
  if (!RunBatchCase(config, handle, official_fn, our_fn, launch_count, tolerance,
                    &outcome)) {
    *skip_reason = outcome.skip_reason;
    return false;
  }
  if (outcome.official_rc != CUBLAS_STATUS_SUCCESS) {
    *skip_reason = std::string("官方那份返回了错误码 ") +
                   std::to_string(static_cast<int>(outcome.official_rc)) + "（跳过比对）";
    return false;
  }
  // 走的是本地路径：**每批一次内核启动**。
  EXPECT_EQ(outcome.local_launches, static_cast<uint64_t>(config.batch_count));
  EXPECT_EQ(static_cast<int>(outcome.our_rc), static_cast<int>(outcome.official_rc));
  // 与主机 CPU 参考的偏差必须落在 fp32 档位内。
  //
  // ⚠️ **不把「逐位一致」当验收标准**（AGENTS.md §7.3「禁止把 bitwise 一致当作
  //    目标或验收标准」）→ 判定用容差档位；逐位与否**记录**下来
  //    （实测：本机上本组全部用例与官方**逐位一致** —— 是很强的证据，
  //     但换一台机器 / 换驱动后官方可能换归约结构 → 不写成硬断言）。
  EXPECT_EQ(outcome.bad_vs_reference, 0);
  if (outcome.bitwise_equal) {
    std::fprintf(stderr, "    [batch] %s：与官方**逐位一致**\n", label);
  } else {
    std::fprintf(stderr,
                 "    [batch] %s：与官方**不是逐位一致**（max|差| = %g，max 相对差 = %g，"
                 "聚合量差 = %g）\n",
                 label, outcome.max_abs_diff_vs_official, outcome.max_rel_diff_vs_official,
                 outcome.sum_abs_diff_vs_official);
  }
  return true;
}

// ── GEMV 的用例配置 ─────────────────────────────────────────────────────────
struct GenvCase {
  int m = 64;
  int n = 48;
  bool trans = false;
  float alpha = 1.25f;
  float beta = 0.5f;
  int lda_extra = 0;
  int incx = 1;
  int incy = 1;
};

// A 在两种 trans 下都是 m×n → 存储矩阵的行数恒为 m，lda ≥ m。
int GenvA_rows(const GenvCase& c) { return c.m; }

// x / y 的长度（**trans == T 时互换** —— 官方实测）。
int GenvXLength(const GenvCase& c) { return c.trans ? c.m : c.n; }
int GenvYLength(const GenvCase& c) { return c.trans ? c.n : c.m; }

// 一个 GEMV 用例跑完之后的观察点。
struct GenvOutcome {
  bool ready = false;
  std::string skip_reason;
  cublasStatus_t official_rc = CUBLAS_STATUS_SUCCESS;
  cublasStatus_t our_rc = CUBLAS_STATUS_SUCCESS;
  uint64_t local_launches = 0;
  bool bitwise_equal = false;
  int bad_vs_reference = 0;
  double max_abs_diff = 0.0;
  double max_abs_diff_vs_official = 0.0;
  double max_rel_diff_vs_official = 0.0;
};

// 主流程：官方那份 vs 我们那份（GEMV）。
bool RunGenvCase(const GenvCase& config, cublasHandle_t handle, GenvFn official_fn,
                 GenvFn our_fn, LaunchCountFn launch_count, const Tolerance& tolerance,
                 GenvOutcome* out) {
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    out->skip_reason = "CUDA 驱动不可用";
    return false;
  }

  const int lda = GenvA_rows(config) + config.lda_extra;
  const int x_len = GenvXLength(config);
  const int y_len = GenvYLength(config);

  // 逻辑 A（m×n，两种 trans 都一样）。
  std::vector<float> log_a(static_cast<size_t>(config.m) * config.n, 0.0f);
  for (size_t i = 0; i < log_a.size(); ++i) {
    log_a[i] = Element(static_cast<int>(i) + 11);
  }
  // 逻辑 op(A)：trans == N 时就是 A；trans == T 时是 Aᵀ（n×m）。
  std::vector<float> log_op_a(static_cast<size_t>(config.m) * config.n, 0.0f);
  if (config.trans) {
    for (int i = 0; i < config.m; ++i) {
      for (int j = 0; j < config.n; ++j) {
        log_op_a[static_cast<size_t>(j) * config.m + i] = log_a[static_cast<size_t>(i) * config.n + j];
      }
    }
  } else {
    log_op_a = log_a;
  }
  // 存储矩阵：A 是 m×n 的列主序矩阵（lda ≥ m）。
  //
  // ⚠️ PackA 的契约：「log_a 是逻辑 m×k；trans_a == false → 存成 m×k，
  //    trans_a == true → 存成 k×m」。
  //    这里 trans == T 时要让 GEMM 侧的 trans_a = true（存成 k×m = m×n）✓。
  const std::vector<float> a_storage =
      PackA(log_op_a, config.trans ? config.n : config.m,
            config.trans ? config.m : config.n, config.trans, lda);

  std::vector<float> x_logical(static_cast<size_t>(x_len), 0.0f);
  for (size_t i = 0; i < x_logical.size(); ++i) {
    x_logical[i] = Element(static_cast<int>(i) + 77);
  }
  std::vector<float> y_logical(static_cast<size_t>(y_len), 0.0f);
  for (size_t i = 0; i < y_logical.size(); ++i) {
    y_logical[i] = Element(static_cast<int>(i) + 99);
  }

  // 设备侧：x / y 是**带步长**的向量（incx / incy）。
  const size_t x_elems = static_cast<size_t>(x_len - 1) * config.incx + 1;
  const size_t y_elems = static_cast<size_t>(y_len - 1) * config.incy + 1;
  std::vector<float> x_device(x_elems, 0.0f);
  for (int i = 0; i < x_len; ++i) {
    x_device[static_cast<size_t>(i) * config.incx] = x_logical[i];
  }
  std::vector<float> y_device(y_elems, 0.0f);
  for (int i = 0; i < y_len; ++i) {
    y_device[static_cast<size_t>(i) * config.incy] = y_logical[i];
  }

  DeviceBuffer d_a;
  DeviceBuffer d_x;
  DeviceBuffer d_y_official;
  DeviceBuffer d_y_ours;
  if (!UploadToDevice(a_storage, &d_a) || !UploadToDevice(x_device, &d_x) ||
      !UploadToDevice(y_device, &d_y_official) || !UploadToDevice(y_device, &d_y_ours)) {
    FreeDevice(&d_a);
    FreeDevice(&d_x);
    FreeDevice(&d_y_official);
    FreeDevice(&d_y_ours);
    out->skip_reason = "cuMemAlloc_v2 / cuMemcpyHtoD_v2 失败";
    return false;
  }

  const cublasOperation_t op = config.trans ? CUBLAS_OP_T : CUBLAS_OP_N;

  out->official_rc = official_fn(handle, op, config.m, config.n, &config.alpha,
                                 reinterpret_cast<const float*>(d_a.ptr), lda,
                                 reinterpret_cast<const float*>(d_x.ptr), config.incx,
                                 &config.beta, reinterpret_cast<float*>(d_y_official.ptr),
                                 config.incy);
  SyncHandleStream(handle);

  const uint64_t before = launch_count();
  out->our_rc = our_fn(handle, op, config.m, config.n, &config.alpha,
                       reinterpret_cast<const float*>(d_a.ptr), lda,
                       reinterpret_cast<const float*>(d_x.ptr), config.incx,
                       &config.beta, reinterpret_cast<float*>(d_y_ours.ptr),
                       config.incy);
  const uint64_t after = launch_count();
  SyncHandleStream(handle);
  out->local_launches = after - before;

  std::vector<float> official_back;
  std::vector<float> our_back;
  const bool official_read = DownloadFromDevice(d_y_official, &official_back);
  const bool our_read = DownloadFromDevice(d_y_ours, &our_back);
  if (official_read && our_read) {
    // 只取「步长为 1 的那一段」做比对（incx / incy > 1 时 y 的有效元素是离散的）。
    std::vector<float> official_y(static_cast<size_t>(y_len), 0.0f);
    std::vector<float> our_y(static_cast<size_t>(y_len), 0.0f);
    for (int i = 0; i < y_len; ++i) {
      official_y[i] = official_back[static_cast<size_t>(i) * config.incy];
      our_y[i] = our_back[static_cast<size_t>(i) * config.incy];
    }
    out->bitwise_equal = std::memcmp(official_y.data(), our_y.data(),
                                     official_y.size() * sizeof(float)) == 0;
    out->max_abs_diff_vs_official = MaxAbsDiff(our_y, official_y);
    out->max_rel_diff_vs_official = MaxRelDiff(our_y, official_y);

    // 与**主机 CPU 参考**比（容差来自 tests/differential/tolerance.json）。
    // GEMV 当成「n = 1 的 GEMM」：C / D 是 m_gemm×1 的列主序向量 → ld = 1。
    const int m_gemm = config.trans ? config.n : config.m;
    const int k_gemm = config.trans ? config.m : config.n;
    ProbeLayout lay = ResolveLayout(m_gemm, 1, k_gemm, /*row_major=*/false,
                                     config.trans, false);
    lay.c_ld = 1;
    lay.d_ld = 1;
    std::vector<float> expected;
    ReferenceGemm(lay, m_gemm, 1, k_gemm, log_op_a, x_logical, config.alpha, config.beta,
                  config.beta != 0.0f ? &y_logical : nullptr, &expected);
    std::string message;
    out->bad_vs_reference = CompareBuffers(our_y, expected, tolerance, &message,
                                           &out->max_abs_diff);
  }

  FreeDevice(&d_a);
  FreeDevice(&d_x);
  FreeDevice(&d_y_official);
  FreeDevice(&d_y_ours);
  out->ready = true;
  return true;
}

// 断言一个「本地路径」的 GEMV 用例。
bool ExpectLocalGenvCase(const GenvCase& config, cublasHandle_t handle, GenvFn official_fn,
                          GenvFn our_fn, LaunchCountFn launch_count,
                          const Tolerance& tolerance, const char* label,
                          std::string* skip_reason) {
  GenvOutcome outcome;
  if (!RunGenvCase(config, handle, official_fn, our_fn, launch_count, tolerance,
                   &outcome)) {
    *skip_reason = outcome.skip_reason;
    return false;
  }
  if (outcome.official_rc != CUBLAS_STATUS_SUCCESS) {
    *skip_reason = std::string("官方那份返回了错误码 ") +
                   std::to_string(static_cast<int>(outcome.official_rc)) + "（跳过比对）";
    return false;
  }
  // 走的是本地路径（内核启动次数 +1）。
  EXPECT_EQ(outcome.local_launches, static_cast<uint64_t>(1));
  EXPECT_EQ(static_cast<int>(outcome.our_rc), static_cast<int>(outcome.official_rc));
  // ⚠️ 判定用容差档位，不把「逐位一致」当验收标准（AGENTS.md §7.3）。
  EXPECT_EQ(outcome.bad_vs_reference, 0);
  if (outcome.bitwise_equal) {
    std::fprintf(stderr, "    [gemv] %s：与官方**逐位一致**\n", label);
  } else {
    std::fprintf(stderr,
                 "    [gemv] %s：与官方**不是逐位一致**（max|差| = %g，max 相对差 = %g）\n",
                 label, outcome.max_abs_diff_vs_official, outcome.max_rel_diff_vs_official);
  }
  return true;
}

// ── 共用的前置条件 ──────────────────────────────────────────────────────────
cublasHandle_t PrepareCommon(std::string* reason) {
  if (ProductHandle() == nullptr) {
    *reason = "找不到（或 dlopen 失败）本项目的产物 libcublas.so.13";
    return nullptr;
  }
  if (ProductStridedBatched() == nullptr || ProductGenv() == nullptr ||
      ProductLaunchCount() == nullptr) {
    *reason = "产物里没有 cublasSgemmStridedBatched / cublasSgemv_v2 / "
              "opencuda_cublas_gemm_fp32_launch_count";
    return nullptr;
  }
  CreateFn official_create = OfficialCreate();
  if (OfficialStridedBatched() == nullptr || OfficialGenv() == nullptr ||
      official_create == nullptr || OfficialDestroy() == nullptr) {
    *reason = "cuBLAS 的改名副本未准备（或符号缺失）";
    return nullptr;
  }
  if (!EnsureCurrentContext()) {
    *reason = "建不出 CUDA 上下文（当前环境没有可用 GPU？）";
    return nullptr;
  }
  cublasHandle_t handle = nullptr;
  if (official_create(&handle) != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
    *reason = "cublasCreate_v2 失败";
    return nullptr;
  }
  return handle;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 批量 GEMM：本地路径
// ════════════════════════════════════════════════════════════════════════════

// batchCount = 1 / 2 / 5。
TEST(CublasSgemmStridedBatched, BatchCountsMatchOfficial) {
  Tolerance tolerance;
  if (!LoadFp32Tolerance(&tolerance)) {
    SKIP_TEST(std::string("读不到 tests/differential/tolerance.json 的 fp32 档位") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) {
    SKIP_TEST(reason);
  }
  StridedBatchedFn official_fn = OfficialStridedBatched();
  StridedBatchedFn our_fn = ProductStridedBatched();
  LaunchCountFn launch_count = ProductLaunchCount();

  const int counts[] = {1, 2, 5};
  for (int count : counts) {
    BatchCase config;
    config.m = 64;
    config.n = 48;
    config.k = 32;
    config.batch_count = count;
    config.alpha = 1.5f;
    config.beta = 0.25f;
    if (!ExpectLocalBatchCase(config, handle, official_fn, our_fn, launch_count, tolerance,
                              "batch count", &reason)) {
      OfficialDestroy()(handle);
      SKIP_TEST(reason);
    }
  }
  OfficialDestroy()(handle);
}

// transa × transb 的四种组合。
TEST(CublasSgemmStridedBatched, AllTransposeCombinationsMatchOfficial) {
  Tolerance tolerance;
  if (!LoadFp32Tolerance(&tolerance)) {
    SKIP_TEST(std::string("读不到 tests/differential/tolerance.json 的 fp32 档位") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) {
    SKIP_TEST(reason);
  }
  StridedBatchedFn official_fn = OfficialStridedBatched();
  StridedBatchedFn our_fn = ProductStridedBatched();
  LaunchCountFn launch_count = ProductLaunchCount();

  for (int combo = 0; combo < 4; ++combo) {
    BatchCase config;
    config.m = 48;
    config.n = 40;
    config.k = 24;
    config.batch_count = 3;
    config.trans_a = (combo & 1) != 0;
    config.trans_b = (combo & 2) != 0;
    config.alpha = 1.25f;
    config.beta = 0.125f;
    if (!ExpectLocalBatchCase(config, handle, official_fn, our_fn, launch_count, tolerance,
                              "transpose combo", &reason)) {
      OfficialDestroy()(handle);
      SKIP_TEST(reason);
    }
  }
  OfficialDestroy()(handle);
}

// stride = 0（多批共享同一块 A / B）。
TEST(CublasSgemmStridedBatched, SharedStrideZeroMatchesOfficial) {
  Tolerance tolerance;
  if (!LoadFp32Tolerance(&tolerance)) {
    SKIP_TEST(std::string("读不到 tests/differential/tolerance.json 的 fp32 档位") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) {
    SKIP_TEST(reason);
  }
  StridedBatchedFn official_fn = OfficialStridedBatched();
  StridedBatchedFn our_fn = ProductStridedBatched();
  LaunchCountFn launch_count = ProductLaunchCount();

  const bool share_flags[][2] = {{true, false}, {false, true}, {true, true}};
  for (const auto& flags : share_flags) {
    BatchCase config;
    config.m = 40;
    config.n = 24;
    config.k = 16;
    config.batch_count = 4;
    config.share_a = flags[0];
    config.share_b = flags[1];
    config.alpha = 1.0f;
    config.beta = 0.25f;
    if (!ExpectLocalBatchCase(config, handle, official_fn, our_fn, launch_count, tolerance,
                              "shared stride", &reason)) {
      OfficialDestroy()(handle);
      SKIP_TEST(reason);
    }
  }
  OfficialDestroy()(handle);
}

// 列主序下的**非对齐 ld**（lda / ldb / ldc 都比行数大）。
TEST(CublasSgemmStridedBatched, NonAlignedLeadingDimensionsMatchOfficial) {
  Tolerance tolerance;
  if (!LoadFp32Tolerance(&tolerance)) {
    SKIP_TEST(std::string("读不到 tests/differential/tolerance.json 的 fp32 档位") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) {
    SKIP_TEST(reason);
  }
  StridedBatchedFn official_fn = OfficialStridedBatched();
  StridedBatchedFn our_fn = ProductStridedBatched();
  LaunchCountFn launch_count = ProductLaunchCount();

  for (int combo = 0; combo < 4; ++combo) {
    BatchCase config;
    config.m = 40;
    config.n = 24;
    config.k = 16;
    config.batch_count = 2;
    config.trans_a = (combo & 1) != 0;
    config.trans_b = (combo & 2) != 0;
    config.lda_extra = 3;
    config.ldb_extra = 5;
    config.ldc_extra = 7;
    config.alpha = 1.0f;
    config.beta = 0.25f;
    if (!ExpectLocalBatchCase(config, handle, official_fn, our_fn, launch_count, tolerance,
                              "non-aligned ld", &reason)) {
      OfficialDestroy()(handle);
      SKIP_TEST(reason);
    }
  }
  OfficialDestroy()(handle);
}

// beta == 0（BLAS 约定：**不读 C**）。
TEST(CublasSgemmStridedBatched, BetaZeroMatchesOfficial) {
  Tolerance tolerance;
  if (!LoadFp32Tolerance(&tolerance)) {
    SKIP_TEST(std::string("读不到 tests/differential/tolerance.json 的 fp32 档位") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) {
    SKIP_TEST(reason);
  }
  StridedBatchedFn official_fn = OfficialStridedBatched();
  StridedBatchedFn our_fn = ProductStridedBatched();
  LaunchCountFn launch_count = ProductLaunchCount();

  BatchCase config;
  config.m = 33;
  config.n = 17;
  config.k = 65;
  config.batch_count = 2;
  config.alpha = 1.0f;
  config.beta = 0.0f;
  if (!ExpectLocalBatchCase(config, handle, official_fn, our_fn, launch_count, tolerance,
                            "beta == 0", &reason)) {
    OfficialDestroy()(handle);
    SKIP_TEST(reason);
  }
  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 批量 GEMM：转发路径
// ════════════════════════════════════════════════════════════════════════════

// NULL handle → 官方返回 NOT_INITIALIZED（实测不崩）→ 我们必须转发。
TEST(CublasSgemmStridedBatched, NullHandleIsForwardedToOfficial) {
  if (ProductHandle() == nullptr) {
    SKIP_TEST("找不到（或 dlopen 失败）本项目的产物 libcublas.so.13");
  }
  StridedBatchedFn our_fn = ProductStridedBatched();
  StridedBatchedFn official_fn = OfficialStridedBatched();
  LaunchCountFn launch_count = ProductLaunchCount();
  if (our_fn == nullptr || official_fn == nullptr || launch_count == nullptr) {
    SKIP_TEST("产物或改名副本里缺少必需的符号");
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const uint64_t before = launch_count();
  const cublasStatus_t official_rc =
      official_fn(nullptr, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &alpha, nullptr, 4, 0,
                  nullptr, 4, 0, &beta, nullptr, 4, 0, 2);
  const cublasStatus_t our_rc = our_fn(nullptr, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &alpha,
                                      nullptr, 4, 0, nullptr, 4, 0, &beta, nullptr, 4, 0, 2);
  const uint64_t after = launch_count();

  EXPECT_EQ(after - before, static_cast<uint64_t>(0));
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));
}

// 矩阵指针为空 → 官方返回 INVALID_VALUE（实测不崩）→ 我们必须转发。
TEST(CublasSgemmStridedBatched, NullMatricesAreForwardedToOfficial) {
  if (ProductHandle() == nullptr) {
    SKIP_TEST("找不到（或 dlopen 失败）本项目的产物 libcublas.so.13");
  }
  StridedBatchedFn our_fn = ProductStridedBatched();
  StridedBatchedFn official_fn = OfficialStridedBatched();
  LaunchCountFn launch_count = ProductLaunchCount();
  CreateFn official_create = OfficialCreate();
  if (our_fn == nullptr || official_fn == nullptr || launch_count == nullptr ||
      official_create == nullptr) {
    SKIP_TEST("产物或改名副本里缺少必需的符号");
  }
  cublasHandle_t handle = nullptr;
  if (official_create(&handle) != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
    SKIP_TEST("cublasCreate_v2 失败");
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const uint64_t before = launch_count();
  const cublasStatus_t official_rc =
      official_fn(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &alpha, nullptr, 4, 0,
                  nullptr, 4, 0, &beta, nullptr, 4, 0, 2);
  const cublasStatus_t our_rc = our_fn(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &alpha,
                                        nullptr, 4, 0, nullptr, 4, 0, &beta, nullptr, 4, 0, 2);
  const uint64_t after = launch_count();

  EXPECT_EQ(after - before, static_cast<uint64_t>(0));
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));

  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 3. GEMV：本地路径
// ════════════════════════════════════════════════════════════════════════════

// trans = N 与 trans = T。
TEST(CublasSgemv, TransNotAndTransMatchOfficial) {
  Tolerance tolerance;
  if (!LoadFp32Tolerance(&tolerance)) {
    SKIP_TEST(std::string("读不到 tests/differential/tolerance.json 的 fp32 档位") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) {
    SKIP_TEST(reason);
  }
  GenvFn official_fn = OfficialGenv();
  GenvFn our_fn = ProductGenv();
  LaunchCountFn launch_count = ProductLaunchCount();

  for (int combo = 0; combo < 2; ++combo) {
    GenvCase config;
    config.m = 64;
    config.n = 48;
    config.trans = combo != 0;
    config.alpha = 1.25f;
    config.beta = 0.5f;
    if (!ExpectLocalGenvCase(config, handle, official_fn, our_fn, launch_count, tolerance,
                             "trans N/T", &reason)) {
      OfficialDestroy()(handle);
      SKIP_TEST(reason);
    }
  }
  OfficialDestroy()(handle);
}

// 列主序下的**非对齐 ld**。
TEST(CublasSgemv, NonAlignedLeadingDimensionMatchesOfficial) {
  Tolerance tolerance;
  if (!LoadFp32Tolerance(&tolerance)) {
    SKIP_TEST(std::string("读不到 tests/differential/tolerance.json 的 fp32 档位") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) {
    SKIP_TEST(reason);
  }
  GenvFn official_fn = OfficialGenv();
  GenvFn our_fn = ProductGenv();
  LaunchCountFn launch_count = ProductLaunchCount();

  for (int combo = 0; combo < 2; ++combo) {
    GenvCase config;
    config.m = 40;
    config.n = 24;
    config.trans = combo != 0;
    config.lda_extra = 7;
    config.alpha = 1.0f;
    config.beta = 0.25f;
    if (!ExpectLocalGenvCase(config, handle, official_fn, our_fn, launch_count, tolerance,
                             "non-aligned ld", &reason)) {
      OfficialDestroy()(handle);
      SKIP_TEST(reason);
    }
  }
  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 4. GEMV：转发路径
// ════════════════════════════════════════════════════════════════════════════

// incx / incy ≠ 1 → **必须转发**（带步长的向量要另一个内核，不能硬凑）。
TEST(CublasSgemv, NonUnitIncrementIsForwardedToOfficial) {
  Tolerance tolerance;
  if (!LoadFp32Tolerance(&tolerance)) {
    SKIP_TEST(std::string("读不到 tests/differential/tolerance.json 的 fp32 档位") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  std::string reason;
  cublasHandle_t handle = PrepareCommon(&reason);
  if (handle == nullptr) {
    SKIP_TEST(reason);
  }
  GenvFn official_fn = OfficialGenv();
  GenvFn our_fn = ProductGenv();
  LaunchCountFn launch_count = ProductLaunchCount();

  GenvCase config;
  config.m = 64;
  config.n = 48;
  config.incx = 2;
  config.incy = 3;
  config.alpha = 1.25f;
  config.beta = 0.5f;

  GenvOutcome outcome;
  if (!RunGenvCase(config, handle, official_fn, our_fn, launch_count, tolerance,
                   &outcome)) {
    OfficialDestroy()(handle);
    SKIP_TEST(outcome.skip_reason);
  }
  if (outcome.official_rc != CUBLAS_STATUS_SUCCESS) {
    OfficialDestroy()(handle);
    SKIP_TEST(std::string("官方那份返回了错误码 ") +
              std::to_string(static_cast<int>(outcome.official_rc)));
  }
  // 转发路径**不会**启动我们的内核。
  EXPECT_EQ(outcome.local_launches, static_cast<uint64_t>(0));
  EXPECT_EQ(static_cast<int>(outcome.our_rc), static_cast<int>(outcome.official_rc));
  // 转发到的是同一份官方实现 → 结果必须**逐位一致**。
  EXPECT_TRUE(outcome.bitwise_equal);
  OfficialDestroy()(handle);
}

// NULL handle → 官方返回 NOT_INITIALIZED（实测不崩）→ 我们必须转发。
TEST(CublasSgemv, NullHandleIsForwardedToOfficial) {
  if (ProductHandle() == nullptr) {
    SKIP_TEST("找不到（或 dlopen 失败）本项目的产物 libcublas.so.13");
  }
  GenvFn our_fn = ProductGenv();
  GenvFn official_fn = OfficialGenv();
  LaunchCountFn launch_count = ProductLaunchCount();
  if (our_fn == nullptr || official_fn == nullptr || launch_count == nullptr) {
    SKIP_TEST("产物或改名副本里缺少必需的符号");
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const uint64_t before = launch_count();
  const cublasStatus_t official_rc = official_fn(nullptr, CUBLAS_OP_N, 4, 4, &alpha, nullptr,
                                                 4, nullptr, 1, &beta, nullptr, 1);
  const cublasStatus_t our_rc =
      our_fn(nullptr, CUBLAS_OP_N, 4, 4, &alpha, nullptr, 4, nullptr, 1, &beta, nullptr, 1);
  const uint64_t after = launch_count();

  EXPECT_EQ(after - before, static_cast<uint64_t>(0));
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));
}

// ════════════════════════════════════════════════════════════════════════════
// 5. 与「验收判据」的一致性：我们的打包必须与 gemm_reference.h 完全一致
// ════════════════════════════════════════════════════════════════════════════

// 本文件自己写的 PackA / PackB 是为了支持「带余量的 ld」与「逐批不同的数据」。
// 它们必须与 gemm_reference.h 的 BuildInputs（= 验收探针的 build_inputs）
// **逐字一致** —— 否则单测的下标约定就会与差分判据漂移。
TEST(CublasSgemmStridedBatched, PackingMatchesReferenceBuildInputs) {
  for (int combo = 0; combo < 4; ++combo) {
    const bool trans_a = (combo & 1) != 0;
    const bool trans_b = (combo & 2) != 0;
    const int m = 17;
    const int n = 33;
    const int k = 65;
    const ProbeLayout lay = ResolveLayout(m, n, k, /*row_major=*/false, trans_a, trans_b);
    std::vector<float> a_raw;
    std::vector<float> b_raw;
    std::vector<float> log_a;
    std::vector<float> log_b;
    BuildInputs(lay, m, n, k, &a_raw, &b_raw, &log_a, &log_b);

    const std::vector<float> packed_a = PackA(log_a, m, k, trans_a, lay.a_ld);
    const std::vector<float> packed_b = PackB(log_b, n, k, trans_b, lay.b_ld);
    EXPECT_EQ(packed_a.size(), a_raw.size());
    EXPECT_EQ(packed_b.size(), b_raw.size());
    if (packed_a.size() == a_raw.size()) {
      EXPECT_TRUE(std::memcmp(packed_a.data(), a_raw.data(),
                              a_raw.size() * sizeof(float)) == 0);
    }
    if (packed_b.size() == b_raw.size()) {
      EXPECT_TRUE(std::memcmp(packed_b.data(), b_raw.data(),
                              b_raw.size() * sizeof(float)) == 0);
    }
  }
}
