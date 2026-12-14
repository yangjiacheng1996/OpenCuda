// OpenCuda · 单元测试 · 经典 GEMM 入口（cublasSgemm_v2）的**入口行为**
//
// 任务：T-m2-classic-gemm · SA-0020
//
// ── 这个文件测什么 ──────────────────────────────────────────────────────────
//
// M2 把 cublasSgemm_v2 从「纯转发」改成「自研内核优先，不支持则转发」。
// 本文件验证**入口的分派行为**：
//
//   1. **支持的配置**（fp32 · 列主序 · pointer mode = HOST · ld 够用）
//      → 走**本地路径**（自研内核），数值与官方**逐位一致**；
//   2. **不支持的配置** → **原样转发**给官方，返回值与数值都与官方一致。
//
// ── 经典 API 与 cuBLASLt 的最大差别：**列主序** ──────────────────────────────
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
// ── 怎么证明「走的是本地路径」而不是「走的是转发路径」────────────────────────
//
// ⚠️ **光看结果区分不了**：本地路径必须与官方一致才有意义 → 返回值与数值
//    都一样。所以本文件用产物导出的观测钩子
//    `opencuda_cublas_gemm_fp32_launch_count()`（src/libcudart/cublas/
//    cublas_gemm_probe.cc）—— 它统计「本地路径实际启动过多少次内核」。
//    本地路径 +1；转发路径**不变**。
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
// ⚠️ **不要**写「A / B / C 指向非法设备地址」的用例 —— 官方会段错误，
//    进程挂掉后面全跑不了。本文件只写官方**实测安全**的退化输入：
//    NULL handle（官方返回 NOT_INITIALIZED）与 NULL 矩阵（官方返回
//    INVALID_VALUE），两者都实测过不崩。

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

// ── 产物定位（与 test_cublaslt_matmul.cc 同一套路）──────────────────────────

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

// 产物里的经典 GEMM 入口（我们的实现）。
using ProductSgemmFn = decltype(&::cublasSgemm_v2);
ProductSgemmFn ProductSgemm() {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<ProductSgemmFn>(dlsym(handle, "cublasSgemm_v2"));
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
using SgemmFn = decltype(&::cublasSgemm_v2);
using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);
using GetStreamFn = decltype(&::cublasGetStream_v2);
using SetPointerModeFn = decltype(&::cublasSetPointerMode_v2);

SgemmFn OfficialSgemm() {
  return OfficialSymbol<SgemmFn>(kCublasSoname, "cublasSgemm_v2");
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
SetPointerModeFn OfficialSetPointerMode() {
  return OfficialSymbol<SetPointerModeFn>(kCublasSoname, "cublasSetPointerMode_v2");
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
//  所以另写一份 —— 两者的一致性由 PackingMatchesReferenceBuildInputs
//  这个用例守着）。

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

// ── 一个测试用例的配置 ──────────────────────────────────────────────────────
struct SgemmCase {
  int m = 64;
  int n = 48;
  int k = 32;
  bool trans_a = false;
  bool trans_b = false;
  float alpha = 1.5f;
  float beta = 0.25f;
  int lda_extra = 0;   // lda = a_rows + lda_extra
  int ldb_extra = 0;
  int ldc_extra = 0;
};

int A_rows(const SgemmCase& c) { return c.trans_a ? c.k : c.m; }
int B_rows(const SgemmCase& c) { return c.trans_b ? c.n : c.k; }

// 一个用例跑完之后的观察点。
struct CaseOutcome {
  bool ready = false;
  std::string skip_reason;
  cublasStatus_t official_rc = CUBLAS_STATUS_SUCCESS;
  cublasStatus_t our_rc = CUBLAS_STATUS_SUCCESS;
  uint64_t local_launches = 0;
  bool bitwise_equal = false;
  int bad_vs_reference = 0;
  double max_abs_diff = 0.0;
  double max_abs_diff_vs_official = 0.0;
};

// 设备端的一块内存。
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

// ── 主流程：官方那份 vs 我们那份 ────────────────────────────────────────────
bool RunCase(const SgemmCase& config, cublasHandle_t handle, SgemmFn official_sgemm,
             SgemmFn our_sgemm, LaunchCountFn launch_count, const Tolerance& tolerance,
             CaseOutcome* out) {
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    out->skip_reason = "CUDA 驱动不可用";
    return false;
  }

  const int lda = A_rows(config) + config.lda_extra;
  const int ldb = B_rows(config) + config.ldb_extra;
  const int ldc = config.m + config.ldc_extra;

  // 逻辑矩阵（数据生成与下标约定都来自 gemm_reference.h）。
  const ProbeLayout lay = ResolveLayout(config.m, config.n, config.k,
                                         /*row_major=*/false, config.trans_a,
                                         config.trans_b);
  std::vector<float> a_raw;
  std::vector<float> b_raw;
  std::vector<float> log_a;
  std::vector<float> log_b;
  BuildInputs(lay, config.m, config.n, config.k, &a_raw, &b_raw, &log_a, &log_b);

  // C 的初值（beta != 0 时才被读）。
  std::vector<float> c_logical(static_cast<size_t>(config.m) * config.n, 0.0f);
  for (size_t i = 0; i < c_logical.size(); ++i) {
    c_logical[i] = Element(static_cast<int>(i) + 7);
  }

  const std::vector<float> a_host = PackA(log_a, config.m, config.k, config.trans_a, lda);
  const std::vector<float> b_host = PackB(log_b, config.n, config.k, config.trans_b, ldb);
  const std::vector<float> c_host = PackC(c_logical, config.m, config.n, ldc);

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

  // 先跑官方那份（转发路径的目标，也是**逐位比对**的参照）。
  out->official_rc = official_sgemm(handle, op_a, op_b, config.m, config.n, config.k,
                                     &config.alpha, reinterpret_cast<const float*>(d_a.ptr),
                                     lda, reinterpret_cast<const float*>(d_b.ptr), ldb,
                                     &config.beta, reinterpret_cast<float*>(d_c_official.ptr),
                                     ldc);
  SyncHandleStream(handle);

  // 再跑我们那份。
  const uint64_t before = launch_count();
  out->our_rc = our_sgemm(handle, op_a, op_b, config.m, config.n, config.k,
                           &config.alpha, reinterpret_cast<const float*>(d_a.ptr), lda,
                           reinterpret_cast<const float*>(d_b.ptr), ldb, &config.beta,
                           reinterpret_cast<float*>(d_c_ours.ptr), ldc);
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
    out->max_abs_diff_vs_official = MaxAbsDiff(official_back, our_back);

    // 与**主机 CPU 参考**比（容差来自 tests/differential/tolerance.json）。
    const std::vector<float> c_raw_unpadded = PackC(c_logical, config.m, config.n, config.m);
    std::vector<float> expected;
    ReferenceGemm(lay, config.m, config.n, config.k, log_a, log_b, config.alpha,
                  config.beta, config.beta != 0.0f ? &c_raw_unpadded : nullptr, &expected);
    const std::vector<float> expected_logical =
        UnpackC(expected, config.m, config.n, lay.d_ld);
    const std::vector<float> our_logical = UnpackC(our_back, config.m, config.n, ldc);
    std::string message;
    out->bad_vs_reference = CompareBuffers(our_logical, expected_logical, tolerance,
                                           &message, &out->max_abs_diff);
  }

  FreeDevice(&d_a);
  FreeDevice(&d_b);
  FreeDevice(&d_c_official);
  FreeDevice(&d_c_ours);
  out->ready = true;
  return true;
}

// 断言一个「本地路径」用例的结果。
//
// 返回 false → 前置条件不满足（调用方应当 SKIP_TEST 并给出 reason）。
bool ExpectLocalCase(const SgemmCase& config, cublasHandle_t handle,
                     SgemmFn official_sgemm, SgemmFn our_sgemm, LaunchCountFn launch_count,
                     const Tolerance& tolerance, const char* label,
                     std::string* skip_reason) {
  CaseOutcome outcome;
  if (!RunCase(config, handle, official_sgemm, our_sgemm, launch_count, tolerance,
               &outcome)) {
    *skip_reason = outcome.skip_reason;
    return false;
  }
  if (outcome.official_rc != CUBLAS_STATUS_SUCCESS) {
    *skip_reason = std::string("官方那份返回了错误码 ") +
                   std::to_string(static_cast<int>(outcome.official_rc)) + "（跳过比对）";
    return false;
  }
  if (!outcome.bitwise_equal) {
    std::fprintf(stderr, "    [sgemm] %s：与官方**不是逐位一致**（max|差| = %g）\n", label,
                 outcome.max_abs_diff_vs_official);
  }
  EXPECT_TRUE(outcome.bitwise_equal);
  // 走的是本地路径（内核启动次数 +1）。
  EXPECT_EQ(outcome.local_launches, static_cast<uint64_t>(1));
  EXPECT_EQ(static_cast<int>(outcome.our_rc), static_cast<int>(outcome.official_rc));
  EXPECT_EQ(outcome.bad_vs_reference, 0);
  return true;
}

// ── 共用的前置条件 ──────────────────────────────────────────────────────────
//
// 返回非空句柄 → 可以跑；返回 nullptr → reason 里有原因（调用方 SKIP_TEST）。
cublasHandle_t PrepareCommon(std::string* reason) {
  if (ProductHandle() == nullptr) {
    *reason = "找不到（或 dlopen 失败）本项目的产物 libcublas.so.13";
    return nullptr;
  }
  if (ProductSgemm() == nullptr || ProductLaunchCount() == nullptr) {
    *reason = "产物里没有 cublasSgemm_v2 / opencuda_cublas_gemm_fp32_launch_count";
    return nullptr;
  }
  CreateFn official_create = OfficialCreate();
  if (OfficialSgemm() == nullptr || official_create == nullptr ||
      OfficialDestroy() == nullptr) {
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
// 1. 本地路径：支持的配置 → 走自研内核，且与官方**逐位一致**
// ════════════════════════════════════════════════════════════════════════════

// 几个典型形状（立方 / 大方 / 三个维度都不同 → 覆盖尾块与边界）。
TEST(CublasSgemm, SupportedShapesMatchOfficialBitwise) {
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
  SgemmFn official_sgemm = OfficialSgemm();
  SgemmFn our_sgemm = ProductSgemm();
  LaunchCountFn launch_count = ProductLaunchCount();

  const SgemmCase cases[] = {
      SgemmCase{64, 64, 64, false, false, 1.5f, 0.25f, 0, 0, 0},
      SgemmCase{256, 256, 256, false, false, 1.0f, 0.0f, 0, 0, 0},
      SgemmCase{17, 33, 65, false, false, -0.75f, 0.5f, 0, 0, 0},
      SgemmCase{1, 1, 1, false, false, 2.0f, 1.0f, 0, 0, 0},
      SgemmCase{128, 1, 256, false, false, 1.0f, 0.0f, 0, 0, 0},
  };
  for (const SgemmCase& config : cases) {
    if (!ExpectLocalCase(config, handle, official_sgemm, our_sgemm, launch_count, tolerance,
                         "supported shape", &reason)) {
      OfficialDestroy()(handle);
      SKIP_TEST(reason);
    }
  }
  OfficialDestroy()(handle);
}

// transa × transb 的四种组合。
TEST(CublasSgemm, AllTransposeCombinationsMatchOfficialBitwise) {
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
  SgemmFn official_sgemm = OfficialSgemm();
  SgemmFn our_sgemm = ProductSgemm();
  LaunchCountFn launch_count = ProductLaunchCount();

  for (int combo = 0; combo < 4; ++combo) {
    SgemmCase config;
    config.m = 48;
    config.n = 40;
    config.k = 24;
    config.trans_a = (combo & 1) != 0;
    config.trans_b = (combo & 2) != 0;
    config.alpha = 1.25f;
    config.beta = 0.125f;
    if (!ExpectLocalCase(config, handle, official_sgemm, our_sgemm, launch_count, tolerance,
                         "transpose combo", &reason)) {
      OfficialDestroy()(handle);
      SKIP_TEST(reason);
    }
  }
  OfficialDestroy()(handle);
}

// alpha == 0（BLAS 约定：**不读 A/B**，结果 = beta * C）。
TEST(CublasSgemm, AlphaZeroMatchesOfficialBitwise) {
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
  SgemmFn official_sgemm = OfficialSgemm();
  SgemmFn our_sgemm = ProductSgemm();
  LaunchCountFn launch_count = ProductLaunchCount();

  SgemmCase config;
  config.m = 64;
  config.n = 64;
  config.k = 64;
  config.alpha = 0.0f;
  config.beta = 0.75f;
  if (!ExpectLocalCase(config, handle, official_sgemm, our_sgemm, launch_count, tolerance,
                       "alpha == 0", &reason)) {
    OfficialDestroy()(handle);
    SKIP_TEST(reason);
  }
  OfficialDestroy()(handle);
}

// beta == 0（BLAS 约定：**不读 C** —— C 里可以是 NaN/Inf）。
TEST(CublasSgemm, BetaZeroMatchesOfficialBitwise) {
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
  SgemmFn official_sgemm = OfficialSgemm();
  SgemmFn our_sgemm = ProductSgemm();
  LaunchCountFn launch_count = ProductLaunchCount();

  SgemmCase config;
  config.m = 33;
  config.n = 17;
  config.k = 65;
  config.alpha = 1.0f;
  config.beta = 0.0f;
  if (!ExpectLocalCase(config, handle, official_sgemm, our_sgemm, launch_count, tolerance,
                       "beta == 0", &reason)) {
    OfficialDestroy()(handle);
    SKIP_TEST(reason);
  }
  OfficialDestroy()(handle);
}

// in-place：C 既是输入也是输出（beta != 0，经典 API 的标准用法）。
TEST(CublasSgemm, InPlaceMatchesOfficialBitwise) {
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
  SgemmFn official_sgemm = OfficialSgemm();
  SgemmFn our_sgemm = ProductSgemm();
  LaunchCountFn launch_count = ProductLaunchCount();

  SgemmCase config;
  config.m = 96;
  config.n = 80;
  config.k = 48;
  config.alpha = 0.5f;
  config.beta = 1.5f;
  if (!ExpectLocalCase(config, handle, official_sgemm, our_sgemm, launch_count, tolerance,
                       "in-place", &reason)) {
    OfficialDestroy()(handle);
    SKIP_TEST(reason);
  }
  OfficialDestroy()(handle);
}

// 列主序下的**非对齐 ld**（lda / ldb / ldc 都比行数大）。
TEST(CublasSgemm, NonAlignedLeadingDimensionsMatchOfficialBitwise) {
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
  SgemmFn official_sgemm = OfficialSgemm();
  SgemmFn our_sgemm = ProductSgemm();
  LaunchCountFn launch_count = ProductLaunchCount();

  const SgemmCase cases[] = {
      SgemmCase{40, 24, 16, false, false, 1.0f, 0.25f, 3, 5, 7},
      SgemmCase{40, 24, 16, true, false, 1.0f, 0.25f, 3, 5, 7},
      SgemmCase{40, 24, 16, false, true, 1.0f, 0.25f, 3, 5, 7},
      SgemmCase{40, 24, 16, true, true, 1.0f, 0.25f, 3, 5, 7},
  };
  for (const SgemmCase& config : cases) {
    if (!ExpectLocalCase(config, handle, official_sgemm, our_sgemm, launch_count, tolerance,
                         "non-aligned ld", &reason)) {
      OfficialDestroy()(handle);
      SKIP_TEST(reason);
    }
  }
  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 转发路径：不支持的配置 → 原样转发给官方
// ════════════════════════════════════════════════════════════════════════════

// pointer mode == DEVICE → alpha / beta 指向**设备内存** → 我们不能解引用
// → 必须转发（官方自己按 device 模式读）。
TEST(CublasSgemm, DevicePointerModeIsForwardedToOfficial) {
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
  SgemmFn official_sgemm = OfficialSgemm();
  SgemmFn our_sgemm = ProductSgemm();
  LaunchCountFn launch_count = ProductLaunchCount();
  SetPointerModeFn set_pointer_mode = OfficialSetPointerMode();
  if (set_pointer_mode == nullptr) {
    OfficialDestroy()(handle);
    SKIP_TEST("改名副本里没有 cublasSetPointerMode_v2");
  }

  const DriverApi& api = GetDriver();
  CUdeviceptr d_alpha = 0;
  CUdeviceptr d_beta = 0;
  float alpha_value = 1.25f;
  float beta_value = 0.5f;
  if (api.mem_alloc_v2(&d_alpha, sizeof(float)) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&d_beta, sizeof(float)) != CUDA_SUCCESS ||
      api.memcpy_htod_v2(d_alpha, &alpha_value, sizeof(float)) != CUDA_SUCCESS ||
      api.memcpy_htod_v2(d_beta, &beta_value, sizeof(float)) != CUDA_SUCCESS) {
    if (d_alpha != 0) api.mem_free_v2(d_alpha);
    if (d_beta != 0) api.mem_free_v2(d_beta);
    OfficialDestroy()(handle);
    SKIP_TEST("设备端分配 alpha / beta 失败");
  }

  if (set_pointer_mode(handle, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS) {
    api.mem_free_v2(d_alpha);
    api.mem_free_v2(d_beta);
    OfficialDestroy()(handle);
    SKIP_TEST("cublasSetPointerMode_v2(DEVICE) 失败");
  }

  // 这里单独写一遍调用（RunCase 假设 alpha / beta 在**主机**上）。
  const int m = 64;
  const int n = 48;
  const int k = 32;
  const ProbeLayout lay = ResolveLayout(m, n, k, /*row_major=*/false, false, false);
  std::vector<float> a_raw;
  std::vector<float> b_raw;
  std::vector<float> log_a;
  std::vector<float> log_b;
  BuildInputs(lay, m, n, k, &a_raw, &b_raw, &log_a, &log_b);
  const std::vector<float> a_host = PackA(log_a, m, k, false, m);
  const std::vector<float> b_host = PackB(log_b, n, k, false, k);
  std::vector<float> c_logical(static_cast<size_t>(m) * n, 0.0f);
  for (size_t i = 0; i < c_logical.size(); ++i) {
    c_logical[i] = Element(static_cast<int>(i) + 7);
  }
  const std::vector<float> c_host = PackC(c_logical, m, n, m);

  DeviceBuffer d_a;
  DeviceBuffer d_b;
  DeviceBuffer d_c_official;
  DeviceBuffer d_c_ours;
  const bool uploaded = UploadToDevice(a_host, &d_a) && UploadToDevice(b_host, &d_b) &&
                        UploadToDevice(c_host, &d_c_official) &&
                        UploadToDevice(c_host, &d_c_ours);
  if (!uploaded) {
    FreeDevice(&d_a);
    FreeDevice(&d_b);
    FreeDevice(&d_c_official);
    FreeDevice(&d_c_ours);
    api.mem_free_v2(d_alpha);
    api.mem_free_v2(d_beta);
    OfficialDestroy()(handle);
    SKIP_TEST("cuMemAlloc_v2 / cuMemcpyHtoD_v2 失败");
  }

  const cublasStatus_t official_rc = official_sgemm(
      handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, reinterpret_cast<const float*>(d_alpha),
      reinterpret_cast<const float*>(d_a.ptr), m, reinterpret_cast<const float*>(d_b.ptr),
      k, reinterpret_cast<const float*>(d_beta), reinterpret_cast<float*>(d_c_official.ptr),
      m);
  SyncHandleStream(handle);

  const uint64_t before = launch_count();
  const cublasStatus_t our_rc = our_sgemm(
      handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, reinterpret_cast<const float*>(d_alpha),
      reinterpret_cast<const float*>(d_a.ptr), m, reinterpret_cast<const float*>(d_b.ptr), k,
      reinterpret_cast<const float*>(d_beta), reinterpret_cast<float*>(d_c_ours.ptr), m);
  const uint64_t after = launch_count();
  SyncHandleStream(handle);

  std::vector<float> official_back;
  std::vector<float> our_back;
  const bool official_read = DownloadFromDevice(d_c_official, &official_back);
  const bool our_read = DownloadFromDevice(d_c_ours, &our_back);

  // 转发路径**不会**启动我们的内核（我们不能解引用设备里的 alpha / beta）。
  EXPECT_EQ(after - before, static_cast<uint64_t>(0));
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  if (official_rc == CUBLAS_STATUS_SUCCESS && official_read && our_read) {
    const bool equal = official_back.size() == our_back.size() &&
                       std::memcmp(official_back.data(), our_back.data(),
                                   official_back.size() * sizeof(float)) == 0;
    if (!equal) {
      std::fprintf(stderr, "    [sgemm] device pointer mode：转发路径与官方不一致\n");
    }
    EXPECT_TRUE(equal);
  }

  FreeDevice(&d_a);
  FreeDevice(&d_b);
  FreeDevice(&d_c_official);
  FreeDevice(&d_c_ours);
  api.mem_free_v2(d_alpha);
  api.mem_free_v2(d_beta);
  set_pointer_mode(handle, CUBLAS_POINTER_MODE_HOST);
  OfficialDestroy()(handle);
}

// NULL handle → 官方返回 NOT_INITIALIZED（实测不崩）→ 我们必须转发。
TEST(CublasSgemm, NullHandleIsForwardedToOfficial) {
  if (ProductHandle() == nullptr) {
    SKIP_TEST("找不到（或 dlopen 失败）本项目的产物 libcublas.so.13");
  }
  SgemmFn our_sgemm = ProductSgemm();
  SgemmFn official_sgemm = OfficialSgemm();
  LaunchCountFn launch_count = ProductLaunchCount();
  if (our_sgemm == nullptr || official_sgemm == nullptr || launch_count == nullptr) {
    SKIP_TEST("产物或改名副本里缺少必需的符号");
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const uint64_t before = launch_count();
  const cublasStatus_t official_rc = official_sgemm(nullptr, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4,
                                                    4, &alpha, nullptr, 4, nullptr, 4,
                                                    &beta, nullptr, 4);
  const cublasStatus_t our_rc = our_sgemm(nullptr, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &alpha,
                                          nullptr, 4, nullptr, 4, &beta, nullptr, 4);
  const uint64_t after = launch_count();

  // 转发路径**不会**启动我们的内核。
  EXPECT_EQ(after - before, static_cast<uint64_t>(0));
  // 返回值与官方**完全一致**。
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));
}

// 矩阵指针为空 → 官方返回 INVALID_VALUE（实测不崩）→ 我们必须转发。
TEST(CublasSgemm, NullMatricesAreForwardedToOfficial) {
  if (ProductHandle() == nullptr) {
    SKIP_TEST("找不到（或 dlopen 失败）本项目的产物 libcublas.so.13");
  }
  SgemmFn our_sgemm = ProductSgemm();
  SgemmFn official_sgemm = OfficialSgemm();
  LaunchCountFn launch_count = ProductLaunchCount();
  CreateFn official_create = OfficialCreate();
  if (our_sgemm == nullptr || official_sgemm == nullptr || launch_count == nullptr ||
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
  const cublasStatus_t official_rc = official_sgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4,
                                                    4, &alpha, nullptr, 4, nullptr, 4,
                                                    &beta, nullptr, 4);
  const cublasStatus_t our_rc = our_sgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &alpha,
                                          nullptr, 4, nullptr, 4, &beta, nullptr, 4);
  const uint64_t after = launch_count();

  EXPECT_EQ(after - before, static_cast<uint64_t>(0));
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));
  EXPECT_NE(static_cast<int>(our_rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));

  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 3. 与「验收判据」的一致性：我们的打包必须与 gemm_reference.h 完全一致
// ════════════════════════════════════════════════════════════════════════════

// 本文件自己写的 PackA / PackB 是为了支持「带余量的 ld」。
// 它们必须与 gemm_reference.h 的 BuildInputs（= 验收探针的 build_inputs）
// **逐字一致** —— 否则单测的下标约定就会与差分判据漂移。
TEST(CublasSgemm, PackingMatchesReferenceBuildInputs) {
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
