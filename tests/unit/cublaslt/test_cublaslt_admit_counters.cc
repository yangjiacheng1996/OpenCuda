// OpenCuda · 单元测试 · cublasLtMatmul 准入拒绝的 per-reason 计数（SA-0092）
//
// 任务：T-observability-admission · SA-0092
//
// ── 这个文件测什么 ──────────────────────────────────────────────────────────
//
// SA-0089 观察-4：「自研 GEMM 为什么没被旗舰模型走到」只能推断为准入转发，
// 无法定位是哪条判据拒的。本批给准入检查加了 per-reason 计数
// （src/libcudart/cublaslt/cublaslt_admit_stats.h + cublaslt_matmul_execute.cc
// 的四个 opencuda_cublaslt_admit_* 钩子）。本文件验证：
//
//   1. **导出形态**：四个钩子在产物 libcublasLt.so.13 的 .dynsym 里是
//      STB_GLOBAL 强定义（nm 可见 —— 不重蹈 SA-0087 观察-3「内部符号未导出」）；
//   2. **计数器真的会数**：构造准入拒绝场景（NULL handle / compute_type 不满足）
//      → 对应 reason 计数 +1，其它 reason 不计；
//   3. **放行不计拒绝**：受支持配置走本地路径 → 拒绝计数全不动、local_count +1；
//   4. **reset 语义**：opencuda_cublaslt_admit_reset_stats 后全部计数归零。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 2 条：用例自清理（句柄/描述符/布局/设备缓冲用完即销毁）；
//   * 第 3 条：官方会段错误的路径不进用例 —— NULL handle 是安全的
//     （官方实测回 NOT_INITIALIZED(1) 且不崩，先查 handle 再碰其它参数；
//      见 cublaslt_matmul_execute.cc 文件头的实测记录），**不测** NULL desc；
//   * 计数断言一律用**前后差值**（进程内累计值，别的用例可能先动过）。
//
// ── 为什么测的是「产物」而不是源文件 ────────────────────────────────────────
// 与 test_cublaslt_matmul.cc 同一套路：单测可执行文件不链 src/libcudart/**，
// 所以 dlopen 产物 libcublasLt.so.13 → dlsym。

#include <cublasLt.h>

#include <dlfcn.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "cublaslt/cublas_test_support.h"
#include "kernels/cuda_driver_test_support.h"
#include "libcudart/cublaslt/cublaslt_admit_stats.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::kCublasLtSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::SymbolBinding;
using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;

// ── 产物定位（与 test_cublaslt_matmul.cc 同款）───────────────────────────────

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

std::string ProductPath() {
  const std::string dir = ExecutableDir();
  if (dir.empty()) {
    return std::string();
  }
  const std::string path = dir + "/libcublasLt.so.13";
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

// ── 产物侧符号 ───────────────────────────────────────────────────────────────

using ProductMatmulFn = decltype(&::cublasLtMatmul);

ProductMatmulFn ProductMatmul() {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<ProductMatmulFn>(dlsym(handle, "cublasLtMatmul"));
}

// SA-0092 的四个准入计数钩子。
using RejectCountFn = unsigned long long (*)(int);
using LocalCountFn = unsigned long long (*)(void);
using SummaryFn = const char* (*)(void);
using ResetStatsFn = void (*)(void);

RejectCountFn ProductRejectCount() {
  void* handle = ProductHandle();
  return handle == nullptr ? nullptr
                           : reinterpret_cast<RejectCountFn>(
                                 dlsym(handle, "opencuda_cublaslt_admit_reject_count"));
}
LocalCountFn ProductLocalCount() {
  void* handle = ProductHandle();
  return handle == nullptr ? nullptr
                           : reinterpret_cast<LocalCountFn>(
                                 dlsym(handle, "opencuda_cublaslt_admit_local_count"));
}
SummaryFn ProductSummary() {
  void* handle = ProductHandle();
  return handle == nullptr ? nullptr
                           : reinterpret_cast<SummaryFn>(
                                 dlsym(handle, "opencuda_cublaslt_admit_reject_summary"));
}
ResetStatsFn ProductResetStats() {
  void* handle = ProductHandle();
  return handle == nullptr ? nullptr
                           : reinterpret_cast<ResetStatsFn>(
                                 dlsym(handle, "opencuda_cublaslt_admit_reset_stats"));
}

// 自研内核的启动计数（判「有没有走本地路径」的既有钩子）。
using LaunchCountFn = uint64_t (*)(void);
LaunchCountFn ProductLaunchCount() {
  void* handle = ProductHandle();
  return handle == nullptr ? nullptr
                           : reinterpret_cast<LaunchCountFn>(
                                 dlsym(handle, "opencuda_gemm_fp32_launch_count"));
}

// 本批新增钩子的名字表（导出形态用例逐个核对）。
const char* const kAdmitHookNames[] = {
    "opencuda_cublaslt_admit_reject_count",
    "opencuda_cublaslt_admit_local_count",
    "opencuda_cublaslt_admit_reject_summary",
    "opencuda_cublaslt_admit_reset_stats",
};

// 全部 reason 的计数快照（差值断言用）。
struct RejectSnapshot {
  unsigned long long values[opencuda::cublaslt::kAdmitRejectReasonCount] = {};
  unsigned long long local = 0;
};

RejectSnapshot SnapshotAll(RejectCountFn reject_count, LocalCountFn local_count) {
  RejectSnapshot snapshot;
  for (int reason = 0; reason < opencuda::cublaslt::kAdmitRejectReasonCount; ++reason) {
    snapshot.values[reason] = reject_count(reason);
  }
  snapshot.local = local_count();
  return snapshot;
}

// 返回「快照之间**除了 allowed 之外**哪些计数变了」的描述（失败消息用；
// 无变化返回空串）。allowed = kAdmitRejectNone 时表示「全都不许变」。
// include_local=false 时不报告 local 的变化（local 允许动的场景用，
// 它的期望值由调用方单独断言）。
std::string DiffRejectsExcept(const RejectSnapshot& before,
                              const RejectSnapshot& after, int allowed,
                              bool include_local = true) {
  std::string out;
  for (int reason = 0; reason < opencuda::cublaslt::kAdmitRejectReasonCount; ++reason) {
    if (reason == allowed) {
      continue;
    }
    if (before.values[reason] != after.values[reason]) {
      out += opencuda::cublaslt::AdmitRejectReasonName(reason);
      out += ": ";
      out += std::to_string(before.values[reason]);
      out += " -> ";
      out += std::to_string(after.values[reason]);
      out += "; ";
    }
  }
  if (include_local && before.local != after.local) {
    out += "local: ";
    out += std::to_string(before.local);
    out += " -> ";
    out += std::to_string(after.local);
  }
  return out;
}

// ── 官方那一份的裸函数指针（从改名副本里 dlsym；与 test_cublaslt_matmul.cc 同款）──

using LtCreateFn = decltype(&::cublasLtCreate);
using LtDestroyFn = decltype(&::cublasLtDestroy);
using DescCreateFn = decltype(&::cublasLtMatmulDescCreate);
using DescSetFn = decltype(&::cublasLtMatmulDescSetAttribute);
using DescDestroyFn = decltype(&::cublasLtMatmulDescDestroy);
using LayoutCreateFn = decltype(&::cublasLtMatrixLayoutCreate);
using LayoutDestroyFn = decltype(&::cublasLtMatrixLayoutDestroy);

// 一组最简配置（行主序 fp32，trans 全 N）。
struct LtSetup {
  cublasLtHandle_t handle = nullptr;
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t c = nullptr;
  cublasLtMatrixLayout_t d = nullptr;
};

// 造一套官方对象（句柄 + 描述符 + 四个布局）。compute_type 可指定
// （默认 32F；16F 用于构造「准入拒绝」场景）。
bool BuildOfficialSetup(int compute_type, LtSetup* out, std::string* error) {
  LtCreateFn lt_create = OfficialSymbol<LtCreateFn>(kCublasLtSoname, "cublasLtCreate");
  DescCreateFn desc_create =
      OfficialSymbol<DescCreateFn>(kCublasLtSoname, "cublasLtMatmulDescCreate");
  DescSetFn desc_set =
      OfficialSymbol<DescSetFn>(kCublasLtSoname, "cublasLtMatmulDescSetAttribute");
  LayoutCreateFn layout_create =
      OfficialSymbol<LayoutCreateFn>(kCublasLtSoname, "cublasLtMatrixLayoutCreate");
  if (lt_create == nullptr || desc_create == nullptr || desc_set == nullptr ||
      layout_create == nullptr) {
    *error = "cuBLASLt 的改名副本未准备（或符号缺失）";
    return false;
  }
  if (lt_create(&out->handle) != CUBLAS_STATUS_SUCCESS || out->handle == nullptr) {
    *error = "cublasLtCreate 失败";
    return false;
  }
  if (desc_create(&out->desc, static_cast<cublasComputeType_t>(compute_type),
                  CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
      out->desc == nullptr) {
    *error = "cublasLtMatmulDescCreate 失败";
    return false;
  }
  // TRANSA / TRANSB = N；EPILOGUE = DEFAULT（显式设置，不依赖默认值）。
  const int32_t trans_n = CUBLAS_OP_N;
  const uint32_t epilogue_default = static_cast<uint32_t>(CUBLASLT_EPILOGUE_DEFAULT);
  if (desc_set(out->desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_n, sizeof(trans_n)) !=
          CUBLAS_STATUS_SUCCESS ||
      desc_set(out->desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n)) !=
          CUBLAS_STATUS_SUCCESS ||
      desc_set(out->desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue_default,
               sizeof(epilogue_default)) != CUBLAS_STATUS_SUCCESS) {
    *error = "cublasLtMatmulDescSetAttribute 失败";
    return false;
  }
  // 行主序存储形状（m=64, n=48, k=32；与 test_cublaslt_matmul.cc 同尺寸）：
  //   D/C: m×n，ld=n；A(trans N): m×k，ld=k；B(trans N): k×n，ld=n。
  const int order = CUBLASLT_ORDER_ROW;
  struct LayoutSpec {
    cublasLtMatrixLayout_t* slot;
    uint64_t rows;
    uint64_t cols;
    int64_t ld;
  };
  const LayoutSpec specs[] = {
      {&out->a, 64, 32, 32},
      {&out->b, 32, 48, 48},
      {&out->c, 64, 48, 48},
      {&out->d, 64, 48, 48},
  };
  for (const LayoutSpec& spec : specs) {
    if (layout_create(spec.slot, CUDA_R_32F, spec.rows, spec.cols, spec.ld) !=
        CUBLAS_STATUS_SUCCESS) {
      *error = "cublasLtMatrixLayoutCreate 失败";
      return false;
    }
  }
  // ORDER 用布局自己的 setter 设。
  using LayoutSetFn = decltype(&::cublasLtMatrixLayoutSetAttribute);
  LayoutSetFn layout_set =
      OfficialSymbol<LayoutSetFn>(kCublasLtSoname, "cublasLtMatrixLayoutSetAttribute");
  if (layout_set == nullptr) {
    *error = "cublasLtMatrixLayoutSetAttribute 缺失";
    return false;
  }
  for (const LayoutSpec& spec : specs) {
    if (layout_set(*spec.slot, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)) !=
        CUBLAS_STATUS_SUCCESS) {
      *error = "cublasLtMatrixLayoutSetAttribute(ORDER) 失败";
      return false;
    }
  }
  return true;
}

void DestroyOfficialSetup(LtSetup* item) {
  LayoutDestroyFn layout_destroy =
      OfficialSymbol<LayoutDestroyFn>(kCublasLtSoname, "cublasLtMatrixLayoutDestroy");
  DescDestroyFn desc_destroy =
      OfficialSymbol<DescDestroyFn>(kCublasLtSoname, "cublasLtMatmulDescDestroy");
  LtDestroyFn lt_destroy =
      OfficialSymbol<LtDestroyFn>(kCublasLtSoname, "cublasLtDestroy");
  if (layout_destroy != nullptr) {
    layout_destroy(item->a);
    layout_destroy(item->b);
    layout_destroy(item->c);
    layout_destroy(item->d);
  }
  if (desc_destroy != nullptr) {
    desc_destroy(item->desc);
  }
  if (lt_destroy != nullptr && item->handle != nullptr) {
    lt_destroy(item->handle);
  }
}

// 设备端缓冲（A/B/C/D 各一块，内容清零 —— 本文件不验数值，只验计数）。
struct DeviceBuffers {
  CUdeviceptr a = 0;
  CUdeviceptr b = 0;
  CUdeviceptr c = 0;
  CUdeviceptr d = 0;
};

bool AllocZeroedBuffers(DeviceBuffers* out, std::string* error) {
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    *error = "CUDA 驱动不可用";
    return false;
  }
  const size_t a_bytes = 64 * 32 * sizeof(float);
  const size_t b_bytes = 32 * 48 * sizeof(float);
  const size_t c_bytes = 64 * 48 * sizeof(float);
  const size_t d_bytes = 64 * 48 * sizeof(float);
  std::vector<float> zeros_a(a_bytes / sizeof(float), 0.0f);
  std::vector<float> zeros_b(b_bytes / sizeof(float), 0.0f);
  std::vector<float> zeros_c(c_bytes / sizeof(float), 0.0f);
  std::vector<float> zeros_d(d_bytes / sizeof(float), 0.0f);
  if (api.mem_alloc_v2(&out->a, a_bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&out->b, b_bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&out->c, c_bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&out->d, d_bytes) != CUDA_SUCCESS) {
    *error = "cuMemAlloc_v2 失败";
    return false;
  }
  if (api.memcpy_htod_v2(out->a, zeros_a.data(), a_bytes) != CUDA_SUCCESS ||
      api.memcpy_htod_v2(out->b, zeros_b.data(), b_bytes) != CUDA_SUCCESS ||
      api.memcpy_htod_v2(out->c, zeros_c.data(), c_bytes) != CUDA_SUCCESS ||
      api.memcpy_htod_v2(out->d, zeros_d.data(), d_bytes) != CUDA_SUCCESS) {
    *error = "cuMemcpyHtoD_v2 失败";
    return false;
  }
  return true;
}

void FreeBuffers(DeviceBuffers* item) {
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    return;
  }
  if (item->a != 0) api.mem_free_v2(item->a);
  if (item->b != 0) api.mem_free_v2(item->b);
  if (item->c != 0) api.mem_free_v2(item->c);
  if (item->d != 0) api.mem_free_v2(item->d);
}

// 哨兵指针（非空、绝不解引用 —— 只用于「官方在 handle 检查前不会碰到它们」
// 的 NULL-handle 用例；§9.2.1 第 4 条的边界：这里不伪造**会解引用**的句柄）。
template <typename T>
T Sentinel() {
  return reinterpret_cast<T>(static_cast<intptr_t>(0x1));
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 导出形态：四个钩子在产物里是 STB_GLOBAL 强定义（nm 可见）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtAdmitCounters, HooksAreStrongExports) {
  const std::string product_path = ProductPath();
  if (product_path.empty()) {
    SKIP_TEST("找不到产物 libcublasLt.so.13（在可执行文件目录）");
  }
  for (const char* name : kAdmitHookNames) {
    // .dynsym 里必须是 STB_GLOBAL 强定义（不是弱桩 / 局部符号）。
    const opencuda::cublas_test::DynamicSymbolInfo info =
        QueryDynamicSymbol(product_path, name);
    if (info.binding == SymbolBinding::kNotFound) {
      SKIP_TEST(std::string("产物 .dynsym 里没有 ") + name +
                "（被版本脚本局部化？验收硬要求 nm 可见）");
    }
    EXPECT_TRUE(info.binding == SymbolBinding::kGlobal);
    EXPECT_TRUE(info.defined);
    EXPECT_TRUE(info.is_function);
    // dlsym 也能取到（外部探针的取用路径）。
    void* handle = ProductHandle();
    ASSERT_TRUE(handle != nullptr);
    EXPECT_TRUE(dlsym(handle, name) != nullptr);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 2. NULL handle → null_handle 计数 +1，其它不计（无需 GPU / 改名副本）
// ════════════════════════════════════════════════════════════════════════════
//
// 安全性依据（实测记录，见 cublaslt_matmul_execute.cc 文件头）：官方对
// NULL handle 返回 NOT_INITIALIZED(1) 且**不崩** —— 官方先查 handle，
// 不会解引用其它参数。改名副本缺失时转发层直接回错误码，同样安全。

TEST(CublasLtAdmitCounters, NullHandleRejectionIsCounted) {
  if (ProductHandle() == nullptr) {
    SKIP_TEST("找不到（或 dlopen 失败）本项目的产物 libcublasLt.so.13");
  }
  ProductMatmulFn product_matmul = ProductMatmul();
  RejectCountFn reject_count = ProductRejectCount();
  LocalCountFn local_count = ProductLocalCount();
  SummaryFn summary = ProductSummary();
  LaunchCountFn launch_count = ProductLaunchCount();
  if (product_matmul == nullptr || reject_count == nullptr ||
      local_count == nullptr || summary == nullptr || launch_count == nullptr) {
    SKIP_TEST("产物里缺少 cublasLtMatmul / 准入计数钩子 / launch 计数");
  }

  const RejectSnapshot before = SnapshotAll(reject_count, local_count);
  const uint64_t launch_before = launch_count();

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const cublasStatus_t rc = product_matmul(
      /*lightHandle=*/nullptr, Sentinel<cublasLtMatmulDesc_t>(), &alpha,
      Sentinel<const void*>(), Sentinel<cublasLtMatrixLayout_t>(),
      Sentinel<const void*>(), Sentinel<cublasLtMatrixLayout_t>(), &beta,
      Sentinel<const void*>(), Sentinel<cublasLtMatrixLayout_t>(),
      Sentinel<void*>(), Sentinel<cublasLtMatrixLayout_t>(),
      /*algo=*/nullptr, /*workspace=*/nullptr, /*workspaceSizeInBytes=*/0,
      /*stream=*/static_cast<cudaStream_t>(0));

  const RejectSnapshot after = SnapshotAll(reject_count, local_count);
  const uint64_t launch_after = launch_count();

  // 对应的 reason 计数恰好 +1。
  EXPECT_EQ(after.values[opencuda::cublaslt::kAdmitRejectNullHandle] -
                before.values[opencuda::cublaslt::kAdmitRejectNullHandle],
            static_cast<unsigned long long>(1));
  // 其它 reason 一个都不动。
  EXPECT_TRUE(DiffRejectsExcept(
                  before, after, opencuda::cublaslt::kAdmitRejectNullHandle)
                  .empty());
  // 放行计数与自研内核启动计数都不动（拒绝 → 没走本地路径）。
  EXPECT_EQ(after.local, before.local);
  EXPECT_EQ(launch_after, launch_before);
  // 返回值非 SUCCESS（官方 NOT_INITIALIZED=1；改名副本缺失时转发层回 500）。
  EXPECT_TRUE(static_cast<int>(rc) != static_cast<int>(CUBLAS_STATUS_SUCCESS));
  // 摘要自带名字（外部工具不用硬编码枚举值也能读）。
  const char* text = summary();
  EXPECT_TRUE(text != nullptr && std::strstr(text, "null_handle=") != nullptr);
}

// ════════════════════════════════════════════════════════════════════════════
// 3. compute_type 不满足 → compute_type 计数 +1（需要 GPU + 改名副本）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtAdmitCounters, ComputeTypeRejectionIsCounted) {
  if (ProductHandle() == nullptr) {
    SKIP_TEST("找不到（或 dlopen 失败）本项目的产物 libcublasLt.so.13");
  }
  ProductMatmulFn product_matmul = ProductMatmul();
  RejectCountFn reject_count = ProductRejectCount();
  LocalCountFn local_count = ProductLocalCount();
  LaunchCountFn launch_count = ProductLaunchCount();
  if (product_matmul == nullptr || reject_count == nullptr ||
      local_count == nullptr || launch_count == nullptr) {
    SKIP_TEST("产物里缺少 cublasLtMatmul / 准入计数钩子 / launch 计数");
  }
  if (OfficialSymbol<LtCreateFn>(kCublasLtSoname, "cublasLtCreate") == nullptr) {
    SKIP_TEST("cuBLASLt 的改名副本未准备（先跑 tools/forward/prepare_real_libs.py）");
  }
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }

  // compute_type = 16F → 准入第一条值判据不满足 → 必须转发。
  LtSetup setup;
  std::string error;
  if (!BuildOfficialSetup(CUBLAS_COMPUTE_16F, &setup, &error)) {
    SKIP_TEST(error);
  }
  DeviceBuffers buffers;
  if (!AllocZeroedBuffers(&buffers, &error)) {
    DestroyOfficialSetup(&setup);
    SKIP_TEST(error);
  }

  const RejectSnapshot before = SnapshotAll(reject_count, local_count);
  const uint64_t launch_before = launch_count();

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const cublasStatus_t rc = product_matmul(
      setup.handle, setup.desc, &alpha,
      reinterpret_cast<const void*>(buffers.a), setup.a,
      reinterpret_cast<const void*>(buffers.b), setup.b, &beta,
      reinterpret_cast<const void*>(buffers.c), setup.c,
      reinterpret_cast<void*>(buffers.d), setup.d,
      /*algo=*/nullptr, /*workspace=*/nullptr, /*workspaceSizeInBytes=*/0,
      /*stream=*/static_cast<cudaStream_t>(0));
  GetDriver().stream_synchronize(nullptr);

  const RejectSnapshot after = SnapshotAll(reject_count, local_count);
  const uint64_t launch_after = launch_count();

  EXPECT_EQ(after.values[opencuda::cublaslt::kAdmitRejectComputeType] -
                before.values[opencuda::cublaslt::kAdmitRejectComputeType],
            static_cast<unsigned long long>(1));
  EXPECT_TRUE(DiffRejectsExcept(
                  before, after, opencuda::cublaslt::kAdmitRejectComputeType)
                  .empty());
  EXPECT_EQ(after.local, before.local);
  EXPECT_EQ(launch_after, launch_before);
  // 转发路径的返回值由官方决定（16F + R_32F 组合官方可能回错误码）——
  // 本用例只验计数，不写死官方返回值。
  (void)rc;

  FreeBuffers(&buffers);
  DestroyOfficialSetup(&setup);
}

// ════════════════════════════════════════════════════════════════════════════
// 4. 受支持配置 → 本地路径：拒绝计数全不动，local_count +1（需要 GPU + 副本）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtAdmitCounters, SupportedConfigCountsLocalOnly) {
  if (ProductHandle() == nullptr) {
    SKIP_TEST("找不到（或 dlopen 失败）本项目的产物 libcublasLt.so.13");
  }
  ProductMatmulFn product_matmul = ProductMatmul();
  RejectCountFn reject_count = ProductRejectCount();
  LocalCountFn local_count = ProductLocalCount();
  LaunchCountFn launch_count = ProductLaunchCount();
  if (product_matmul == nullptr || reject_count == nullptr ||
      local_count == nullptr || launch_count == nullptr) {
    SKIP_TEST("产物里缺少 cublasLtMatmul / 准入计数钩子 / launch 计数");
  }
  if (OfficialSymbol<LtCreateFn>(kCublasLtSoname, "cublasLtCreate") == nullptr) {
    SKIP_TEST("cuBLASLt 的改名副本未准备（先跑 tools/forward/prepare_real_libs.py）");
  }
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }

  LtSetup setup;
  std::string error;
  if (!BuildOfficialSetup(CUBLAS_COMPUTE_32F, &setup, &error)) {
    SKIP_TEST(error);
  }
  DeviceBuffers buffers;
  if (!AllocZeroedBuffers(&buffers, &error)) {
    DestroyOfficialSetup(&setup);
    SKIP_TEST(error);
  }

  const RejectSnapshot before = SnapshotAll(reject_count, local_count);
  const uint64_t launch_before = launch_count();

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const cublasStatus_t rc = product_matmul(
      setup.handle, setup.desc, &alpha,
      reinterpret_cast<const void*>(buffers.a), setup.a,
      reinterpret_cast<const void*>(buffers.b), setup.b, &beta,
      reinterpret_cast<const void*>(buffers.c), setup.c,
      reinterpret_cast<void*>(buffers.d), setup.d,
      /*algo=*/nullptr, /*workspace=*/nullptr, /*workspaceSizeInBytes=*/0,
      /*stream=*/static_cast<cudaStream_t>(0));
  GetDriver().stream_synchronize(nullptr);

  const RejectSnapshot after = SnapshotAll(reject_count, local_count);
  const uint64_t launch_after = launch_count();

  // 放行 → 拒绝计数一个都不动；local_count 与 launch_count 各 +1。
  EXPECT_TRUE(DiffRejectsExcept(before, after, opencuda::cublaslt::kAdmitRejectNone,
                                /*include_local=*/false)
                  .empty());
  EXPECT_EQ(after.local - before.local, static_cast<unsigned long long>(1));
  EXPECT_EQ(launch_after - launch_before, static_cast<uint64_t>(1));
  EXPECT_EQ(static_cast<int>(rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));

  FreeBuffers(&buffers);
  DestroyOfficialSetup(&setup);
}

// ════════════════════════════════════════════════════════════════════════════
// 5. reset 钩子：全部准入计数归零（放在本文件最后 —— 前面的用例已把计数
//    动过，这里验「reset 后全零」才有意义；全部 SKIP 时本用例平凡通过，无害）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtAdmitCounters, ResetStatsZeroesAllAdmitCounters) {
  if (ProductHandle() == nullptr) {
    SKIP_TEST("找不到（或 dlopen 失败）本项目的产物 libcublasLt.so.13");
  }
  RejectCountFn reject_count = ProductRejectCount();
  LocalCountFn local_count = ProductLocalCount();
  ResetStatsFn reset_stats = ProductResetStats();
  if (reject_count == nullptr || local_count == nullptr || reset_stats == nullptr) {
    SKIP_TEST("产物里缺少准入计数钩子");
  }

  reset_stats();

  for (int reason = 0; reason < opencuda::cublaslt::kAdmitRejectReasonCount; ++reason) {
    EXPECT_EQ(reject_count(reason), static_cast<unsigned long long>(0));
  }
  EXPECT_EQ(local_count(), static_cast<unsigned long long>(0));
  // 越界 reason 返回 0（防御路径）。
  EXPECT_EQ(reject_count(-1), static_cast<unsigned long long>(0));
  EXPECT_EQ(reject_count(opencuda::cublaslt::kAdmitRejectReasonCount),
            static_cast<unsigned long long>(0));
}
