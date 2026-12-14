// OpenCuda · 单元测试 · cublasLtMatmul 的**入口行为**（本地路径 vs 转发路径）
//
// 任务：T-m2-gemm-fp32 · SA-0019
//
// ── 这个文件测什么 ──────────────────────────────────────────────────────────
//
// M2 阶段二把 cublasLtMatmul 从「纯转发」改成「自研内核优先，不支持则转发」。
// 本文件验证**入口的分派行为**：
//
//   1. **支持的配置**（fp32 / 默认 epilogue / 主机标量 / batch=1）
//      → 走**本地路径**（自研内核），数值与主机 CPU 参考一致；
//   2. **不支持的配置** → **原样转发**给官方，返回值与数值都与官方一致。
//
// ── 为什么测的是「产物」而不是源文件 ────────────────────────────────────────
//
// 单元测试可执行文件**不链接** src/libcudart/**（CMakeLists.txt 里
// opencuda_unit_tests 只链 opencuda_core + tests/unit/** + src/kernels/*.cc）。
// 所以本文件 dlopen **产物** libcublasLt.so.13 → dlsym 取它的
// cublasLtMatmul → 直接调它。这与 test_cudart_cublaslt_product.cc 同一套路。
//
// ── 怎么证明「走的是本地路径」而不是「走的是转发路径」────────────────────────
//
// ⚠️ **光看结果区分不了**：本地路径必须与官方一致才有意义 → 返回值与数值
//    都一样。所以本文件用产物导出的观测钩子
//    `opencuda_gemm_fp32_launch_count()`（src/kernels/gemm_launcher.cc）——
//    它统计「本地路径实际启动过多少次内核」。
//    本地路径 +1；转发路径**不变**。
//
// ⚠️ 描述符与句柄都用**官方改名副本**创建（cublas_test_support.h 的
//    OfficialSymbol 那一套）—— 我们的实现读的是同一批对象，
//    转发路径也是转到同一份官方实现 → 两侧完全可比。
//
// ⚠️ **不要**在单测里替换任何官方库（本文件不碰 lib/ 目录）。
//
// ⚠️ **不要**写 operationDesc == NULL 的用例（官方会段错误，进程挂掉后面全跑不了）。

#include <cublasLt.h>

#include <dlfcn.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "cublaslt/cublas_test_support.h"
#include "kernels/cuda_driver_test_support.h"
#include "kernels/gemm_reference.h"
#include "kernels/gemm_tolerance.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::kCublasLtSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::kernel_test::BuildInputs;
using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;
using opencuda::kernel_test::LoadFp32Tolerance;
using opencuda::kernel_test::ProbeLayout;
using opencuda::kernel_test::ReferenceGemm;
using opencuda::kernel_test::ResolveLayout;
using opencuda::kernel_test::Tolerance;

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

std::string ProductPath() {
  const std::string dir = ExecutableDir();
  if (dir.empty()) {
    return std::string();
  }
  const std::string path = dir + "/libcublasLt.so.13";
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

// 产物里的 cublasLtMatmul（我们的实现）。
using ProductMatmulFn = decltype(&::cublasLtMatmul);
ProductMatmulFn ProductMatmul() {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<ProductMatmulFn>(dlsym(handle, "cublasLtMatmul"));
}

// 产物里的观测钩子：本地路径实际启动过多少次内核。
using LaunchCountFn = uint64_t (*)(void);
LaunchCountFn ProductLaunchCount() {
  void* handle = ProductHandle();
  if (handle == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<LaunchCountFn>(
      dlsym(handle, "opencuda_gemm_fp32_launch_count"));
}

// ── 官方那一份的裸函数指针（从改名副本里 dlsym）─────────────────────────────
using LtCreateFn = decltype(&::cublasLtCreate);
using LtDestroyFn = decltype(&::cublasLtDestroy);
using DescCreateFn = decltype(&::cublasLtMatmulDescCreate);
using DescSetFn = decltype(&::cublasLtMatmulDescSetAttribute);
using DescDestroyFn = decltype(&::cublasLtMatmulDescDestroy);
using LayoutCreateFn = decltype(&::cublasLtMatrixLayoutCreate);
using LayoutSetFn = decltype(&::cublasLtMatrixLayoutSetAttribute);
using LayoutDestroyFn = decltype(&::cublasLtMatrixLayoutDestroy);
using PrefCreateFn = decltype(&::cublasLtMatmulPreferenceCreate);
using PrefSetFn = decltype(&::cublasLtMatmulPreferenceSetAttribute);
using PrefDestroyFn = decltype(&::cublasLtMatmulPreferenceDestroy);
using HeuristicFn = decltype(&::cublasLtMatmulAlgoGetHeuristic);
using OfficialMatmulFn = decltype(&::cublasLtMatmul);

// 一组配置。
struct LtConfig {
  int m = 64;
  int n = 48;
  int k = 32;
  bool row_major = true;
  bool trans_a = false;
  bool trans_b = false;
  int compute_type = CUBLAS_COMPUTE_32F;
  int scale_type = CUDA_R_32F;
  int epilogue = CUBLASLT_EPILOGUE_DEFAULT;
  float alpha = 1.5f;
  float beta = 0.25f;
};

// 官方侧造出来的一整套对象。
struct OfficialLt {
  cublasLtHandle_t handle = nullptr;
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t c = nullptr;
  cublasLtMatrixLayout_t d = nullptr;
  cublasLtMatmulAlgo_t algo;
  bool has_algo = false;
  CUdeviceptr workspace = 0;
  size_t workspace_size = 0;
};

// 官方 API 的取用（一次一取，失败返回 nullptr）。
LtCreateFn OfficialLtCreate() {
  return OfficialSymbol<LtCreateFn>(kCublasLtSoname, "cublasLtCreate");
}
LtDestroyFn OfficialLtDestroy() {
  return OfficialSymbol<LtDestroyFn>(kCublasLtSoname, "cublasLtDestroy");
}
DescCreateFn OfficialDescCreate() {
  return OfficialSymbol<DescCreateFn>(kCublasLtSoname, "cublasLtMatmulDescCreate");
}
DescSetFn OfficialDescSet() {
  return OfficialSymbol<DescSetFn>(kCublasLtSoname, "cublasLtMatmulDescSetAttribute");
}
DescDestroyFn OfficialDescDestroy() {
  return OfficialSymbol<DescDestroyFn>(kCublasLtSoname, "cublasLtMatmulDescDestroy");
}
LayoutCreateFn OfficialLayoutCreate() {
  return OfficialSymbol<LayoutCreateFn>(kCublasLtSoname, "cublasLtMatrixLayoutCreate");
}
LayoutSetFn OfficialLayoutSet() {
  return OfficialSymbol<LayoutSetFn>(kCublasLtSoname, "cublasLtMatrixLayoutSetAttribute");
}
LayoutDestroyFn OfficialLayoutDestroy() {
  return OfficialSymbol<LayoutDestroyFn>(kCublasLtSoname, "cublasLtMatrixLayoutDestroy");
}
PrefCreateFn OfficialPrefCreate() {
  return OfficialSymbol<PrefCreateFn>(kCublasLtSoname, "cublasLtMatmulPreferenceCreate");
}
PrefSetFn OfficialPrefSet() {
  return OfficialSymbol<PrefSetFn>(kCublasLtSoname, "cublasLtMatmulPreferenceSetAttribute");
}
PrefDestroyFn OfficialPrefDestroy() {
  return OfficialSymbol<PrefDestroyFn>(kCublasLtSoname, "cublasLtMatmulPreferenceDestroy");
}
HeuristicFn OfficialHeuristic() {
  return OfficialSymbol<HeuristicFn>(kCublasLtSoname, "cublasLtMatmulAlgoGetHeuristic");
}
OfficialMatmulFn OfficialMatmul() {
  return OfficialSymbol<OfficialMatmulFn>(kCublasLtSoname, "cublasLtMatmul");
}

// 造一整套官方对象（描述符 / 布局 / 句柄 / 算法）。
bool BuildOfficialLt(const LtConfig& config, OfficialLt* out, std::string* error) {
  // ⚠️ 用**值初始化**而不是 memset：OfficialLt 里含 cublasLtMatmulAlgo_t，
  //    它是非平凡类型 → memset 会触发 -Werror=class-memaccess。
  *out = OfficialLt();
  DescCreateFn desc_create = OfficialDescCreate();
  DescSetFn desc_set = OfficialDescSet();
  LayoutCreateFn layout_create = OfficialLayoutCreate();
  LayoutSetFn layout_set = OfficialLayoutSet();
  LtCreateFn lt_create = OfficialLtCreate();
  if (desc_create == nullptr || desc_set == nullptr || layout_create == nullptr ||
      layout_set == nullptr || lt_create == nullptr) {
    *error = "cuBLASLt 的改名副本未准备（或符号缺失）";
    return false;
  }

  if (lt_create(&out->handle) != CUBLAS_STATUS_SUCCESS || out->handle == nullptr) {
    *error = "cublasLtCreate 失败";
    return false;
  }
  if (desc_create(&out->desc, static_cast<cublasComputeType_t>(config.compute_type),
                  static_cast<cudaDataType_t>(config.scale_type)) != CUBLAS_STATUS_SUCCESS ||
      out->desc == nullptr) {
    *error = "cublasLtMatmulDescCreate 失败";
    return false;
  }

  // TRANSA / TRANSB / EPILOGUE。
  const int32_t trans_a = config.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int32_t trans_b = config.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const uint32_t epilogue = static_cast<uint32_t>(config.epilogue);
  if (desc_set(out->desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) !=
          CUBLAS_STATUS_SUCCESS ||
      desc_set(out->desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) !=
          CUBLAS_STATUS_SUCCESS ||
      desc_set(out->desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)) !=
          CUBLAS_STATUS_SUCCESS) {
    *error = "cublasLtMatmulDescSetAttribute 失败";
    return false;
  }

  // 四个布局（**描述的是存储矩阵**，与 resolve_layout() 一致）。
  const ProbeLayout lay = ResolveLayout(config.m, config.n, config.k,
                                         config.row_major, config.trans_a,
                                         config.trans_b);
  const int32_t order = lay.order;
  struct LayoutSpec {
    cublasLtMatrixLayout_t* slot;
    int rows;
    int cols;
    int ld;
  };
  const LayoutSpec specs[] = {
      {&out->a, lay.a_rows, lay.a_cols, lay.a_ld},
      {&out->b, lay.b_rows, lay.b_cols, lay.b_ld},
      {&out->c, lay.c_rows, lay.c_cols, lay.c_ld},
      {&out->d, lay.d_rows, lay.d_cols, lay.d_ld},
  };
  for (const LayoutSpec& spec : specs) {
    if (layout_create(spec.slot, CUDA_R_32F, static_cast<uint64_t>(spec.rows),
                      static_cast<uint64_t>(spec.cols),
                      static_cast<int64_t>(spec.ld)) != CUBLAS_STATUS_SUCCESS) {
      *error = "cublasLtMatrixLayoutCreate 失败";
      return false;
    }
    if (layout_set(*spec.slot, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)) !=
        CUBLAS_STATUS_SUCCESS) {
      *error = "cublasLtMatrixLayoutSetAttribute(ORDER) 失败";
      return false;
    }
  }

  // heuristics → 取一个算法（官方路径需要；本地路径忽略它）。
  PrefCreateFn pref_create = OfficialPrefCreate();
  PrefSetFn pref_set = OfficialPrefSet();
  PrefDestroyFn pref_destroy = OfficialPrefDestroy();
  HeuristicFn heuristic = OfficialHeuristic();
  if (pref_create != nullptr && pref_set != nullptr && pref_destroy != nullptr &&
      heuristic != nullptr) {
    cublasLtMatmulPreference_t pref = nullptr;
    if (pref_create(&pref) == CUBLAS_STATUS_SUCCESS && pref != nullptr) {
      int32_t mode = CUBLASLT_SEARCH_BEST_FIT;
      uint64_t max_workspace = 32u << 20;
      pref_set(pref, CUBLASLT_MATMUL_PREF_SEARCH_MODE, &mode, sizeof(mode));
      pref_set(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_workspace,
               sizeof(max_workspace));
      cublasLtMatmulHeuristicResult_t result[1];
      std::memset(result, 0, sizeof(result));
      int count = 0;
      if (heuristic(out->handle, out->desc, out->a, out->b, out->c, out->d, pref, 1,
                    result, &count) == CUBLAS_STATUS_SUCCESS &&
          count > 0) {
        out->algo = result[0].algo;
        out->has_algo = true;
        out->workspace_size = result[0].workspaceSize;
        const DriverApi& api = GetDriver();
        if (out->workspace_size > 0 && api.ok) {
          if (api.mem_alloc_v2(&out->workspace, out->workspace_size) != CUDA_SUCCESS) {
            out->workspace = 0;
            out->workspace_size = 0;
          }
        }
      }
      pref_destroy(pref);
    }
  }
  return true;
}

// 销毁官方对象。
void DestroyOfficialLt(OfficialLt* item) {
  LayoutDestroyFn layout_destroy = OfficialLayoutDestroy();
  DescDestroyFn desc_destroy = OfficialDescDestroy();
  LtDestroyFn lt_destroy = OfficialLtDestroy();
  const DriverApi& api = GetDriver();
  if (item->workspace != 0 && api.ok) {
    api.mem_free_v2(item->workspace);
  }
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

// 设备端的一套矩阵（A / B / C / D）。
struct DeviceMatrices {
  CUdeviceptr a = 0;
  CUdeviceptr b = 0;
  CUdeviceptr c = 0;
  CUdeviceptr d = 0;
  std::vector<float> c_host;
  std::vector<float> d_host;
};

bool PrepareDeviceMatrices(const LtConfig& config, const ProbeLayout& lay,
                            const std::vector<float>& a_raw,
                            const std::vector<float>& b_raw, DeviceMatrices* out,
                            std::string* error) {
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    *error = "CUDA 驱动不可用";
    return false;
  }
  const size_t c_count = static_cast<size_t>(lay.c_rows) * lay.c_cols;
  const size_t d_count = static_cast<size_t>(lay.d_rows) * lay.d_cols;
  out->c_host.assign(c_count, 0.0f);
  for (size_t i = 0; i < c_count; ++i) {
    out->c_host[i] = opencuda::kernel_test::Element(static_cast<int>(i) + 7);
  }
  out->d_host.assign(d_count, 0.0f);

  if (api.mem_alloc_v2(&out->a, a_raw.size() * sizeof(float)) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&out->b, b_raw.size() * sizeof(float)) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&out->c, c_count * sizeof(float)) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&out->d, d_count * sizeof(float)) != CUDA_SUCCESS) {
    *error = "cuMemAlloc_v2 失败";
    return false;
  }
  if (api.memcpy_htod_v2(out->a, a_raw.data(), a_raw.size() * sizeof(float)) !=
          CUDA_SUCCESS ||
      api.memcpy_htod_v2(out->b, b_raw.data(), b_raw.size() * sizeof(float)) !=
          CUDA_SUCCESS ||
      api.memcpy_htod_v2(out->c, out->c_host.data(), c_count * sizeof(float)) !=
          CUDA_SUCCESS) {
    *error = "cuMemcpyHtoD_v2 失败";
    return false;
  }
  return true;
}

void FreeDeviceMatrices(DeviceMatrices* item) {
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    return;
  }
  if (item->a != 0) api.mem_free_v2(item->a);
  if (item->b != 0) api.mem_free_v2(item->b);
  if (item->c != 0) api.mem_free_v2(item->c);
  if (item->d != 0) api.mem_free_v2(item->d);
}

// 把 D 读回 host。
bool ReadBackD(const DeviceMatrices& matrices, std::vector<float>* out,
               std::string* error) {
  const DriverApi& api = GetDriver();
  out->assign(matrices.d_host.size(), 0.0f);
  if (api.memcpy_dtoh_v2(out->data(), matrices.d,
                         out->size() * sizeof(float)) != CUDA_SUCCESS) {
    *error = "cuMemcpyDtoH_v2（D）失败";
    return false;
  }
  return true;
}

// 逐元素比对（容差 fp32 档位）。返回不合法的元素个数。
int CompareBuffers(const std::vector<float>& actual, const std::vector<float>& expected,
                   const Tolerance& tolerance, std::string* message) {
  if (actual.size() != expected.size()) {
    *message = "长度不一致";
    return 1;
  }
  int bad = 0;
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
    const double limit = tolerance.atol + tolerance.rtol * std::fabs(want);
    if (std::fabs(got - want) > limit) {
      if (bad == 0) {
        *message = "第 " + std::to_string(i) + " 个元素超差：实际 " +
                   std::to_string(got) + "，期望 " + std::to_string(want);
      }
      ++bad;
    }
  }
  return bad;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 支持的配置 → 走本地路径
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtMatmul, SupportedFp32ConfigUsesLocalKernel) {
  Tolerance tolerance;
  if (!LoadFp32Tolerance(&tolerance)) {
    SKIP_TEST(std::string("读不到 tests/differential/tolerance.json 的 fp32 档位") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  if (ProductHandle() == nullptr) {
    SKIP_TEST("找不到（或 dlopen 失败）本项目的产物 libcublasLt.so.13");
  }
  ProductMatmulFn product_matmul = ProductMatmul();
  LaunchCountFn launch_count = ProductLaunchCount();
  if (product_matmul == nullptr || launch_count == nullptr) {
    SKIP_TEST("产物里没有 cublasLtMatmul / opencuda_gemm_fp32_launch_count");
  }
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }

  LtConfig config;
  OfficialLt official;
  std::string error;
  if (!BuildOfficialLt(config, &official, &error)) {
    SKIP_TEST(error);
  }

  const ProbeLayout lay = ResolveLayout(config.m, config.n, config.k,
                                         config.row_major, config.trans_a,
                                         config.trans_b);
  std::vector<float> a_raw;
  std::vector<float> b_raw;
  std::vector<float> log_a;
  std::vector<float> log_b;
  BuildInputs(lay, config.m, config.n, config.k, &a_raw, &b_raw, &log_a, &log_b);

  DeviceMatrices matrices;
  if (!PrepareDeviceMatrices(config, lay, a_raw, b_raw, &matrices, &error)) {
    DestroyOfficialLt(&official);
    SKIP_TEST(error);
  }

  const uint64_t before = launch_count();
  const cublasStatus_t rc = product_matmul(
      official.handle, official.desc, &config.alpha,
      reinterpret_cast<const void*>(matrices.a), official.a,
      reinterpret_cast<const void*>(matrices.b), official.b, &config.beta,
      reinterpret_cast<const void*>(matrices.c), official.c,
      reinterpret_cast<void*>(matrices.d), official.d,
      official.has_algo ? &official.algo : nullptr,
      official.workspace_size > 0 ? reinterpret_cast<void*>(official.workspace) : nullptr,
      official.workspace_size, static_cast<cudaStream_t>(0));
  const uint64_t after = launch_count();

  const DriverApi& api = GetDriver();
  api.stream_synchronize(nullptr);

  std::vector<float> actual;
  const bool read_ok = ReadBackD(matrices, &actual, &error);

  // 走的是本地路径（内核启动次数 +1）。
  EXPECT_EQ(after - before, static_cast<uint64_t>(1));
  EXPECT_EQ(static_cast<int>(rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));

  if (read_ok) {
    std::vector<float> expected;
    ReferenceGemm(lay, config.m, config.n, config.k, log_a, log_b, config.alpha,
                  config.beta, &matrices.c_host, &expected);
    std::string message;
    const int bad = CompareBuffers(actual, expected, tolerance, &message);
    if (bad != 0) {
      std::fprintf(stderr, "    [matmul] 本地路径：%d/%zu 个元素超差；首个：%s\n", bad,
                   actual.size(), message.c_str());
    }
    EXPECT_EQ(bad, 0);
  } else {
    EXPECT_TRUE(false);
    std::fprintf(stderr, "    [matmul] %s\n", error.c_str());
  }

  FreeDeviceMatrices(&matrices);
  DestroyOfficialLt(&official);
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 不支持的配置 → 原样转发
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtMatmul, UnsupportedComputeTypeIsForwardedToOfficial) {
  if (ProductHandle() == nullptr) {
    SKIP_TEST("找不到（或 dlopen 失败）本项目的产物 libcublasLt.so.13");
  }
  ProductMatmulFn product_matmul = ProductMatmul();
  LaunchCountFn launch_count = ProductLaunchCount();
  OfficialMatmulFn official_matmul = OfficialMatmul();
  if (product_matmul == nullptr || launch_count == nullptr ||
      official_matmul == nullptr) {
    SKIP_TEST("产物或改名副本里缺少必需的符号");
  }
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }

  // compute type 换成 16F → 我们的准入条件不满足 → 必须转发。
  LtConfig config;
  config.compute_type = CUBLAS_COMPUTE_16F;
  OfficialLt official;
  std::string error;
  if (!BuildOfficialLt(config, &official, &error)) {
    SKIP_TEST(error);
  }

  const ProbeLayout lay = ResolveLayout(config.m, config.n, config.k,
                                         config.row_major, config.trans_a,
                                         config.trans_b);
  std::vector<float> a_raw;
  std::vector<float> b_raw;
  std::vector<float> log_a;
  std::vector<float> log_b;
  BuildInputs(lay, config.m, config.n, config.k, &a_raw, &b_raw, &log_a, &log_b);

  DeviceMatrices matrices;
  if (!PrepareDeviceMatrices(config, lay, a_raw, b_raw, &matrices, &error)) {
    DestroyOfficialLt(&official);
    SKIP_TEST(error);
  }

  const DriverApi& api = GetDriver();
  const uint64_t before = launch_count();

  // 先跑官方那份（转发路径的目标）。
  const cublasStatus_t official_rc = official_matmul(
      official.handle, official.desc, &config.alpha,
      reinterpret_cast<const void*>(matrices.a), official.a,
      reinterpret_cast<const void*>(matrices.b), official.b, &config.beta,
      reinterpret_cast<const void*>(matrices.c), official.c,
      reinterpret_cast<void*>(matrices.d), official.d,
      official.has_algo ? &official.algo : nullptr,
      official.workspace_size > 0 ? reinterpret_cast<void*>(official.workspace) : nullptr,
      official.workspace_size, static_cast<cudaStream_t>(0));
  api.stream_synchronize(nullptr);
  std::vector<float> official_d;
  const bool official_read = ReadBackD(matrices, &official_d, &error);

  // 再跑我们那份（应当转发到官方）。
  const cublasStatus_t our_rc = product_matmul(
      official.handle, official.desc, &config.alpha,
      reinterpret_cast<const void*>(matrices.a), official.a,
      reinterpret_cast<const void*>(matrices.b), official.b, &config.beta,
      reinterpret_cast<const void*>(matrices.c), official.c,
      reinterpret_cast<void*>(matrices.d), official.d,
      official.has_algo ? &official.algo : nullptr,
      official.workspace_size > 0 ? reinterpret_cast<void*>(official.workspace) : nullptr,
      official.workspace_size, static_cast<cudaStream_t>(0));
  api.stream_synchronize(nullptr);
  const uint64_t after = launch_count();

  std::vector<float> our_d;
  const bool our_read = ReadBackD(matrices, &our_d, &error);

  // 转发路径**不会**启动我们的内核。
  EXPECT_EQ(after - before, static_cast<uint64_t>(0));
  // 返回值与官方**完全一致**（错误码也要一致，§6.2）。
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  if (official_rc == CUBLAS_STATUS_SUCCESS && official_read && our_read) {
    Tolerance tolerance;
    if (LoadFp32Tolerance(&tolerance)) {
      std::string message;
      const int bad = CompareBuffers(our_d, official_d, tolerance, &message);
      if (bad != 0) {
        std::fprintf(stderr, "    [matmul] 转发路径：%d/%zu 个元素与官方不一致；首个：%s\n",
                     bad, our_d.size(), message.c_str());
      }
      EXPECT_EQ(bad, 0);
    }
  }

  FreeDeviceMatrices(&matrices);
  DestroyOfficialLt(&official);
}

// ════════════════════════════════════════════════════════════════════════════
// 3. 不支持的 epilogue → 原样转发
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasLtMatmul, UnsupportedEpilogueIsForwardedToOfficial) {
  Tolerance tolerance;
  if (!LoadFp32Tolerance(&tolerance)) {
    SKIP_TEST(std::string("读不到 tests/differential/tolerance.json 的 fp32 档位") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  if (ProductHandle() == nullptr) {
    SKIP_TEST("找不到（或 dlopen 失败）本项目的产物 libcublasLt.so.13");
  }
  ProductMatmulFn product_matmul = ProductMatmul();
  LaunchCountFn launch_count = ProductLaunchCount();
  OfficialMatmulFn official_matmul = OfficialMatmul();
  if (product_matmul == nullptr || launch_count == nullptr ||
      official_matmul == nullptr) {
    SKIP_TEST("产物或改名副本里缺少必需的符号");
  }
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }

  // epilogue 不是 DEFAULT → 我们的准入条件不满足 → 必须转发。
  LtConfig config;
  config.epilogue = CUBLASLT_EPILOGUE_RELU;
  OfficialLt official;
  std::string error;
  if (!BuildOfficialLt(config, &official, &error)) {
    SKIP_TEST(error);
  }

  const ProbeLayout lay = ResolveLayout(config.m, config.n, config.k,
                                         config.row_major, config.trans_a,
                                         config.trans_b);
  std::vector<float> a_raw;
  std::vector<float> b_raw;
  std::vector<float> log_a;
  std::vector<float> log_b;
  BuildInputs(lay, config.m, config.n, config.k, &a_raw, &b_raw, &log_a, &log_b);

  DeviceMatrices matrices;
  if (!PrepareDeviceMatrices(config, lay, a_raw, b_raw, &matrices, &error)) {
    DestroyOfficialLt(&official);
    SKIP_TEST(error);
  }

  const DriverApi& api = GetDriver();
  const uint64_t before = launch_count();

  const cublasStatus_t official_rc = official_matmul(
      official.handle, official.desc, &config.alpha,
      reinterpret_cast<const void*>(matrices.a), official.a,
      reinterpret_cast<const void*>(matrices.b), official.b, &config.beta,
      reinterpret_cast<const void*>(matrices.c), official.c,
      reinterpret_cast<void*>(matrices.d), official.d,
      official.has_algo ? &official.algo : nullptr,
      official.workspace_size > 0 ? reinterpret_cast<void*>(official.workspace) : nullptr,
      official.workspace_size, static_cast<cudaStream_t>(0));
  api.stream_synchronize(nullptr);
  std::vector<float> official_d;
  const bool official_read = ReadBackD(matrices, &official_d, &error);

  const cublasStatus_t our_rc = product_matmul(
      official.handle, official.desc, &config.alpha,
      reinterpret_cast<const void*>(matrices.a), official.a,
      reinterpret_cast<const void*>(matrices.b), official.b, &config.beta,
      reinterpret_cast<const void*>(matrices.c), official.c,
      reinterpret_cast<void*>(matrices.d), official.d,
      official.has_algo ? &official.algo : nullptr,
      official.workspace_size > 0 ? reinterpret_cast<void*>(official.workspace) : nullptr,
      official.workspace_size, static_cast<cudaStream_t>(0));
  api.stream_synchronize(nullptr);
  const uint64_t after = launch_count();

  std::vector<float> our_d;
  const bool our_read = ReadBackD(matrices, &our_d, &error);

  EXPECT_EQ(after - before, static_cast<uint64_t>(0));
  EXPECT_EQ(static_cast<int>(our_rc), static_cast<int>(official_rc));

  if (official_rc == CUBLAS_STATUS_SUCCESS && official_read && our_read) {
    std::string message;
    const int bad = CompareBuffers(our_d, official_d, tolerance, &message);
    if (bad != 0) {
      std::fprintf(stderr, "    [matmul] ReLU epilogue 转发路径：%d/%zu 个元素与官方不一致；首个：%s\n",
                   bad, our_d.size(), message.c_str());
    }
    EXPECT_EQ(bad, 0);
  }

  FreeDeviceMatrices(&matrices);
  DestroyOfficialLt(&official);
}
