// OpenCuda · 单元测试 · 自写 fp32 GEMM 内核
//
// 任务：T-m2-gemm-fp32 · SA-0019
//
// ── 本文件测什么 ────────────────────────────────────────────────────────────
//
// **内核自己算得对不对**（AGENTS.md §9.1：单元测试要能证明内核自己算得对，
// 差分测试才有意义 —— 两侧一致 ≠ 结果正确）。
//
// 判据：与**主机 CPU 参考实现**逐元素比对（容差 fp32 档位）。
// 参考实现的布局 / 下标 / 输入构造是**从验收探针
// tests/differential/lib/probe_cublas.py 抄来的**（见 gemm_reference.h）。
//
// ── 覆盖的组合 ──────────────────────────────────────────────────────────────
//
//   * 行主序 / 列主序
//   * trans_a = N / T
//   * trans_b = N / T
//   * 非对齐尺寸（17×33×65 —— 官方路径的形状里有这种）
//   * alpha == 0（**不读 A/B**）
//   * beta  == 0（**不读 C**）
//   * C == D（in-place）
//
// ⚠️ **容差只有一份**（AGENTS.md §9.2）：从
//    tests/differential/tolerance.json 的 models.cublas_lt_gemm.fp32 现场读，
//    不在测试里另写一份数字。

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "kernels/cuda_driver_test_support.h"
#include "kernels/gemm_reference.h"
#include "kernels/gemm_tolerance.h"
#include "kernels/gemm_launcher.h"
#include "test_framework.h"

namespace {

using opencuda::kernel_test::BuildInputs;
using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;
using opencuda::kernel_test::ProbeLayout;
using opencuda::kernel_test::ReferenceGemm;
using opencuda::kernel_test::ResolveLayout;
using opencuda::kernel_test::StoredIndex;

// ── 容差：从唯一的那份文件里读 ─────────────────────────────────────────────
//
// 见 kernels/gemm_tolerance.h 的说明（为什么要现场读、不要写死）。
using opencuda::kernel_test::LoadFp32Tolerance;
using opencuda::kernel_test::Tolerance;

// ── 一个 GEMM 用例 ──────────────────────────────────────────────────────────
struct GemmCase {
  int m = 0;
  int n = 0;
  int k = 0;
  bool row_major = true;
  bool trans_a = false;
  bool trans_b = false;
  float alpha = 1.0f;
  float beta = 0.0f;
  bool in_place = false;      // C 与 D 是同一个指针
  bool poison_a_b = false;    // A/B 填 NaN（验证 alpha == 0 时不读 A/B）
  bool poison_c = false;      // C 填 NaN（验证 beta == 0 时不读 C）
};

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

// 运行一个用例，把 D 的存储矩阵读回 host。
//
// 返回 false → 出错（error 里是原因）。
bool RunCase(const GemmCase& item, std::vector<float>* d_out,
             std::string* error) {
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    *error = "CUDA 驱动不可用";
    return false;
  }

  const ProbeLayout lay = ResolveLayout(item.m, item.n, item.k, item.row_major,
                                        item.trans_a, item.trans_b);
  std::vector<float> a_raw;
  std::vector<float> b_raw;
  std::vector<float> log_a;
  std::vector<float> log_b;
  BuildInputs(lay, item.m, item.n, item.k, &a_raw, &b_raw, &log_a, &log_b);
  if (item.poison_a_b) {
    for (float& value : a_raw) {
      value = kNaN;
    }
    for (float& value : b_raw) {
      value = kNaN;
    }
  }

  // C 的存储矩阵：确定性内容（poison 时全是 NaN）。
  const size_t c_count = static_cast<size_t>(lay.c_rows) * lay.c_cols;
  const size_t d_count = static_cast<size_t>(lay.d_rows) * lay.d_cols;
  std::vector<float> c_raw(c_count, 0.0f);
  for (size_t i = 0; i < c_count; ++i) {
    c_raw[i] = item.poison_c ? kNaN : opencuda::kernel_test::Element(static_cast<int>(i) + 7);
  }

  // 设备内存。
  CUdeviceptr d_a = 0;
  CUdeviceptr d_b = 0;
  CUdeviceptr d_cd = 0;
  const size_t cd_count = item.in_place ? (c_count > d_count ? c_count : d_count)
                                        : (c_count + d_count);
  if (api.mem_alloc_v2(&d_a, a_raw.size() * sizeof(float)) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&d_b, b_raw.size() * sizeof(float)) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&d_cd, cd_count * sizeof(float)) != CUDA_SUCCESS) {
    *error = "cuMemAlloc_v2 失败";
    return false;
  }
  if (api.memcpy_htod_v2(d_a, a_raw.data(), a_raw.size() * sizeof(float)) != CUDA_SUCCESS ||
      api.memcpy_htod_v2(d_b, b_raw.data(), b_raw.size() * sizeof(float)) != CUDA_SUCCESS) {
    *error = "cuMemcpyHtoD_v2（A/B）失败";
    return false;
  }

  // C 与 D 在设备上的位置。
  //
  // ⚠️ **偏移量必须按字节算**：CUdeviceptr 是**字节地址**，
  //    d_cd + c_count（元素个数）会指到元素 c_count/4 上 → C 与 D 重叠
  //    → 内核写 D 时踩掉了 C 的内容 → 结果随机错（实测踩过）。
  CUdeviceptr d_c = d_cd;
  CUdeviceptr d_d =
      item.in_place ? d_cd : (d_cd + c_count * sizeof(float));
  if (api.memcpy_htod_v2(d_c, c_raw.data(), c_count * sizeof(float)) != CUDA_SUCCESS) {
    *error = "cuMemcpyHtoD_v2（C）失败";
    return false;
  }
  // D 先填成哨兵值：内核若没写进去，测出来就不是期望值。
  //
  // ⚠️ **in-place 时不能写哨兵** —— C 与 D 是同一块内存，写哨兵就把 C 覆盖了
  //    → 算出来的 D 会带着哨兵值（实测踩过）。
  if (!item.in_place) {
    const std::vector<float> sentinel(d_count, -987654.0f);
    if (api.memcpy_htod_v2(d_d, sentinel.data(), d_count * sizeof(float)) !=
        CUDA_SUCCESS) {
      *error = "cuMemcpyHtoD_v2（D 哨兵）失败";
      return false;
    }
  }

  opencuda::kernels::GemmProblem problem;
  problem.a = reinterpret_cast<const void*>(d_a);
  problem.b = reinterpret_cast<const void*>(d_b);
  problem.c = reinterpret_cast<const void*>(d_c);
  problem.d = reinterpret_cast<void*>(d_d);
  problem.m = item.m;
  problem.n = item.n;
  problem.k = item.k;
  problem.lda = lay.a_ld;
  problem.ldb = lay.b_ld;
  problem.ldc = lay.c_ld;
  problem.ldd = lay.d_ld;
  problem.trans_a = item.trans_a;
  problem.trans_b = item.trans_b;
  problem.row_major_a = lay.order == CUBLASLT_ORDER_ROW;
  problem.row_major_b = lay.order == CUBLASLT_ORDER_ROW;
  problem.row_major_c = lay.order == CUBLASLT_ORDER_ROW;
  problem.row_major_d = lay.order == CUBLASLT_ORDER_ROW;
  problem.alpha = item.alpha;
  problem.beta = item.beta;
  problem.stream = nullptr;   // 默认流

  const int rc = opencuda::kernels::LaunchGemmFp32(problem);
  if (rc != 0) {
    *error = "LaunchGemmFp32 返回 " + std::to_string(rc);
    return false;
  }
  if (api.stream_synchronize(nullptr) != CUDA_SUCCESS) {
    *error = "cuStreamSynchronize 失败";
    return false;
  }

  d_out->assign(d_count, 0.0f);
  if (api.memcpy_dtoh_v2(d_out->data(), d_d, d_count * sizeof(float)) != CUDA_SUCCESS) {
    *error = "cuMemcpyDtoH_v2（D）失败";
    return false;
  }

  api.mem_free_v2(d_a);
  api.mem_free_v2(d_b);
  api.mem_free_v2(d_cd);
  return true;
}

// 逐元素比对（容差 fp32 档位）。
//
// 返回不合法的元素个数；第一个错元素的信息写进 message。
int CompareWithReference(const std::vector<float>& actual,
                         const std::vector<float>& expected,
                         const Tolerance& tolerance, std::string* message) {
  if (actual.size() != expected.size()) {
    *message = "长度不一致";
    return 1;
  }
  int bad = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double got = actual[i];
    const double want = expected[i];
    if (std::isnan(got) != std::isnan(want)) {
      if (bad == 0) {
        *message = "第 " + std::to_string(i) + " 个元素 NaN 不一致（实际 " +
                   std::to_string(got) + "，期望 " + std::to_string(want) + "）";
      }
      ++bad;
      continue;
    }
    if (std::isnan(got)) {
      continue;   // 两边都是 NaN → 视为一致
    }
    const double limit = tolerance.atol + tolerance.rtol * std::fabs(want);
    if (std::fabs(got - want) > limit) {
      if (bad == 0) {
        *message = "第 " + std::to_string(i) + " 个元素超差：实际 " +
                   std::to_string(got) + "，期望 " + std::to_string(want) +
                   "，容差 " + std::to_string(limit);
      }
      ++bad;
    }
  }
  return bad;
}

// 跑一个用例并断言与参考一致。
void ExpectMatchesReference(const GemmCase& item, const char* what) {
  Tolerance tolerance;
  if (!LoadFp32Tolerance(&tolerance)) {
    SKIP_TEST(std::string("读不到 tests/differential/tolerance.json 的 fp32 档位（不另写一份容差）") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }

  std::vector<float> actual;
  std::string error;
  if (!RunCase(item, &actual, &error)) {
    EXPECT_TRUE(false);
    std::fprintf(stderr, "    [gemm] %s：%s\n", what, error.c_str());
    return;
  }

  // 参考值。
  const ProbeLayout lay = ResolveLayout(item.m, item.n, item.k, item.row_major,
                                        item.trans_a, item.trans_b);
  std::vector<float> a_raw;
  std::vector<float> b_raw;
  std::vector<float> log_a;
  std::vector<float> log_b;
  BuildInputs(lay, item.m, item.n, item.k, &a_raw, &b_raw, &log_a, &log_b);
  std::vector<float> c_raw(static_cast<size_t>(lay.c_rows) * lay.c_cols, 0.0f);
  for (size_t i = 0; i < c_raw.size(); ++i) {
    c_raw[i] = item.poison_c ? kNaN : opencuda::kernel_test::Element(static_cast<int>(i) + 7);
  }
  std::vector<float> expected;
  ReferenceGemm(lay, item.m, item.n, item.k, log_a, log_b, item.alpha, item.beta,
                &c_raw, &expected);

  std::string message;
  const int bad = CompareWithReference(actual, expected, tolerance, &message);
  if (bad != 0) {
    std::fprintf(stderr, "    [gemm] %s：%d/%zu 个元素超差；首个：%s\n", what, bad,
                 actual.size(), message.c_str());
  }
  EXPECT_EQ(bad, 0);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. 行主序
// ════════════════════════════════════════════════════════════════════════════

TEST(GemmKernel, RowMajorNoTranspose) {
  GemmCase item;
  item.m = 64;
  item.n = 48;
  item.k = 32;
  item.row_major = true;
  item.alpha = 1.5f;
  item.beta = 0.25f;
  ExpectMatchesReference(item, "row-major / 无转置");
}

TEST(GemmKernel, RowMajorTransposeA) {
  GemmCase item;
  item.m = 64;
  item.n = 48;
  item.k = 32;
  item.row_major = true;
  item.trans_a = true;
  item.alpha = 1.5f;
  item.beta = 0.25f;
  ExpectMatchesReference(item, "row-major / transA");
}

TEST(GemmKernel, RowMajorTransposeB) {
  GemmCase item;
  item.m = 64;
  item.n = 48;
  item.k = 32;
  item.row_major = true;
  item.trans_b = true;
  item.alpha = 1.5f;
  item.beta = 0.25f;
  ExpectMatchesReference(item, "row-major / transB");
}

TEST(GemmKernel, RowMajorTransposeBoth) {
  GemmCase item;
  item.m = 40;
  item.n = 24;
  item.k = 16;
  item.row_major = true;
  item.trans_a = true;
  item.trans_b = true;
  item.alpha = -0.75f;
  item.beta = 0.5f;
  ExpectMatchesReference(item, "row-major / transA+transB");
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 列主序（**最容易写反下标**的一组）
// ════════════════════════════════════════════════════════════════════════════

TEST(GemmKernel, ColumnMajorNoTranspose) {
  GemmCase item;
  item.m = 64;
  item.n = 48;
  item.k = 32;
  item.row_major = false;
  item.alpha = 1.5f;
  item.beta = 0.25f;
  ExpectMatchesReference(item, "col-major / 无转置");
}

TEST(GemmKernel, ColumnMajorTransposeA) {
  GemmCase item;
  item.m = 64;
  item.n = 48;
  item.k = 32;
  item.row_major = false;
  item.trans_a = true;
  item.alpha = 1.5f;
  item.beta = 0.25f;
  ExpectMatchesReference(item, "col-major / transA");
}

TEST(GemmKernel, ColumnMajorTransposeB) {
  GemmCase item;
  item.m = 64;
  item.n = 48;
  item.k = 32;
  item.row_major = false;
  item.trans_b = true;
  item.alpha = 1.5f;
  item.beta = 0.25f;
  ExpectMatchesReference(item, "col-major / transB");
}

TEST(GemmKernel, ColumnMajorTransposeBoth) {
  GemmCase item;
  item.m = 40;
  item.n = 24;
  item.k = 16;
  item.row_major = false;
  item.trans_a = true;
  item.trans_b = true;
  item.alpha = -0.75f;
  item.beta = 0.5f;
  ExpectMatchesReference(item, "col-major / transA+transB");
}

// ════════════════════════════════════════════════════════════════════════════
// 3. 非对齐尺寸（官方路径的形状里有 17×33×65 这种）
// ════════════════════════════════════════════════════════════════════════════

TEST(GemmKernel, OddSizesRowMajor) {
  GemmCase item;
  item.m = 17;
  item.n = 33;
  item.k = 65;
  item.row_major = true;
  item.alpha = 1.0f;
  item.beta = 0.5f;
  ExpectMatchesReference(item, "非对齐尺寸 / 行主序");
}

TEST(GemmKernel, OddSizesColumnMajor) {
  GemmCase item;
  item.m = 17;
  item.n = 33;
  item.k = 65;
  item.row_major = false;
  item.alpha = 1.0f;
  item.beta = 0.5f;
  ExpectMatchesReference(item, "非对齐尺寸 / 列主序");
}

TEST(GemmKernel, OddSizesCrossTileBoundary) {
  // m 跨过 128 的 tile 边界、n 也跨过 → 每个 block 的边界裁剪都要对。
  GemmCase item;
  item.m = 129;
  item.n = 131;
  item.k = 7;
  item.row_major = true;
  item.trans_a = true;
  item.alpha = 0.5f;
  item.beta = 1.5f;
  ExpectMatchesReference(item, "跨 tile 边界的非对齐尺寸");
}

// ════════════════════════════════════════════════════════════════════════════
// 4. BLAS 的两个「不读」约定
// ════════════════════════════════════════════════════════════════════════════

TEST(GemmKernel, AlphaZeroDoesNotReadAOrB) {
  // A / B 全是 NaN → 结果必须仍然是 beta * C（有限值）。
  GemmCase item;
  item.m = 32;
  item.n = 24;
  item.k = 16;
  item.row_major = true;
  item.alpha = 0.0f;
  item.beta = 2.0f;
  item.poison_a_b = true;
  ExpectMatchesReference(item, "alpha == 0（不读 A/B）");
}

TEST(GemmKernel, BetaZeroDoesNotReadC) {
  // C 全是 NaN → 结果必须仍然是 alpha * A * B（有限值）。
  GemmCase item;
  item.m = 32;
  item.n = 24;
  item.k = 16;
  item.row_major = false;
  item.alpha = 1.25f;
  item.beta = 0.0f;
  item.poison_c = true;
  ExpectMatchesReference(item, "beta == 0（不读 C）");
}

// ════════════════════════════════════════════════════════════════════════════
// 5. in-place（C 与 D 同一个指针）
// ════════════════════════════════════════════════════════════════════════════

TEST(GemmKernel, InPlaceCEqualsD) {
  GemmCase item;
  item.m = 48;
  item.n = 36;
  item.k = 24;
  item.row_major = true;
  item.alpha = 1.0f;
  item.beta = 0.75f;
  item.in_place = true;
  ExpectMatchesReference(item, "in-place（C == D）");
}

TEST(GemmKernel, InPlaceCEqualsDColumnMajor) {
  GemmCase item;
  item.m = 48;
  item.n = 36;
  item.k = 24;
  item.row_major = false;
  item.alpha = 1.0f;
  item.beta = 0.75f;
  item.in_place = true;
  ExpectMatchesReference(item, "in-place / 列主序（C == D）");
}

// ════════════════════════════════════════════════════════════════════════════
// 6. **聚合量**的精度（补偿求和的回归锁）
// ════════════════════════════════════════════════════════════════════════════
//
// 为什么单元素比对**抓不住**累加误差：
//
//   单个元素的相对误差 ~ sqrt(k) * eps = 3.8e-6（k=4096）→ **小于**档位的
//   rtol=1e-5 → 逐元素比对**看不出来**。
//   真正打爆容差的是**聚合量**：各元素的误差随机同号累加 →
//     |Σ 误差| ~ sqrt(m*n) * 单元素误差。
//   差分框架比的正是 out_sum / out_mean / out_max_abs（probe_cublas.py 的
//   _stat()），所以这里也按**聚合量**比。
//
// 这个用例的形状（m=4096, n=1, k=4096）与差分用例的 gemv_fp32_4096x1 完全一致，
// 输入也来自同一份 build_inputs()（probe_cublas.py 的 _element()）——
// 实测：**朴素顺序累加**在这里 out_sum 偏 22.5（档位限 1.538 → 超 14 倍），
// 官方（分层归约）的结果是正确舍入值 → 补偿求和后我们与官方**逐位一致**。
//
// 判据：我们的 out_sum 与 **float64 精确参考**的差必须落在同一档位内。
// （比官方更严：官方与精确参考的差是 0.78 ours 必须也在同一量级。）
TEST(GemmKernel, AggregateSumStaysWithinFp32Tolerance) {
  Tolerance tolerance;
  if (!LoadFp32Tolerance(&tolerance)) {
    SKIP_TEST(std::string("读不到 tests/differential/tolerance.json 的 fp32 档位") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }

  GemmCase item;
  item.m = 4096;
  item.n = 1;
  item.k = 4096;
  item.row_major = true;
  item.alpha = 1.0f;
  item.beta = 0.0f;

  std::vector<float> actual;
  std::string error;
  if (!RunCase(item, &actual, &error)) {
    EXPECT_TRUE(false);
    std::fprintf(stderr, "    [gemm] 聚合量用例：%s\n", error.c_str());
    return;
  }

  // float64 精确参考（与 probe_cublas.py 的 math.fsum 同构：逐元素 fsum）。
  const ProbeLayout lay = ResolveLayout(item.m, item.n, item.k, item.row_major,
                                        item.trans_a, item.trans_b);
  std::vector<float> a_raw;
  std::vector<float> b_raw;
  std::vector<float> log_a;
  std::vector<float> log_b;
  BuildInputs(lay, item.m, item.n, item.k, &a_raw, &b_raw, &log_a, &log_b);

  double reference_sum = 0.0;
  for (int i = 0; i < item.m; ++i) {
    double s = 0.0;
    for (int p = 0; p < item.k; ++p) {
      s += static_cast<double>(log_a[static_cast<size_t>(i) * item.k + p]) *
           static_cast<double>(log_b[static_cast<size_t>(p) * item.n]);
    }
    reference_sum += s;
  }
  double our_sum = 0.0;
  double our_max_abs = 0.0;
  for (size_t i = 0; i < actual.size(); ++i) {
    our_sum += static_cast<double>(actual[i]);
    if (std::fabs(static_cast<double>(actual[i])) > our_max_abs) {
      our_max_abs = std::fabs(static_cast<double>(actual[i]));
    }
  }

  const double sum_limit = tolerance.atol + tolerance.rtol * std::fabs(reference_sum);
  const double sum_diff = std::fabs(our_sum - reference_sum);
  if (sum_diff > sum_limit) {
    std::fprintf(stderr,
                 "    [gemm] out_sum 超差：我们的 %.6f，float64 参考 %.6f，差 %.6f，限 %.6f\n",
                 our_sum, reference_sum, sum_diff, sum_limit);
  }
  EXPECT_TRUE(sum_diff <= sum_limit);

  // out_max_abs 也比一下（差分框架的另一个检查项）。
  double reference_max_abs = 0.0;
  for (int i = 0; i < item.m; ++i) {
    double s = 0.0;
    for (int p = 0; p < item.k; ++p) {
      s += static_cast<double>(log_a[static_cast<size_t>(i) * item.k + p]) *
           static_cast<double>(log_b[static_cast<size_t>(p) * item.n]);
    }
    if (std::fabs(s) > reference_max_abs) {
      reference_max_abs = std::fabs(s);
    }
  }
  const double max_limit = tolerance.atol + tolerance.rtol * reference_max_abs;
  EXPECT_TRUE(std::fabs(our_max_abs - reference_max_abs) <= max_limit);
}

// ════════════════════════════════════════════════════════════════════════════
// 7. 启动器的错误语义
// ════════════════════════════════════════════════════════════════════════════
// 没有当前上下文 → 返回 kGemmNoContext（上层据此转发放行），**不是** 0。
//
// ⚠️ 实测（CUDA 13.0）：cuCtxSetCurrent(nullptr) 返回 SUCCESS，并且之后
//    cuCtxGetCurrent 读回 NULL；再 cuCtxSetCurrent(原上下文) 就能恢复。
//    所以这个用例可以**在同进程里**做（不需要 fork —— CUDA 在 fork 之后
//    的行为是未定义的，不能那样用）。
TEST(GemmKernel, NoCurrentContextIsReported) {
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }
  const DriverApi& api = GetDriver();
  CUcontext saved = nullptr;
  if (api.ctx_get_current(&saved) != CUDA_SUCCESS || saved == nullptr) {
    SKIP_TEST("读不到当前上下文");
  }

  // 清空当前上下文。
  if (api.ctx_set_current(nullptr) != CUDA_SUCCESS) {
    SKIP_TEST("cuCtxSetCurrent(nullptr) 失败（当前驱动的行为与预期不符）");
  }
  CUcontext current = nullptr;
  const bool cleared = api.ctx_get_current(&current) == CUDA_SUCCESS && current == nullptr;

  opencuda::kernels::GemmProblem problem;
  problem.m = 4;
  problem.n = 4;
  problem.k = 4;
  const int rc = opencuda::kernels::LaunchGemmFp32(problem);

  // 恢复上下文（后面的用例还要用）。
  api.ctx_set_current(saved);

  EXPECT_TRUE(cleared);
  EXPECT_EQ(rc, opencuda::kernels::kGemmNoContext);
}
