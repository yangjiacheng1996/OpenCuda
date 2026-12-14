// OpenCuda · 单元测试 · cuDNN「自己算卷积」的**真跑 GPU** 那一半
//
// 任务：T-m3-cudnn-conv-own · SA-0029
//
// ── 这个文件测什么 ──────────────────────────────────────────────────────────
//
// test_cudnn_conv_plan.cc 证明的是「**下标公式**对」（纯 CPU 逻辑）。
// 本文件证明的是「**GPU 上真的算对了**」：
//
//   1. im2col **内核本身**的输出与 CPU 版 im2col 逐元素一致
//      （把内核的下标错误与 GEMM 的错误**分开**定位）；
//   2. 「im2col + GEMM」整条链的输出与 CPU 参考一致
//      （这正是 cudnn_conv_exec.cc 在生产路径上做的事）；
//   3. 缓冲区缓存的「换块」路径不会算错（先小后大）。
//
// ── 为什么这是**单元测试**而不是差分测试 ────────────────────────────────────
//
//   * 它**不碰官方 cuDNN**：只用驱动 API 分配内存、跑我们自己的内核；
//   * 它**不替换任何官方库**（那是 PM 的排他权）；
//   * 判据是「与 CPU 参考一致」，不是「与官方一致」。
// → 完全落在「可以自己跑」的范围内。
//
// ── 容差 ─────────────────────────────────────────────────────────────────────
//
// GPU 侧的 GEMM 用的是 **Kahan 补偿求和**，CPU 参考用的是朴素顺序累加 →
// 两者**不会逐位相同**（Kahan 更准）。所以这里用 fp32 档位的容差，
// 且**现场从 tests/differential/tolerance.json 读**（不另写一份数字，
// 见 AGENTS.md §9.2 与 kernels/gemm_tolerance.h 的说明）。

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "cudnn_conv_reference.h"
#include "kernels/cuda_driver_test_support.h"
#include "kernels/gemm_launcher.h"
#include "kernels/gemm_tolerance.h"
#include "kernels/im2col_launcher.h"
#include "libcudart/cudnn/cudnn_conv_plan.h"
#include "test_framework.h"

namespace {

using opencuda::cudnn_test::ConvRandomValues;
using opencuda::cudnn_test::ConvShape;
using opencuda::cudnn_test::OfficialOutputSize;
using opencuda::cudnn_test::ReferenceDirectConv;
using opencuda::cudnn_test::ReferenceIm2Col;
using opencuda::cudnn_test::ReferenceIm2ColThenGemm;

using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;
using opencuda::kernel_test::LoadFp32Tolerance;
using opencuda::kernel_test::Tolerance;

// 逐元素比对（fp32 档位）。返回不合法的元素个数。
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
        *message = "第 " + std::to_string(i) + " 个元素 NaN 不一致";
      }
      ++bad;
      continue;
    }
    if (std::isnan(got)) {
      continue;
    }
    const double limit = tolerance.atol + tolerance.rtol * std::fabs(want);
    if (std::fabs(got - want) > limit) {
      if (bad == 0) {
        *message = "第 " + std::to_string(i) + " 个元素超差：实际 " +
                   std::to_string(got) + "，期望 " + std::to_string(want) + "，限 " +
                   std::to_string(limit);
      }
      ++bad;
    }
  }
  return bad;
}

// 在 GPU 上跑一次 im2col，把 col 读回 host。
bool RunIm2ColOnGpu(const ConvShape& shape, const std::vector<float>& x, int64_t batch,
                    std::vector<float>* col_out, std::string* error) {
  const DriverApi& api = GetDriver();
  const opencuda::cudnn::ConvPlan plan = opencuda::cudnn_test::MakePlanFromShape(shape);

  CUdeviceptr d_x = 0;
  if (api.mem_alloc_v2(&d_x, x.size() * sizeof(float)) != CUDA_SUCCESS) {
    *error = "cuMemAlloc_v2（X）失败";
    return false;
  }
  if (api.memcpy_htod_v2(d_x, x.data(), x.size() * sizeof(float)) != CUDA_SUCCESS) {
    *error = "cuMemcpyHtoD_v2（X）失败";
    api.mem_free_v2(d_x);
    return false;
  }

  // 用**生产路径同一个**缓冲区分配器（顺带测它的缓存）。
  void* col = nullptr;
  const size_t col_bytes = static_cast<size_t>(plan.j() * plan.pq() * sizeof(float));
  const int rc = opencuda::kernels::AcquireIm2ColBuffer(col_bytes, &col);
  if (rc != 0) {
    *error = "AcquireIm2ColBuffer 返回 " + std::to_string(rc);
    api.mem_free_v2(d_x);
    return false;
  }

  opencuda::kernels::Im2ColProblem problem;
  problem.x = reinterpret_cast<const float*>(d_x);
  problem.col = static_cast<float*>(col);
  problem.c_count = static_cast<int>(shape.c);
  problem.h_size = static_cast<int>(shape.h);
  problem.w_size = static_cast<int>(shape.wid);
  problem.r_size = static_cast<int>(shape.r);
  problem.s_size = static_cast<int>(shape.s);
  problem.p_size = static_cast<int>(shape.p);
  problem.q_size = static_cast<int>(shape.q);
  problem.stride_h = static_cast<int>(shape.sh);
  problem.stride_w = static_cast<int>(shape.sw);
  problem.pad_h = static_cast<int>(shape.ph);
  problem.pad_w = static_cast<int>(shape.pw);
  problem.dilation_h = 1;
  problem.dilation_w = 1;
  problem.batch_index = static_cast<int>(batch);

  const int launch_rc = opencuda::kernels::LaunchIm2Col(problem, nullptr);
  if (launch_rc != 0) {
    *error = "LaunchIm2Col 返回 " + std::to_string(launch_rc);
    opencuda::kernels::ReleaseIm2ColBuffer(col);
    api.mem_free_v2(d_x);
    return false;
  }
  if (api.stream_synchronize(nullptr) != CUDA_SUCCESS) {
    *error = "cuStreamSynchronize 失败";
    opencuda::kernels::ReleaseIm2ColBuffer(col);
    api.mem_free_v2(d_x);
    return false;
  }

  col_out->assign(static_cast<size_t>(plan.j() * plan.pq()), 0.0f);
  if (api.memcpy_dtoh_v2(col_out->data(), reinterpret_cast<CUdeviceptr>(col),
                          col_out->size() * sizeof(float)) != CUDA_SUCCESS) {
    *error = "cuMemcpyDtoH_v2（col）失败";
    opencuda::kernels::ReleaseIm2ColBuffer(col);
    api.mem_free_v2(d_x);
    return false;
  }

  opencuda::kernels::ReleaseIm2ColBuffer(col);
  api.mem_free_v2(d_x);
  return true;
}

// 在 GPU 上跑一次完整的「im2col + GEMM」卷积（**与生产路径同构**）。
bool RunConvOnGpu(const ConvShape& shape, const std::vector<float>& x,
                   const std::vector<float>& w, const std::vector<float>& y_old,
                   std::vector<float>* y_out, std::string* error) {
  const DriverApi& api = GetDriver();
  const opencuda::cudnn::ConvPlan plan = opencuda::cudnn_test::MakePlanFromShape(shape);
  const size_t y_count = static_cast<size_t>(shape.n * shape.k * shape.p * shape.q);

  CUdeviceptr d_x = 0;
  CUdeviceptr d_w = 0;
  CUdeviceptr d_y = 0;
  if (api.mem_alloc_v2(&d_x, x.size() * sizeof(float)) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&d_w, w.size() * sizeof(float)) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&d_y, y_count * sizeof(float)) != CUDA_SUCCESS) {
    *error = "cuMemAlloc_v2 失败";
    return false;
  }
  if (api.memcpy_htod_v2(d_x, x.data(), x.size() * sizeof(float)) != CUDA_SUCCESS ||
      api.memcpy_htod_v2(d_w, w.data(), w.size() * sizeof(float)) != CUDA_SUCCESS ||
      api.memcpy_htod_v2(d_y, y_old.data(), y_count * sizeof(float)) != CUDA_SUCCESS) {
    *error = "cuMemcpyHtoD_v2 失败";
    api.mem_free_v2(d_x);
    api.mem_free_v2(d_w);
    api.mem_free_v2(d_y);
    return false;
  }

  void* col = nullptr;
  const size_t col_bytes = static_cast<size_t>(plan.j() * plan.pq() * sizeof(float));
  const int rc = opencuda::kernels::AcquireIm2ColBuffer(col_bytes, &col);
  if (rc != 0) {
    *error = "AcquireIm2ColBuffer 返回 " + std::to_string(rc);
    api.mem_free_v2(d_x);
    api.mem_free_v2(d_w);
    api.mem_free_v2(d_y);
    return false;
  }

  bool ok = true;
  std::string failure;
  for (int64_t batch = 0; batch < shape.n && ok; ++batch) {
    opencuda::kernels::Im2ColProblem im2col;
    im2col.x = reinterpret_cast<const float*>(d_x);
    im2col.col = static_cast<float*>(col);
    im2col.c_count = static_cast<int>(shape.c);
    im2col.h_size = static_cast<int>(shape.h);
    im2col.w_size = static_cast<int>(shape.wid);
    im2col.r_size = static_cast<int>(shape.r);
    im2col.s_size = static_cast<int>(shape.s);
    im2col.p_size = static_cast<int>(shape.p);
    im2col.q_size = static_cast<int>(shape.q);
    im2col.stride_h = static_cast<int>(shape.sh);
    im2col.stride_w = static_cast<int>(shape.sw);
    im2col.pad_h = static_cast<int>(shape.ph);
    im2col.pad_w = static_cast<int>(shape.pw);
    im2col.dilation_h = 1;
    im2col.dilation_w = 1;
    im2col.batch_index = static_cast<int>(batch);

    const int im2col_rc = opencuda::kernels::LaunchIm2Col(im2col, nullptr);
    if (im2col_rc != 0) {
      ok = false;
      failure = "LaunchIm2Col 返回 " + std::to_string(im2col_rc);
      break;
    }

    opencuda::kernels::GemmProblem gemm;
    gemm.a = reinterpret_cast<const void*>(d_w);
    gemm.b = col;
    gemm.c = reinterpret_cast<const void*>(d_y + batch * shape.k * shape.p * shape.q *
                                                          sizeof(float));
    gemm.d = reinterpret_cast<void*>(d_y + batch * shape.k * shape.p * shape.q *
                                                 sizeof(float));
    gemm.m = static_cast<int>(shape.k);
    gemm.n = static_cast<int>(shape.p * shape.q);
    gemm.k = static_cast<int>(plan.j());
    gemm.lda = static_cast<int>(plan.j());
    gemm.ldb = static_cast<int>(shape.p * shape.q);
    gemm.ldc = static_cast<int>(shape.p * shape.q);
    gemm.ldd = static_cast<int>(shape.p * shape.q);
    gemm.trans_a = false;
    gemm.trans_b = false;
    gemm.row_major_a = true;
    gemm.row_major_b = true;
    gemm.row_major_c = true;
    gemm.row_major_d = true;
    gemm.alpha = shape.alpha;
    gemm.beta = shape.beta;
    gemm.stream = nullptr;

    const int gemm_rc = opencuda::kernels::LaunchGemmFp32(gemm);
    if (gemm_rc != 0) {
      ok = false;
      failure = "LaunchGemmFp32 返回 " + std::to_string(gemm_rc);
      break;
    }
  }
  opencuda::kernels::ReleaseIm2ColBuffer(col);

  if (!ok) {
    *error = failure;
    api.mem_free_v2(d_x);
    api.mem_free_v2(d_w);
    api.mem_free_v2(d_y);
    return false;
  }
  if (api.stream_synchronize(nullptr) != CUDA_SUCCESS) {
    *error = "cuStreamSynchronize 失败";
    api.mem_free_v2(d_x);
    api.mem_free_v2(d_w);
    api.mem_free_v2(d_y);
    return false;
  }

  y_out->assign(y_count, 0.0f);
  if (api.memcpy_dtoh_v2(y_out->data(), d_y, y_count * sizeof(float)) != CUDA_SUCCESS) {
    *error = "cuMemcpyDtoH_v2（Y）失败";
    api.mem_free_v2(d_x);
    api.mem_free_v2(d_w);
    api.mem_free_v2(d_y);
    return false;
  }

  api.mem_free_v2(d_x);
  api.mem_free_v2(d_w);
  api.mem_free_v2(d_y);
  return true;
}

// 一个可复用的卷积用例。
struct ConvCase {
  ConvShape shape;
  uint64_t seed = 1;
};

// 跑一个用例：先单独比 im2col，再比整条链。
void ExpectMatchesReference(const ConvCase& item, const char* what) {
  Tolerance tolerance;
  if (!LoadFp32Tolerance(&tolerance)) {
    SKIP_TEST(std::string("读不到 tests/differential/tolerance.json 的 fp32 档位（不另写一份容差）") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }
  const ConvShape& shape = item.shape;

  const std::vector<float> x = ConvRandomValues(
      static_cast<size_t>(shape.n * shape.c * shape.h * shape.wid), item.seed);
  const std::vector<float> w = ConvRandomValues(
      static_cast<size_t>(shape.k * shape.c * shape.r * shape.s), item.seed + 1);
  const std::vector<float> y_old = ConvRandomValues(
      static_cast<size_t>(shape.n * shape.k * shape.p * shape.q), item.seed + 2);

  // ── ① im2col 内核单独比 ────────────────────────────────────────────────
  std::vector<float> col_actual;
  std::string error;
  if (!RunIm2ColOnGpu(shape, x, 0, &col_actual, &error)) {
    EXPECT_TRUE(false);
    std::fprintf(stderr, "    [im2col] %s：%s\n", what, error.c_str());
    return;
  }
  const std::vector<float> col_expected = ReferenceIm2Col(x, shape, 0);
  std::string message;
  int bad = CompareWithReference(col_actual, col_expected, tolerance, &message);
  if (bad != 0) {
    std::fprintf(stderr, "    [im2col] %s：%d/%zu 个元素超差；首个：%s\n", what, bad,
                 col_actual.size(), message.c_str());
  }
  EXPECT_EQ(bad, 0);

  // ── ② 整条链（im2col + GEMM）比 ────────────────────────────────────────
  std::vector<float> y_actual;
  if (!RunConvOnGpu(shape, x, w, y_old, &y_actual, &error)) {
    EXPECT_TRUE(false);
    std::fprintf(stderr, "    [conv] %s：%s\n", what, error.c_str());
    return;
  }
  const std::vector<float> y_expected = ReferenceIm2ColThenGemm(x, w, y_old, shape);
  bad = CompareWithReference(y_actual, y_expected, tolerance, &message);
  if (bad != 0) {
    std::fprintf(stderr, "    [conv] %s：%d/%zu 个元素超差；首个：%s\n", what, bad,
                 y_actual.size(), message.c_str());
  }
  EXPECT_EQ(bad, 0);

  // 与「朴素直接卷积」也比一次（两条独立路径互证）。
  const std::vector<float> y_direct = ReferenceDirectConv(x, w, y_old, shape);
  bad = CompareWithReference(y_actual, y_direct, tolerance, &message);
  if (bad != 0) {
    std::fprintf(stderr, "    [conv] %s：与直接卷积差 %d/%zu 个元素；首个：%s\n", what, bad,
                 y_actual.size(), message.c_str());
  }
  EXPECT_EQ(bad, 0);
}

ConvShape MakeShape(int64_t n, int64_t c, int64_t h, int64_t wid, int64_t k, int64_t r,
                     int64_t s, int64_t sh, int64_t sw, int64_t ph, int64_t pw) {
  ConvShape shape;
  shape.n = n;
  shape.c = c;
  shape.h = h;
  shape.wid = wid;
  shape.k = k;
  shape.r = r;
  shape.s = s;
  shape.sh = sh;
  shape.sw = sw;
  shape.ph = ph;
  shape.pw = pw;
  shape.p = OfficialOutputSize(h, r, sh, ph, 1);
  shape.q = OfficialOutputSize(wid, s, sw, pw, 1);
  shape.alpha = 1.0f;
  shape.beta = 0.0f;
  return shape;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. im2col 内核本身
// ════════════════════════════════════════════════════════════════════════════

TEST(CudnnConvGpu, Im2ColKernelMatchesCpuReference) {
  ConvCase item;
  item.shape = MakeShape(1, 3, 8, 8, 4, 3, 3, 1, 1, 1, 1);
  ExpectMatchesReference(item, "im2col / 3x3 / pad 1");
}

TEST(CudnnConvGpu, Im2ColKernelHandlesStrideTwo) {
  ConvCase item;
  item.shape = MakeShape(1, 3, 9, 7, 2, 3, 3, 2, 2, 1, 1);
  ExpectMatchesReference(item, "im2col / stride 2");
}

TEST(CudnnConvGpu, Im2ColKernelHandlesNoPadding) {
  ConvCase item;
  item.shape = MakeShape(1, 2, 6, 6, 3, 2, 2, 1, 1, 0, 0);
  ExpectMatchesReference(item, "im2col / 无 padding");
}

TEST(CudnnConvGpu, Im2ColKernelHandlesBatch) {
  ConvCase item;
  item.shape = MakeShape(3, 2, 5, 5, 2, 3, 3, 1, 1, 1, 1);
  ExpectMatchesReference(item, "im2col / batch=3");
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 「im2col + GEMM」整条链
// ════════════════════════════════════════════════════════════════════════════

TEST(CudnnConvGpu, ConvChainMatchesCpuReference) {
  ConvCase item;
  item.shape = MakeShape(1, 3, 7, 7, 2, 3, 3, 1, 1, 1, 1);
  ExpectMatchesReference(item, "卷积 / 3x3 / pad 1");
}

TEST(CudnnConvGpu, ConvChainWithStrideTwo) {
  ConvCase item;
  item.shape = MakeShape(1, 3, 8, 8, 4, 3, 3, 2, 2, 1, 1);
  ExpectMatchesReference(item, "卷积 / stride 2");
}

TEST(CudnnConvGpu, ConvChainWithBetaAccumulation) {
  // beta = 1（in-place 累加）—— 官方卷积的语义必须一字不差地复现。
  //
  // ⚠️ 这条测的是**内核链的能力**（GEMM 的 `C == D` in-place 语义），
  //    **不是**生产路径的可达性 —— 生产路径已把 `beta != 0` 判为不支持
  //    （见 CudnnConvPlan.RejectsNonZeroBeta）→ 那一律转发官方。
  ConvCase item;
  item.shape = MakeShape(1, 2, 6, 6, 3, 3, 3, 1, 1, 1, 1);
  item.shape.beta = 1.0f;
  ExpectMatchesReference(item, "卷积 / beta=1");
}

TEST(CudnnConvGpu, ConvChainWithAlphaScaling) {
  ConvCase item;
  item.shape = MakeShape(1, 2, 6, 6, 3, 3, 3, 1, 1, 1, 1);
  item.shape.alpha = 0.5f;
  ExpectMatchesReference(item, "卷积 / alpha=0.5");
}

TEST(CudnnConvGpu, ConvChainWithBatchGreaterThanOne) {
  ConvCase item;
  item.shape = MakeShape(2, 2, 5, 6, 3, 3, 3, 1, 1, 1, 1);
  ExpectMatchesReference(item, "卷积 / batch=2");
}

TEST(CudnnConvGpu, ConvChainWithPatchEmbeddingShape) {
  // ViT-B/16 的 patch embedding：224 → 14，stride=16，无 padding。
  ConvCase item;
  item.shape = MakeShape(1, 3, 224, 224, 16, 16, 16, 16, 16, 0, 0);
  ExpectMatchesReference(item, "卷积 / ViT patch embedding");
}

TEST(CudnnConvGpu, ConvChainWithResNetStemShape) {
  // ResNet-50 的 stem：Conv2d(3,64,7,stride=2,padding=3)，224 → 112。
  ConvCase item;
  item.shape = MakeShape(1, 3, 224, 224, 64, 7, 7, 2, 2, 3, 3);
  ExpectMatchesReference(item, "卷积 / ResNet-50 stem");
}

// ════════════════════════════════════════════════════════════════════════════
// 3. 缓冲区缓存的「换块」路径
// ════════════════════════════════════════════════════════════════════════════

TEST(CudnnConvGpu, BufferGrowsWithoutCorruptingResults) {
  // 先跑一个小形状（缓冲区小），再跑一个大形状（缓冲区必须换块），
  // 两次的结果都要对 —— 这验证「换块」不会把上一块的内容带进下一次。
  Tolerance tolerance;
  if (!LoadFp32Tolerance(&tolerance)) {
    SKIP_TEST(std::string("读不到 tests/differential/tolerance.json 的 fp32 档位") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }

  const ConvShape small = MakeShape(1, 1, 4, 4, 1, 3, 3, 1, 1, 1, 1);
  const ConvShape large = MakeShape(1, 4, 16, 16, 8, 3, 3, 1, 1, 1, 1);

  for (const ConvShape* shape : {&small, &large, &small}) {
    const std::vector<float> x = ConvRandomValues(
        static_cast<size_t>(shape->n * shape->c * shape->h * shape->wid), 99u);
    const std::vector<float> w = ConvRandomValues(
        static_cast<size_t>(shape->k * shape->c * shape->r * shape->s), 100u);
    const std::vector<float> y_old = ConvRandomValues(
        static_cast<size_t>(shape->n * shape->k * shape->p * shape->q), 101u);

    std::vector<float> y_actual;
    std::string error;
    if (!RunConvOnGpu(*shape, x, w, y_old, &y_actual, &error)) {
      EXPECT_TRUE(false);
      std::fprintf(stderr, "    [conv] 缓冲区换块用例：%s\n", error.c_str());
      return;
    }
    const std::vector<float> y_expected = ReferenceIm2ColThenGemm(x, w, y_old, *shape);
    std::string message;
    const int bad = CompareWithReference(y_actual, y_expected, tolerance, &message);
    if (bad != 0) {
      std::fprintf(stderr, "    [conv] 缓冲区换块用例：%d/%zu 个元素超差；首个：%s\n", bad,
                   y_actual.size(), message.c_str());
    }
    EXPECT_EQ(bad, 0);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 4. 启动器的错误语义
// ════════════════════════════════════════════════════════════════════════════

TEST(CudnnConvGpu, NoCurrentContextIsReported) {
  // 没有当前上下文 → 返回 kIm2ColNoContext（上层据此转发放行），**不是** 0。
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }
  const DriverApi& api = GetDriver();
  CUcontext saved = nullptr;
  if (api.ctx_get_current(&saved) != CUDA_SUCCESS || saved == nullptr) {
    SKIP_TEST("读不到当前上下文");
  }
  if (api.ctx_set_current(nullptr) != CUDA_SUCCESS) {
    SKIP_TEST("cuCtxSetCurrent(nullptr) 失败（当前驱动的行为与预期不符）");
  }
  CUcontext current = nullptr;
  const bool cleared = api.ctx_get_current(&current) == CUDA_SUCCESS && current == nullptr;

  opencuda::kernels::Im2ColProblem problem;
  problem.c_count = 1;
  problem.h_size = 1;
  problem.w_size = 1;
  problem.r_size = 1;
  problem.s_size = 1;
  problem.p_size = 1;
  problem.q_size = 1;
  const int rc = opencuda::kernels::LaunchIm2Col(problem, nullptr);

  api.ctx_set_current(saved);   // 恢复上下文（后面的用例还要用）

  EXPECT_TRUE(cleared);
  EXPECT_EQ(rc, opencuda::kernels::kIm2ColNoContext);
}
