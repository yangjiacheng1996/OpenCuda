// OpenCuda · 单元测试 · 自写 fp16/bf16 GEMM 内核（fp32 累加 + bias epilogue）
//
// 任务：T-kernel-fp16-bf16-gemm · SA-0094
//
// ── 本文件测什么 ────────────────────────────────────────────────────────────
//
// **内核自己算得对不对**（AGENTS.md §9.1）：与主机 CPU 参考实现逐元素比对，
// 容差 = tolerance.json 的 models.cublas_lt_gemm.{fp16,bf16} 既有条目
// （现场读，不另写一份 —— gemm_half_tolerance.h）。
//
// 覆盖的组合：
//   * fp16 / bf16 两种输入输出类型（累加都是 fp32）
//   * 行主序 / 列主序 × trans_a / trans_b ∈ {N, T}
//   * bias epilogue 开 / 关
//   * 非对齐尺寸（17×33×65）、跨 tile 边界（129×131×7）
//   * 边界形状：M=1 / N=1 / K=1（decode 与边界语义）
//   * alpha == 0（不读 A/B）、beta == 0（不读 C）、in-place（C == D）
//   * 启动器错误语义（无上下文 → kGemmNoContext）与观测计数
//
// 输入构造与 probe_cublas.py 的 _element() 同源（k/8 模式），再乘 1/8：
// 取值 k/64（|k| ≤ 125）在 fp16（11 位有效位）与 bf16（8 位有效位）里
// 都**精确可表示**；且最坏累加 |1.953|² × K 在 K ≤ 4096 时不超 fp16 上限。

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "kernels/cuda_driver_test_support.h"
#include "kernels/gemm_half_launcher.h"
#include "kernels/gemm_half_tolerance.h"
#include "kernels/gemm_reference.h"
#include "kernels/gemm_tolerance.h"
#include "test_framework.h"

namespace {

using opencuda::kernel_test::BuildInputs;
using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::Element;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;
using opencuda::kernel_test::ProbeLayout;
using opencuda::kernel_test::ResolveLayout;
using opencuda::kernel_test::StoredIndex;
using opencuda::kernel_test::Tolerance;

// 输入缩放：Element(i) ∈ [-15.625, 15.625]，×1/8 → |v| ≤ 1.953
// （k/64，fp16/bf16 里精确可表示；最坏累加不超 fp16 上限 65504）。
constexpr float kInputScale = 1.0f / 8.0f;

// ── fp16 / bf16 的 host 侧量化与解码 ────────────────────────────────────────
//
// fp16 用 cuda_fp16.h 的 host API（g++ 下可用，项目内已有先例）；
// bf16 用**手写位转换**（round-to-nearest-even）—— 不赌 cuda_bf16.h 的
// host 支持路径，10 行代码确定性强。

template <typename T>
struct HalfCodec;

// ⚠️ __half / __nv_bfloat16 的位成员是 **protected** → 对它们 memcpy 会触发
// -Wclass-memaccess（本项目门禁：干净构建 0 warning，实测踩过）→
// 一律走官方的 `__half_raw` / `__nv_bfloat16_raw` POD 结构体转换。

template <>
struct HalfCodec<__half> {
  // fp32 → fp16（RN）→ 存回 T；同时给出解码值。
  static __half Quantize(float value) { return __float2half(value); }
  static float Decode(__half value) { return __half2float(value); }
  static __half Poison() {
    __half_raw raw;
    raw.x = 0x7E00;   // fp16 quiet NaN
    return __half(raw);
  }
};

template <>
struct HalfCodec<__nv_bfloat16> {
  static __nv_bfloat16 Quantize(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));   // float 是 POD → 无警告
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;   // round-to-nearest-even
    __nv_bfloat16_raw raw;
    raw.x = static_cast<unsigned short>(bits >> 16);
    return __nv_bfloat16(raw);
  }
  static float Decode(__nv_bfloat16 value) {
    const __nv_bfloat16_raw& raw =
        *reinterpret_cast<const __nv_bfloat16_raw*>(&value);
    const uint32_t widened = static_cast<uint32_t>(raw.x) << 16;
    float result = 0.0f;
    std::memcpy(&result, &widened, sizeof(widened));   // POD → POD
    return result;
  }
  static __nv_bfloat16 Poison() {
    __nv_bfloat16_raw raw;
    raw.x = 0x7FC0;   // bf16 quiet NaN
    return __nv_bfloat16(raw);
  }
};

// ── 一个用例 ────────────────────────────────────────────────────────────────
struct HalfCase {
  int m = 0;
  int n = 0;
  int k = 0;
  bool row_major = true;
  bool trans_a = false;
  bool trans_b = false;
  float alpha = 1.0f;
  float beta = 0.0f;
  bool use_bias = false;
  bool in_place = false;
  bool poison_a_b = false;   // A/B 填 NaN（验证 alpha == 0 时不读）
  bool poison_c = false;     // C 填 NaN（验证 beta == 0 时不读）
};

// 逻辑矩阵元素（确定性，与 probe_cublas.py 的 _element() 同源 × 缩放）。
inline float ScaledElement(int i) { return Element(i) * kInputScale; }

// 构造一个用例的全部主机侧数据：
//   a_raw / b_raw / c_raw / bias_raw = 存储矩阵（T 类型）
//   a_log / b_log                    = 逻辑矩阵的解码视图（fp32）
//   bias_f                           = bias 的解码值（fp32，长度 m）
template <typename T>
void BuildHalfInputs(const HalfCase& item, const ProbeLayout& lay,
                     std::vector<T>* a_raw, std::vector<T>* b_raw,
                     std::vector<T>* c_raw, std::vector<T>* bias_raw,
                     std::vector<float>* a_log, std::vector<float>* b_log,
                     std::vector<float>* bias_f) {
  const int m = item.m;
  const int n = item.n;
  const int k = item.k;

  a_log->resize(static_cast<size_t>(m) * k);
  b_log->resize(static_cast<size_t>(k) * n);
  for (size_t i = 0; i < a_log->size(); ++i) {
    (*a_log)[i] = ScaledElement(static_cast<int>(i));
  }
  for (size_t i = 0; i < b_log->size(); ++i) {
    (*b_log)[i] = ScaledElement(static_cast<int>(i));
  }

  // 存储矩阵（与 gemm_reference.h 的 BuildInputs 同款下标逻辑，类型换成 T）。
  a_raw->assign(static_cast<size_t>(lay.a_rows) * lay.a_cols,
                HalfCodec<T>::Quantize(0.0f));
  for (int r = 0; r < lay.a_rows; ++r) {
    for (int c = 0; c < lay.a_cols; ++c) {
      float value = 0.0f;
      if (lay.ta) {
        value = (*a_log)[static_cast<size_t>(c) * k + r];
      } else {
        value = (*a_log)[static_cast<size_t>(r) * k + c];
      }
      if (item.poison_a_b) {
        value = std::numeric_limits<float>::quiet_NaN();
      }
      (*a_raw)[static_cast<size_t>(StoredIndex(lay.order, lay.a_ld, r, c))] =
          HalfCodec<T>::Quantize(value);
    }
  }
  b_raw->assign(static_cast<size_t>(lay.b_rows) * lay.b_cols,
                HalfCodec<T>::Quantize(0.0f));
  for (int r = 0; r < lay.b_rows; ++r) {
    for (int c = 0; c < lay.b_cols; ++c) {
      float value = 0.0f;
      if (lay.tb) {
        value = (*b_log)[static_cast<size_t>(c) * n + r];
      } else {
        value = (*b_log)[static_cast<size_t>(r) * n + c];
      }
      if (item.poison_a_b) {
        value = std::numeric_limits<float>::quiet_NaN();
      }
      (*b_raw)[static_cast<size_t>(StoredIndex(lay.order, lay.b_ld, r, c))] =
          HalfCodec<T>::Quantize(value);
    }
  }

  // C（m×n 存储矩阵）：确定性内容；poison 时全 NaN。
  const size_t c_count = static_cast<size_t>(lay.c_rows) * lay.c_cols;
  c_raw->assign(c_count, HalfCodec<T>::Quantize(0.0f));
  for (size_t i = 0; i < c_count; ++i) {
    const float value =
        item.poison_c
            ? std::numeric_limits<float>::quiet_NaN()
            : ScaledElement(static_cast<int>(i) + 7);
    (*c_raw)[i] = HalfCodec<T>::Quantize(value);
  }

  // bias（长度 m；按 D 的**逻辑行**广播 —— 语义以官方差分为准）。
  if (item.use_bias) {
    bias_f->resize(static_cast<size_t>(m));
    bias_raw->assign(m, HalfCodec<T>::Quantize(0.0f));
    for (int i = 0; i < m; ++i) {
      const float value = ScaledElement(i + 1013);
      (*bias_f)[i] = value;
      (*bias_raw)[i] = HalfCodec<T>::Quantize(value);
    }
  }
}

// CPU 参考：D = alpha*op(A)op(B) + beta*C + bias（fp32 累加，输出量化回 T）。
template <typename T>
void ReferenceHalfGemm(const HalfCase& item, const ProbeLayout& lay,
                       const std::vector<float>& a_log,
                       const std::vector<float>& b_log,
                       const std::vector<T>& c_raw,
                       const std::vector<float>& bias_f,
                       std::vector<float>* expected) {
  const int m = item.m;
  const int n = item.n;
  const int k = item.k;
  expected->assign(static_cast<size_t>(lay.d_rows) * lay.d_cols, 0.0f);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      float sum = 0.0f;
      for (int p = 0; p < k; ++p) {
        sum += a_log[static_cast<size_t>(i) * k + p] *
               b_log[static_cast<size_t>(p) * n + j];
      }
      float value = item.alpha * sum;
      if (item.beta != 0.0f) {
        value += item.beta *
                 HalfCodec<T>::Decode(
                     c_raw[static_cast<size_t>(
                         StoredIndex(lay.order, lay.c_ld, i, j))]);
      }
      if (item.use_bias) {
        value += bias_f[static_cast<size_t>(i)];
      }
      (*expected)[static_cast<size_t>(StoredIndex(lay.order, lay.d_ld, i, j))] =
          HalfCodec<T>::Decode(HalfCodec<T>::Quantize(value));
    }
  }
}

// 跑一个用例：设备执行 + CPU 参考 + 容差比对。
// 返回不合法元素个数（-1 = 运行出错，原因写进 error）。
template <typename T>
int RunAndCompare(const HalfCase& item, const Tolerance& tolerance,
                  std::string* error, std::string* message) {
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    *error = "CUDA 驱动不可用";
    return -1;
  }

  const ProbeLayout lay = ResolveLayout(item.m, item.n, item.k, item.row_major,
                                        item.trans_a, item.trans_b);
  std::vector<T> a_raw;
  std::vector<T> b_raw;
  std::vector<T> c_raw;
  std::vector<T> bias_raw;
  std::vector<float> a_log;
  std::vector<float> b_log;
  std::vector<float> bias_f;
  BuildHalfInputs<T>(item, lay, &a_raw, &b_raw, &c_raw, &bias_raw, &a_log,
                     &b_log, &bias_f);

  const size_t bytes_per = sizeof(T);
  const size_t c_count = c_raw.size();
  const size_t d_count = static_cast<size_t>(lay.d_rows) * lay.d_cols;
  const size_t cd_count =
      item.in_place ? (c_count > d_count ? c_count : d_count) : (c_count + d_count);

  CUdeviceptr d_a = 0;
  CUdeviceptr d_b = 0;
  CUdeviceptr d_cd = 0;
  CUdeviceptr d_bias = 0;
  if (api.mem_alloc_v2(&d_a, a_raw.size() * bytes_per) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&d_b, b_raw.size() * bytes_per) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&d_cd, cd_count * bytes_per) != CUDA_SUCCESS) {
    *error = "cuMemAlloc_v2 失败";
    return -1;
  }
  if (item.use_bias) {
    if (api.mem_alloc_v2(&d_bias, bias_raw.size() * bytes_per) != CUDA_SUCCESS) {
      *error = "cuMemAlloc_v2（bias）失败";
      return -1;
    }
  }
  if (api.memcpy_htod_v2(d_a, a_raw.data(), a_raw.size() * bytes_per) !=
          CUDA_SUCCESS ||
      api.memcpy_htod_v2(d_b, b_raw.data(), b_raw.size() * bytes_per) !=
          CUDA_SUCCESS) {
    *error = "cuMemcpyHtoD_v2（A/B）失败";
    return -1;
  }

  // ⚠️ 偏移量按**字节**算（CUdeviceptr 是字节地址 —— SA-0019 实测的坑）。
  CUdeviceptr d_c = d_cd;
  CUdeviceptr d_d = item.in_place ? d_cd : (d_cd + c_count * bytes_per);
  if (api.memcpy_htod_v2(d_c, c_raw.data(), c_count * bytes_per) !=
      CUDA_SUCCESS) {
    *error = "cuMemcpyHtoD_v2（C）失败";
    return -1;
  }
  if (item.use_bias &&
      api.memcpy_htod_v2(d_bias, bias_raw.data(), bias_raw.size() * bytes_per) !=
          CUDA_SUCCESS) {
    *error = "cuMemcpyHtoD_v2（bias）失败";
    return -1;
  }
  // D 哨兵（in-place 时不能写 —— 会覆盖 C，SA-0019 实测的坑）。
  if (!item.in_place) {
    std::vector<T> sentinel(d_count, HalfCodec<T>::Quantize(-987654.0f));
    if (api.memcpy_htod_v2(d_d, sentinel.data(), d_count * bytes_per) !=
        CUDA_SUCCESS) {
      *error = "cuMemcpyHtoD_v2（D 哨兵）失败";
      return -1;
    }
  }

  opencuda::kernels::GemmHalfProblem problem;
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
  problem.bias = item.use_bias ? reinterpret_cast<const void*>(d_bias) : nullptr;
  problem.stream = nullptr;

  int rc = 0;
  if constexpr (std::is_same<T, __half>::value) {
    rc = opencuda::kernels::LaunchGemmHalf(problem);
  } else {
    rc = opencuda::kernels::LaunchGemmBf16(problem);
  }
  if (rc != 0) {
    *error = "启动器返回 " + std::to_string(rc);
    return -1;
  }
  if (api.stream_synchronize(nullptr) != CUDA_SUCCESS) {
    *error = "cuStreamSynchronize 失败";
    return -1;
  }

  std::vector<T> d_host(d_count);
  if (api.memcpy_dtoh_v2(d_host.data(), d_d, d_count * bytes_per) !=
      CUDA_SUCCESS) {
    *error = "cuMemcpyDtoH_v2（D）失败";
    return -1;
  }
  api.mem_free_v2(d_a);
  api.mem_free_v2(d_b);
  api.mem_free_v2(d_cd);
  if (item.use_bias) {
    api.mem_free_v2(d_bias);
  }

  // CPU 参考 + 比对。
  std::vector<float> expected;
  ReferenceHalfGemm<T>(item, lay, a_log, b_log, c_raw, bias_f, &expected);

  int bad = 0;
  for (size_t i = 0; i < d_count; ++i) {
    const double got = HalfCodec<T>::Decode(d_host[i]);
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
      continue;   // 两边都是 NaN → 一致。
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

// 跑一个用例并断言（fp16 / bf16 各一份实例化入口）。
template <typename T>
void ExpectHalfMatches(const HalfCase& item, const char* what,
                       bool (*load_tolerance)(Tolerance*)) {
  Tolerance tolerance;
  if (!load_tolerance(&tolerance)) {
    SKIP_TEST(std::string("读不到 tolerance.json 的对应档位（不另写一份容差）") +
              ::opencuda::test::LastToleranceResolveTrace());
  }
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }
  std::string error;
  std::string message;
  const int bad = RunAndCompare<T>(item, tolerance, &error, &message);
  if (bad < 0) {
    EXPECT_TRUE(false);
    std::fprintf(stderr, "    [gemm-half] %s：%s\n", what, error.c_str());
    return;
  }
  if (bad != 0) {
    std::fprintf(stderr, "    [gemm-half] %s：%d 个元素超差；首个：%s\n", what, bad,
                 message.c_str());
  }
  EXPECT_EQ(bad, 0);
}

void ExpectFp16Matches(const HalfCase& item, const char* what) {
  ExpectHalfMatches<__half>(item, what, opencuda::kernel_test::LoadFp16Tolerance);
}

void ExpectBf16Matches(const HalfCase& item, const char* what) {
  ExpectHalfMatches<__nv_bfloat16>(item, what,
                                   opencuda::kernel_test::LoadBf16Tolerance);
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. fp16：主序 × 转置 × bias
// ════════════════════════════════════════════════════════════════════════════

TEST(GemmHalfKernel, Fp16RowMajorWithBias) {
  HalfCase item;
  item.m = 64;
  item.n = 48;
  item.k = 32;
  item.row_major = true;
  item.alpha = 1.5f;
  item.beta = 0.25f;
  item.use_bias = true;
  ExpectFp16Matches(item, "fp16 / 行主序 / bias");
}

TEST(GemmHalfKernel, Fp16ColumnMajorNoBias) {
  HalfCase item;
  item.m = 64;
  item.n = 48;
  item.k = 32;
  item.row_major = false;
  item.alpha = 1.5f;
  item.beta = 0.25f;
  ExpectFp16Matches(item, "fp16 / 列主序 / 无 bias");
}

TEST(GemmHalfKernel, Fp16TransposeA) {
  HalfCase item;
  item.m = 64;
  item.n = 48;
  item.k = 32;
  item.row_major = true;
  item.trans_a = true;
  item.alpha = 1.5f;
  item.beta = 0.25f;
  item.use_bias = true;
  ExpectFp16Matches(item, "fp16 / 行主序 / transA / bias");
}

TEST(GemmHalfKernel, Fp16TransposeB) {
  HalfCase item;
  item.m = 64;
  item.n = 48;
  item.k = 32;
  item.row_major = false;
  item.trans_b = true;
  item.alpha = -0.75f;
  item.beta = 0.5f;
  item.use_bias = true;
  ExpectFp16Matches(item, "fp16 / 列主序 / transB / bias");
}

TEST(GemmHalfKernel, Fp16TransposeBoth) {
  HalfCase item;
  item.m = 40;
  item.n = 24;
  item.k = 16;
  item.row_major = true;
  item.trans_a = true;
  item.trans_b = true;
  item.alpha = -0.75f;
  item.beta = 0.5f;
  item.use_bias = true;
  ExpectFp16Matches(item, "fp16 / 行主序 / transA+transB / bias");
}

// ════════════════════════════════════════════════════════════════════════════
// 2. bf16：主序 × 转置 × bias
// ════════════════════════════════════════════════════════════════════════════

TEST(GemmHalfKernel, Bf16RowMajorWithBias) {
  HalfCase item;
  item.m = 64;
  item.n = 48;
  item.k = 32;
  item.row_major = true;
  item.alpha = 1.5f;
  item.beta = 0.25f;
  item.use_bias = true;
  ExpectBf16Matches(item, "bf16 / 行主序 / bias");
}

TEST(GemmHalfKernel, Bf16ColumnMajorNoBias) {
  HalfCase item;
  item.m = 64;
  item.n = 48;
  item.k = 32;
  item.row_major = false;
  item.alpha = 1.5f;
  item.beta = 0.25f;
  ExpectBf16Matches(item, "bf16 / 列主序 / 无 bias");
}

TEST(GemmHalfKernel, Bf16TransposeBoth) {
  HalfCase item;
  item.m = 40;
  item.n = 24;
  item.k = 16;
  item.row_major = true;
  item.trans_a = true;
  item.trans_b = true;
  item.alpha = -0.75f;
  item.beta = 0.5f;
  item.use_bias = true;
  ExpectBf16Matches(item, "bf16 / 行主序 / transA+transB / bias");
}

// ════════════════════════════════════════════════════════════════════════════
// 3. 非对齐与边界形状（M=1 / N=1 / K=1、跨 tile）
// ════════════════════════════════════════════════════════════════════════════

TEST(GemmHalfKernel, Fp16OddSizesRowMajor) {
  HalfCase item;
  item.m = 17;
  item.n = 33;
  item.k = 65;
  item.row_major = true;
  item.beta = 0.5f;
  item.use_bias = true;
  ExpectFp16Matches(item, "fp16 / 非对齐 17×33×65 / 行主序");
}

TEST(GemmHalfKernel, Fp16OddSizesColumnMajor) {
  HalfCase item;
  item.m = 17;
  item.n = 33;
  item.k = 65;
  item.row_major = false;
  item.beta = 0.5f;
  item.use_bias = true;
  ExpectFp16Matches(item, "fp16 / 非对齐 17×33×65 / 列主序");
}

TEST(GemmHalfKernel, Bf16OddSizesRowMajor) {
  HalfCase item;
  item.m = 17;
  item.n = 33;
  item.k = 65;
  item.row_major = true;
  item.beta = 0.5f;
  item.use_bias = true;
  ExpectBf16Matches(item, "bf16 / 非对齐 17×33×65 / 行主序");
}

TEST(GemmHalfKernel, Fp16CrossTileBoundary) {
  // m / n 都跨过 64 的 tile 边界 → 每个 block 的边界裁剪都要对。
  HalfCase item;
  item.m = 129;
  item.n = 131;
  item.k = 7;
  item.row_major = true;
  item.trans_a = true;
  item.alpha = 0.5f;
  item.beta = 1.5f;
  item.use_bias = true;
  ExpectFp16Matches(item, "fp16 / 跨 tile 边界 129×131×7");
}

TEST(GemmHalfKernel, Fp16MEquals1) {
  // decode 形状（SA-0093：带 bias 调用的 96% 来自 M=1）。
  HalfCase item;
  item.m = 1;
  item.n = 256;
  item.k = 512;
  item.row_major = true;
  item.use_bias = true;
  ExpectFp16Matches(item, "fp16 / M=1 / bias");
}

TEST(GemmHalfKernel, Fp16MEquals1NoBias) {
  HalfCase item;
  item.m = 1;
  item.n = 256;
  item.k = 512;
  item.row_major = true;
  ExpectFp16Matches(item, "fp16 / M=1 / 无 bias");
}

TEST(GemmHalfKernel, Fp16NEquals1) {
  HalfCase item;
  item.m = 64;
  item.n = 1;
  item.k = 128;
  item.row_major = true;
  item.use_bias = true;
  ExpectFp16Matches(item, "fp16 / N=1 / bias");
}

TEST(GemmHalfKernel, Fp16KEquals1) {
  HalfCase item;
  item.m = 32;
  item.n = 32;
  item.k = 1;
  item.row_major = true;
  item.alpha = 1.25f;
  item.use_bias = true;
  ExpectFp16Matches(item, "fp16 / K=1 / bias");
}

TEST(GemmHalfKernel, Bf16MEquals1) {
  HalfCase item;
  item.m = 1;
  item.n = 256;
  item.k = 512;
  item.row_major = true;
  item.use_bias = true;
  ExpectBf16Matches(item, "bf16 / M=1 / bias");
}

// ════════════════════════════════════════════════════════════════════════════
// 4. BLAS 的「不读」约定 + in-place
// ════════════════════════════════════════════════════════════════════════════

TEST(GemmHalfKernel, Fp16AlphaZeroDoesNotReadAOrB) {
  // A / B 全 NaN → 结果必须仍是 beta*C + bias（有限值）。
  HalfCase item;
  item.m = 32;
  item.n = 24;
  item.k = 16;
  item.row_major = true;
  item.alpha = 0.0f;
  item.beta = 2.0f;
  item.use_bias = true;
  item.poison_a_b = true;
  ExpectFp16Matches(item, "fp16 / alpha == 0（不读 A/B）");
}

TEST(GemmHalfKernel, Fp16BetaZeroDoesNotReadC) {
  // C 全 NaN → 结果必须仍是 alpha*A*B（有限值）。
  HalfCase item;
  item.m = 32;
  item.n = 24;
  item.k = 16;
  item.row_major = false;
  item.alpha = 1.25f;
  item.beta = 0.0f;
  item.poison_c = true;
  ExpectFp16Matches(item, "fp16 / beta == 0（不读 C）");
}

TEST(GemmHalfKernel, Fp16BiasOnly) {
  // alpha == 0 且 beta == 0 → D = bias。
  HalfCase item;
  item.m = 8;
  item.n = 16;
  item.k = 4;
  item.row_major = true;
  item.alpha = 0.0f;
  item.beta = 0.0f;
  item.use_bias = true;
  ExpectFp16Matches(item, "fp16 / 仅 bias（alpha=beta=0）");
}

TEST(GemmHalfKernel, Fp16InPlaceCEqualsD) {
  HalfCase item;
  item.m = 48;
  item.n = 36;
  item.k = 24;
  item.row_major = true;
  item.alpha = 1.0f;
  item.beta = 0.75f;
  item.use_bias = true;
  item.in_place = true;
  ExpectFp16Matches(item, "fp16 / in-place（C == D）");
}

TEST(GemmHalfKernel, Bf16InPlaceCEqualsD) {
  HalfCase item;
  item.m = 48;
  item.n = 36;
  item.k = 24;
  item.row_major = false;
  item.alpha = 1.0f;
  item.beta = 0.75f;
  item.use_bias = true;
  item.in_place = true;
  ExpectBf16Matches(item, "bf16 / in-place（C == D）");
}

// ════════════════════════════════════════════════════════════════════════════
// 4b. GEMV 专用路径（SA-0096 · m==1 或 n==1 → gemv_row / gemv_col 内核）
//
// 两个方向都覆盖，且**每个布局组合的连续/跨步分支都要走到**：
//   gemv_row（n==1）：a_contig = (row_a != trans_a)；x_contig = (row_b == trans_b)
//   gemv_col（m==1）：x_contig = !(row_a && trans_a)；b_contig = (row_b == trans_b)
// torch 真实 decode 派发（COL + transa=T + transb=N + bias）= Fp16GemvRow
// 的形状（SA-0095 §3.1 官方 trace 实证的方向）。
// k 取 ≤ 1000：输入 k/64 模式下部分和在 fp32 里精确（与累加顺序无关）→
// 判据实际上是最强形式（逐位）。
// ════════════════════════════════════════════════════════════════════════════

TEST(GemmHalfKernel, Fp16GemvRowDecodeOrientation) {
  // torch 真实 decode 派发：COL + transa=T + transb=N + bias（m=out, n=1）。
  HalfCase item;
  item.m = 128;
  item.n = 1;
  item.k = 512;
  item.row_major = false;
  item.trans_a = true;
  item.use_bias = true;
  ExpectFp16Matches(item, "fp16 / GEMV row / COL+transa=T / bias（decode 方向）");
}

TEST(GemmHalfKernel, Bf16GemvRowNoTransNoBias) {
  HalfCase item;
  item.m = 64;
  item.n = 1;
  item.k = 128;
  item.row_major = false;
  item.use_bias = false;
  ExpectBf16Matches(item, "bf16 / GEMV row / COL / 无 bias");
}

TEST(GemmHalfKernel, Fp16GemvRowOddKStridedX) {
  // ROW + n==1：A 连续（i*lda+p）、x 跨步（p*ldb）；k=1000 非 256 倍数 → 尾部。
  HalfCase item;
  item.m = 33;
  item.n = 1;
  item.k = 1000;
  item.row_major = true;
  item.use_bias = true;
  ExpectFp16Matches(item, "fp16 / GEMV row / ROW / k=1000（尾部 + 跨步 x）");
}

TEST(GemmHalfKernel, Fp16GemvColRowMajorTransA) {
  // ROW + m==1 + transa=T → x 跨步（p*lda）分支。
  HalfCase item;
  item.m = 1;
  item.n = 256;
  item.k = 512;
  item.row_major = true;
  item.trans_a = true;
  item.use_bias = true;
  ExpectFp16Matches(item, "fp16 / GEMV col / ROW+transa=T（跨步 x）/ bias");
}

TEST(GemmHalfKernel, Fp16GemvColTransB) {
  // COL + m==1 + transb=T → B 跨步（p*ldb）分支。
  HalfCase item;
  item.m = 1;
  item.n = 64;
  item.k = 32;
  item.row_major = false;
  item.trans_b = true;
  item.use_bias = true;
  ExpectFp16Matches(item, "fp16 / GEMV col / COL+transb=T（跨步 B）/ bias");
}

TEST(GemmHalfKernel, Fp16GemvBothOne) {
  // m==1 且 n==1 → gemv_col（grid=1 单输出）。
  HalfCase item;
  item.m = 1;
  item.n = 1;
  item.k = 17;
  item.row_major = true;
  item.use_bias = true;
  ExpectFp16Matches(item, "fp16 / GEMV / 1×1×17");
}

TEST(GemmHalfKernel, Fp16GemvRowAlphaZeroDoesNotReadAOrB) {
  // GEMV 路径也要守 BLAS「不读」约定：alpha==0 → A/B 全 NaN 不影响结果。
  HalfCase item;
  item.m = 16;
  item.n = 1;
  item.k = 32;
  item.row_major = false;
  item.alpha = 0.0f;
  item.beta = 2.0f;
  item.use_bias = true;
  item.poison_a_b = true;
  ExpectFp16Matches(item, "fp16 / GEMV row / alpha == 0（不读 A/B）");
}

TEST(GemmHalfKernel, Fp16GemvColBetaZeroDoesNotReadC) {
  HalfCase item;
  item.m = 1;
  item.n = 16;
  item.k = 32;
  item.row_major = false;
  item.alpha = 1.25f;
  item.beta = 0.0f;
  item.poison_c = true;
  ExpectFp16Matches(item, "fp16 / GEMV col / beta == 0（不读 C）");
}

TEST(GemmHalfKernel, Fp16GemvRowInPlaceCEqualsD) {
  // C == D 别名 + beta != 0：epilogue 同线程先读后写（SA-0095 实测 C==D）。
  HalfCase item;
  item.m = 32;
  item.n = 1;
  item.k = 64;
  item.row_major = false;
  item.alpha = 1.0f;
  item.beta = 0.75f;
  item.use_bias = true;
  item.in_place = true;
  ExpectFp16Matches(item, "fp16 / GEMV row / in-place（C == D）");
}

TEST(GemmHalfKernel, Bf16GemvColTransBoth) {
  // transa+transb 都开（m==1）：x 连续（COL+T → p）+ B 跨步。
  HalfCase item;
  item.m = 1;
  item.n = 48;
  item.k = 32;
  item.row_major = false;
  item.trans_a = true;
  item.trans_b = true;
  item.alpha = -0.75f;
  item.beta = 0.5f;
  item.use_bias = true;
  ExpectBf16Matches(item, "bf16 / GEMV col / transa+transb / bias");
}

// ════════════════════════════════════════════════════════════════════════════
// 5. 启动器语义：无上下文 + 观测计数
// ════════════════════════════════════════════════════════════════════════════

TEST(GemmHalfKernel, NoCurrentContextIsReported) {
  // 与 fp32 版同款：清空当前上下文 → 启动器必须报 kGemmNoContext（不是 0）。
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
  const bool cleared =
      api.ctx_get_current(&current) == CUDA_SUCCESS && current == nullptr;

  opencuda::kernels::GemmHalfProblem problem;
  problem.m = 4;
  problem.n = 4;
  problem.k = 4;
  const int rc_half = opencuda::kernels::LaunchGemmHalf(problem);
  const int rc_bf16 = opencuda::kernels::LaunchGemmBf16(problem);

  api.ctx_set_current(saved);

  EXPECT_TRUE(cleared);
  EXPECT_EQ(rc_half, opencuda::kernels::kGemmNoContext);
  EXPECT_EQ(rc_bf16, opencuda::kernels::kGemmNoContext);
}

TEST(GemmHalfKernel, LaunchCountersAdvance) {
  // 观测钩子：本地路径每启动一次计数 +1（区分本地 / 转发的探针基础）。
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }
  const uint64_t half_before = opencuda::kernels::GemmHalfLaunchCount();
  const uint64_t bf16_before = opencuda::kernels::GemmBf16LaunchCount();
  const uint64_t gemv_before = opencuda::kernels::GemmHalfGemvCount();

  HalfCase item;
  item.m = 16;
  item.n = 16;
  item.k = 16;
  item.row_major = true;

  // 直接跑两个最小用例（不比对数值 —— 那是别的用例的事）。
  const ProbeLayout lay =
      ResolveLayout(item.m, item.n, item.k, item.row_major, false, false);
  std::vector<__half> a_raw(static_cast<size_t>(item.m) * item.k);
  std::vector<__half> b_raw(static_cast<size_t>(item.k) * item.n);
  std::vector<__half> c_raw(static_cast<size_t>(item.m) * item.n);
  for (auto& value : a_raw) value = __float2half(0.5f);
  for (auto& value : b_raw) value = __float2half(0.25f);
  for (auto& value : c_raw) value = __float2half(0.0f);

  const DriverApi& api = GetDriver();
  CUdeviceptr d_a = 0;
  CUdeviceptr d_b = 0;
  CUdeviceptr d_d = 0;
  if (api.mem_alloc_v2(&d_a, a_raw.size() * sizeof(__half)) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&d_b, b_raw.size() * sizeof(__half)) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&d_d, c_raw.size() * sizeof(__half)) != CUDA_SUCCESS) {
    SKIP_TEST("cuMemAlloc_v2 失败");
    return;
  }
  api.memcpy_htod_v2(d_a, a_raw.data(), a_raw.size() * sizeof(__half));
  api.memcpy_htod_v2(d_b, b_raw.data(), b_raw.size() * sizeof(__half));

  opencuda::kernels::GemmHalfProblem problem;
  problem.a = reinterpret_cast<const void*>(d_a);
  problem.b = reinterpret_cast<const void*>(d_b);
  problem.c = reinterpret_cast<const void*>(d_d);
  problem.d = reinterpret_cast<void*>(d_d);
  problem.m = item.m;
  problem.n = item.n;
  problem.k = item.k;
  problem.lda = lay.a_ld;
  problem.ldb = lay.b_ld;
  problem.ldc = lay.c_ld;
  problem.ldd = lay.d_ld;
  problem.row_major_a = true;
  problem.row_major_b = true;
  problem.row_major_c = true;
  problem.row_major_d = true;

  EXPECT_EQ(opencuda::kernels::LaunchGemmHalf(problem), 0);
  EXPECT_EQ(opencuda::kernels::LaunchGemmBf16(problem), 0);
  api.stream_synchronize(nullptr);

  // SA-0096：16×16×16 是 m>1 且 n>1 → WMMA 路径 → GEMV 计数**不动**。
  const uint64_t gemv_after_wmma = opencuda::kernels::GemmHalfGemvCount();

  // m==1 → GEMV 路径（fp16 + bf16 各一次）→ GEMV 计数 +2。
  problem.m = 1;
  problem.n = 8;
  problem.k = 8;
  problem.lda = 8;
  problem.ldb = 8;
  problem.ldc = 8;
  problem.ldd = 8;
  EXPECT_EQ(opencuda::kernels::LaunchGemmHalf(problem), 0);
  EXPECT_EQ(opencuda::kernels::LaunchGemmBf16(problem), 0);
  api.stream_synchronize(nullptr);

  api.mem_free_v2(d_a);
  api.mem_free_v2(d_b);
  api.mem_free_v2(d_d);

  EXPECT_EQ(opencuda::kernels::GemmHalfLaunchCount(), half_before + 2);
  EXPECT_EQ(opencuda::kernels::GemmBf16LaunchCount(), bf16_before + 2);
  EXPECT_EQ(gemv_after_wmma, gemv_before);
  EXPECT_EQ(opencuda::kernels::GemmHalfGemvCount(), gemv_before + 2);
}
