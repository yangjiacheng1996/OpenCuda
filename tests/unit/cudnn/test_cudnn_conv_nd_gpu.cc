// OpenCuda · 单元测试 · cuDNN「自己算卷积」**新准入面**的真跑 GPU 那一半
//
// 任务：T-cudnn-ownconv-expand · SA-0138
//
// ── 这个文件测什么 ──────────────────────────────────────────────────────────
//
// test_cudnn_conv_plan.cc（纯逻辑）+ test_cudnn_conv_gpu.cc（fp32+2D 旧路径）
// 之外，本文件覆盖 SA-0138 的新准入面：
//
//   1. **im2col_nd_kernel 的逐位正确性**（收集 = 纯搬运，无算术 → 与 CPU 版
//      逐位一致可断言）：2D/3D × fp32/fp16/bf16；
//   2. **整条链**（im2col_nd + GEMM）与 CPU 参考一致：
//      fp32+3D（fp32 档）· bf16/fp16 × 2D/3D（cudnn_conv 新档，
//      tolerance.json 的 models.cudnn_conv 段 —— 读不到就 SKIP）；
//   3. **GEMM 路径覆盖**：MinerU patch-embed 形状类（PQ=1 → gemv_row 路径，
//      K=1280 真实通道数）+ stride=1/pad=1 形状（PQ>1 → WMMA 路径）；
//   4. **判别力**（竞争假设对照）：kernel 翻转（r/s 反序）的错误实现必须
//      **超出容差** —— 证明比对本身有判别力（不是「怎么比都绿」）。
//
// ── 为什么这是单元测试而不是差分测试 ────────────────────────────────────────
//
//   * 不碰官方 cuDNN（只用驱动 API + 我们自己的内核）；
//   * 不替换任何官方库；判据 = 「与 CPU 参考一致」（新档容差）。
//   与官方的一致性由探针形态的数值差分负责（SA-0138 报告 §数值差分）。
//
// ── host 侧量化/解码 ────────────────────────────────────────────────────────
//
// 与 test_gemm_half_kernel.cc（SA-0094）同一先例：fp16 用 cuda_fp16.h 的
// host API；bf16 用手写位转换（round-to-nearest-even，经 __nv_bfloat16_raw
// POD —— 避免 -Wclass-memaccess，门禁 0 warning）。

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "conv_tolerance.h"
#include "cudnn_conv_reference.h"
#include "kernels/cuda_driver_test_support.h"
#include "kernels/gemm_half_launcher.h"
#include "kernels/gemm_launcher.h"
#include "kernels/gemm_tolerance.h"
#include "kernels/im2col_launcher.h"
#include "libcudart/cudnn/cudnn_conv_plan.h"
#include "test_framework.h"

namespace {

// 命名空间别名（本文件在全局命名空间；cudnn_conv_reference.h 在
// opencuda::cudnn_test 里所以它能直接写 cudnn::，这里要显式别名）。
namespace cudnn = opencuda::cudnn;

using opencuda::cudnn_test::ConvRandomValues;
using opencuda::cudnn_test::ConvShape;
using opencuda::cudnn_test::ConvShape3D;
using opencuda::cudnn_test::LoadConvTolerance;
using opencuda::cudnn_test::MakePlan3DFromShape;
using opencuda::cudnn_test::OfficialOutputSize;
using opencuda::cudnn_test::ReferenceIm2Col;
using opencuda::cudnn_test::ReferenceIm2ColThenGemm;
using opencuda::cudnn_test::ReferenceIm2ColThenGemm3D;

using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;
using opencuda::kernel_test::Tolerance;

// dtype 代码（与 GemmHalf 的分派一致）：0=fp32 · 1=fp16 · 2=bf16。
constexpr int kDtypeFp32 = 0;
constexpr int kDtypeFp16 = 1;
constexpr int kDtypeBf16 = 2;

inline int64_t ElementSizeOf(int dtype_code) {
  return dtype_code == kDtypeFp32 ? 4 : 2;
}

// ── host 侧量化与解码（SA-0094 的 HalfCodec 先例）──────────────────────────

template <typename T>
struct HalfCodec;

template <>
struct HalfCodec<__half> {
  static __half Quantize(float value) { return __float2half(value); }
  static float Decode(__half value) { return __half2float(value); }
};

template <>
struct HalfCodec<__nv_bfloat16> {
  static __nv_bfloat16 Quantize(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));  // float 是 POD → 无警告
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;  // round-to-nearest-even
    __nv_bfloat16_raw raw;
    raw.x = static_cast<unsigned short>(bits >> 16);
    return __nv_bfloat16(raw);
  }
  static float Decode(__nv_bfloat16 value) {
    const __nv_bfloat16_raw& raw =
        *reinterpret_cast<const __nv_bfloat16_raw*>(&value);
    const uint32_t widened = static_cast<uint32_t>(raw.x) << 16;
    float result = 0.0f;
    std::memcpy(&result, &widened, sizeof(widened));  // POD → POD
    return result;
  }
};

// fp32 值数组 → 量化位（dtype_code 决定目标类型；fp32 = 位原样）。
std::vector<uint8_t> QuantizeToBytes(const std::vector<float>& values, int dtype_code) {
  std::vector<uint8_t> out(values.size() * static_cast<size_t>(ElementSizeOf(dtype_code)));
  if (dtype_code == kDtypeFp32) {
    for (size_t i = 0; i < values.size(); ++i) {
      uint32_t bits = 0;
      std::memcpy(&bits, &values[i], sizeof(bits));
      std::memcpy(out.data() + i * 4, &bits, 4);
    }
    return out;
  }
  if (dtype_code == kDtypeFp16) {
    for (size_t i = 0; i < values.size(); ++i) {
      const __half h = HalfCodec<__half>::Quantize(values[i]);
      const __half_raw raw(h);  // 官方转换构造（不用 reinterpret_cast —— 无 UB）
      const uint16_t bits = raw.x;
      std::memcpy(out.data() + i * 2, &bits, 2);
    }
    return out;
  }
  for (size_t i = 0; i < values.size(); ++i) {
    const __nv_bfloat16 b = HalfCodec<__nv_bfloat16>::Quantize(values[i]);
    const __nv_bfloat16_raw raw(b);  // 官方转换构造
    const uint16_t bits = raw.x;
    std::memcpy(out.data() + i * 2, &bits, 2);
  }
  return out;
}

// 量化位 → GPU 实际看到的 fp32 值（无损解码 —— CPU 参考用它，保证两侧
// 输入**逐位相同**）。
std::vector<float> DecodeBytes(const std::vector<uint8_t>& bytes, int dtype_code,
                               size_t count) {
  std::vector<float> out(count);
  if (dtype_code == kDtypeFp32) {
    for (size_t i = 0; i < count; ++i) {
      uint32_t bits = 0;
      std::memcpy(&bits, bytes.data() + i * 4, 4);
      std::memcpy(&out[i], &bits, 4);
    }
    return out;
  }
  if (dtype_code == kDtypeFp16) {
    for (size_t i = 0; i < count; ++i) {
      uint16_t raw_bits = 0;
      std::memcpy(&raw_bits, bytes.data() + i * 2, 2);
      __half_raw raw;
      raw.x = raw_bits;
      out[i] = HalfCodec<__half>::Decode(__half(raw));
    }
    return out;
  }
  for (size_t i = 0; i < count; ++i) {
    uint16_t raw_bits = 0;
    std::memcpy(&raw_bits, bytes.data() + i * 2, 2);
    __nv_bfloat16_raw raw;
    raw.x = raw_bits;
    out[i] = HalfCodec<__nv_bfloat16>::Decode(__nv_bfloat16(raw));
  }
  return out;
}

// ── 逐元素容差比对（与 test_cudnn_conv_gpu.cc 同款；NaN 字节级判定）────────

int CompareWithTolerance(const std::vector<float>& actual,
                         const std::vector<float>& expected,
                         const Tolerance& tolerance, std::string* message) {
  if (actual.size() != expected.size()) {
    *message = "长度不一致";
    return 1;
  }
  int bad = 0;
  double worst = 0.0;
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
    const double diff = std::fabs(got - want);
    const double limit = tolerance.atol + tolerance.rtol * std::fabs(want);
    if (diff > worst) {
      worst = diff;
    }
    if (diff > limit) {
      if (bad == 0) {
        *message = "第 " + std::to_string(i) + " 个元素超差：实际 " +
                   std::to_string(got) + "，期望 " + std::to_string(want) + "，限 " +
                   std::to_string(limit);
      }
      ++bad;
    }
  }
  if (bad == 0 && message != nullptr) {
    *message = "max_abs_diff=" + std::to_string(worst);
  }
  return bad;
}

// ── im2col_nd 的 GPU 执行（原始字节进出）───────────────────────────────────

struct NdGeometry {
  int spatial_dims = 3;
  int64_t c = 0, d = 1, h = 0, w = 0;
  int64_t t = 1, r = 0, s = 0;
  int64_t pd = 1, p = 0, q = 0;
  int64_t stride_d = 1, stride_h = 1, stride_w = 1;
  int64_t pad_d = 0, pad_h = 0, pad_w = 0;
};

inline NdGeometry GeometryFrom3D(const ConvShape3D& shape) {
  NdGeometry g;
  g.spatial_dims = 3;
  g.c = shape.c;
  g.d = shape.d;
  g.h = shape.h;
  g.w = shape.wid;
  g.t = shape.t;
  g.r = shape.r;
  g.s = shape.s;
  g.pd = shape.pd;
  g.p = shape.p;
  g.q = shape.q;
  g.stride_d = shape.sd;
  g.stride_h = shape.sh;
  g.stride_w = shape.sw;
  g.pad_d = shape.phd;
  g.pad_h = shape.phh;
  g.pad_w = shape.phw;
  return g;
}

inline NdGeometry GeometryFrom2D(const ConvShape& shape) {
  NdGeometry g;
  g.spatial_dims = 2;
  g.c = shape.c;
  g.d = 1;  // 占位（2D 不读）
  g.h = shape.h;
  g.w = shape.wid;
  g.t = 1;
  g.r = shape.r;
  g.s = shape.s;
  g.pd = 1;
  g.p = shape.p;
  g.q = shape.q;
  g.stride_d = 1;
  g.stride_h = shape.sh;
  g.stride_w = shape.sw;
  g.pad_d = 0;
  g.pad_h = shape.ph;
  g.pad_w = shape.pw;
  return g;
}

// 在 GPU 上跑一次 im2col_nd（batch 固定），把 col 的原始字节读回。
bool RunIm2ColNdOnGpu(const NdGeometry& g, int element_size,
                      const std::vector<uint8_t>& x_bytes, int64_t batch,
                      std::vector<uint8_t>* col_out, std::string* error) {
  const DriverApi& api = GetDriver();
  const int64_t j_count = g.c * g.t * g.r * g.s;
  const int64_t pq_count =
      g.spatial_dims == 3 ? g.pd * g.p * g.q : g.p * g.q;
  const size_t col_bytes =
      static_cast<size_t>(j_count * pq_count) * static_cast<size_t>(element_size);

  CUdeviceptr d_x = 0;
  if (api.mem_alloc_v2(&d_x, x_bytes.size()) != CUDA_SUCCESS) {
    *error = "cuMemAlloc_v2（X）失败";
    return false;
  }
  if (api.memcpy_htod_v2(d_x, x_bytes.data(), x_bytes.size()) != CUDA_SUCCESS) {
    *error = "cuMemcpyHtoD_v2（X）失败";
    api.mem_free_v2(d_x);
    return false;
  }

  void* col = nullptr;
  const int rc = opencuda::kernels::AcquireIm2ColBuffer(col_bytes, &col);
  if (rc != 0) {
    *error = "AcquireIm2ColBuffer 返回 " + std::to_string(rc);
    api.mem_free_v2(d_x);
    return false;
  }

  opencuda::kernels::Im2ColNdProblem nd;
  nd.x = reinterpret_cast<const void*>(d_x);
  nd.col = col;
  nd.spatial_dims = g.spatial_dims;
  nd.element_size = element_size;
  nd.c_count = static_cast<int>(g.c);
  nd.d_size = static_cast<int>(g.d);
  nd.h_size = static_cast<int>(g.h);
  nd.w_size = static_cast<int>(g.w);
  nd.t_size = static_cast<int>(g.t);
  nd.r_size = static_cast<int>(g.r);
  nd.s_size = static_cast<int>(g.s);
  nd.pd_size = static_cast<int>(g.pd);
  nd.p_size = static_cast<int>(g.p);
  nd.q_size = static_cast<int>(g.q);
  nd.stride_d = static_cast<int>(g.stride_d);
  nd.stride_h = static_cast<int>(g.stride_h);
  nd.stride_w = static_cast<int>(g.stride_w);
  nd.pad_d = static_cast<int>(g.pad_d);
  nd.pad_h = static_cast<int>(g.pad_h);
  nd.pad_w = static_cast<int>(g.pad_w);
  nd.dilation_d = 1;
  nd.dilation_h = 1;
  nd.dilation_w = 1;
  nd.batch_index = static_cast<int>(batch);

  const int launch_rc = opencuda::kernels::LaunchIm2ColNd(nd, nullptr);
  if (launch_rc != 0) {
    *error = "LaunchIm2ColNd 返回 " + std::to_string(launch_rc);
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

  col_out->assign(col_bytes, 0);
  if (api.memcpy_dtoh_v2(col_out->data(), reinterpret_cast<CUdeviceptr>(col),
                         col_bytes) != CUDA_SUCCESS) {
    *error = "cuMemcpyDtoH_v2（col）失败";
    opencuda::kernels::ReleaseIm2ColBuffer(col);
    api.mem_free_v2(d_x);
    return false;
  }
  opencuda::kernels::ReleaseIm2ColBuffer(col);
  api.mem_free_v2(d_x);
  return true;
}

// ── CPU 版 3D 位级 im2col（用 cudnn 的纯函数 —— 与内核同源、独立实现）─────

std::vector<uint16_t> ReferenceIm2Col3DBits(const std::vector<uint16_t>& x_bits,
                                             const ConvShape3D& shape, int64_t batch) {
  const cudnn::ConvPlan plan = MakePlan3DFromShape(shape);
  const int64_t j_count = plan.j();
  const int64_t pq_count = plan.pq();
  std::vector<uint16_t> col(static_cast<size_t>(j_count * pq_count), 0);
  for (int64_t j = 0; j < j_count; ++j) {
    for (int64_t index = 0; index < pq_count; ++index) {
      int64_t cc = 0, tt = 0, rr = 0, ss = 0, pdd = 0, pp = 0, qq = 0;
      int64_t id = 0, ih = 0, iw = 0;
      if (!cudnn::SplitIm2ColColumn3D(j, shape.t, shape.r, shape.s, &cc, &tt, &rr, &ss)) {
        continue;
      }
      if (!cudnn::SplitIm2ColRow3D(index, shape.pd, shape.p, shape.q, &pdd, &pp, &qq)) {
        continue;
      }
      const bool valid =
          cudnn::Im2ColSourceIndex3D(plan, cc, tt, rr, ss, pdd, pp, qq, &id, &ih, &iw);
      if (valid) {
        col[static_cast<size_t>(cudnn::Im2ColFlatIndex(j, index, pq_count))] =
            x_bits[static_cast<size_t>(cudnn::XFlatIndex3D(plan, batch, cc, id, ih, iw))];
      }
    }
  }
  return col;
}

// ── 整条链（im2col_nd + GEMM）的 GPU 执行 ───────────────────────────────────

// 统一的链执行器：几何（2D 或 3D）+ batch 数 + K + dtype 代码。
// ⚠️ nd.spatial_dims 取几何自己的值 —— **2D 用例必须走 sd=2 分支**
// （那是 bf16/fp16+2D 的生产配置；不能拿退化的 sd=3 冒充）。
bool RunConvChainOnGpu(const NdGeometry& g, int64_t n, int64_t k_channels,
                       int dtype_code, const std::vector<uint8_t>& x_bytes,
                       const std::vector<uint8_t>& w_bytes,
                       std::vector<uint8_t>* y_out, std::string* error) {
  const DriverApi& api = GetDriver();
  const int element_size = ElementSizeOf(dtype_code);
  const int64_t j_count = g.c * g.t * g.r * g.s;
  const int64_t pq_count =
      g.spatial_dims == 3 ? g.pd * g.p * g.q : g.p * g.q;
  const size_t col_bytes =
      static_cast<size_t>(j_count * pq_count) * static_cast<size_t>(element_size);
  const size_t y_count =
      static_cast<size_t>(n * k_channels * pq_count) * static_cast<size_t>(element_size);

  CUdeviceptr d_x = 0;
  CUdeviceptr d_w = 0;
  CUdeviceptr d_y = 0;
  if (api.mem_alloc_v2(&d_x, x_bytes.size()) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&d_w, w_bytes.size()) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&d_y, y_count) != CUDA_SUCCESS) {
    *error = "cuMemAlloc_v2 失败";
    return false;
  }
  if (api.memcpy_htod_v2(d_x, x_bytes.data(), x_bytes.size()) != CUDA_SUCCESS ||
      api.memcpy_htod_v2(d_w, w_bytes.data(), w_bytes.size()) != CUDA_SUCCESS) {
    *error = "cuMemcpyHtoD_v2 失败";
    api.mem_free_v2(d_x);
    api.mem_free_v2(d_w);
    api.mem_free_v2(d_y);
    return false;
  }
  // Y 预置全字节 0xFF（NaN 位模式）—— beta=0 时内核**不读 C**；若结果被污染
  // 说明「不读 C」的约定被破坏（判别力的一部分）。
  {
    std::vector<uint8_t> poison(y_count, 0xFF);
    if (api.memcpy_htod_v2(d_y, poison.data(), y_count) != CUDA_SUCCESS) {
      *error = "cuMemcpyHtoD_v2（Y poison）失败";
      api.mem_free_v2(d_x);
      api.mem_free_v2(d_w);
      api.mem_free_v2(d_y);
      return false;
    }
  }

  void* col = nullptr;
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
  const size_t y_batch_bytes =
      static_cast<size_t>(k_channels) * static_cast<size_t>(pq_count) *
      static_cast<size_t>(element_size);
  // CUdeviceptr 是无符号整数；UVA 下数值等于宿主指针（与 test_cudnn_conv_gpu.cc
  // 及 im2col_launcher.cc 的 ToHostPointer 同一约定）。
  char* y_base = reinterpret_cast<char*>(static_cast<uintptr_t>(d_y));
  for (int64_t batch = 0; batch < n && ok; ++batch) {
    opencuda::kernels::Im2ColNdProblem nd;
    nd.x = reinterpret_cast<const void*>(d_x);
    nd.col = col;
    nd.spatial_dims = g.spatial_dims;
    nd.element_size = element_size;
    nd.c_count = static_cast<int>(g.c);
    nd.d_size = static_cast<int>(g.d);
    nd.h_size = static_cast<int>(g.h);
    nd.w_size = static_cast<int>(g.w);
    nd.t_size = static_cast<int>(g.t);
    nd.r_size = static_cast<int>(g.r);
    nd.s_size = static_cast<int>(g.s);
    nd.pd_size = static_cast<int>(g.pd);
    nd.p_size = static_cast<int>(g.p);
    nd.q_size = static_cast<int>(g.q);
    nd.stride_d = static_cast<int>(g.stride_d);
    nd.stride_h = static_cast<int>(g.stride_h);
    nd.stride_w = static_cast<int>(g.stride_w);
    nd.pad_d = static_cast<int>(g.pad_d);
    nd.pad_h = static_cast<int>(g.pad_h);
    nd.pad_w = static_cast<int>(g.pad_w);
    nd.dilation_d = 1;
    nd.dilation_h = 1;
    nd.dilation_w = 1;
    nd.batch_index = static_cast<int>(batch);

    const int im2col_rc = opencuda::kernels::LaunchIm2ColNd(nd, nullptr);
    if (im2col_rc != 0) {
      ok = false;
      failure = "LaunchIm2ColNd 返回 " + std::to_string(im2col_rc);
      break;
    }

    // Y 子矩阵（按字节偏移 —— 与生产路径 cudnn_conv_exec.cc 同款）。
    char* y_batch = y_base + static_cast<size_t>(batch) * y_batch_bytes;

    if (dtype_code == kDtypeFp32) {
      opencuda::kernels::GemmProblem gemm;
      gemm.a = reinterpret_cast<const void*>(d_w);
      gemm.b = col;
      gemm.c = y_batch;
      gemm.d = y_batch;
      gemm.m = static_cast<int>(k_channels);
      gemm.n = static_cast<int>(pq_count);
      gemm.k = static_cast<int>(j_count);
      gemm.lda = static_cast<int>(j_count);
      gemm.ldb = static_cast<int>(pq_count);
      gemm.ldc = static_cast<int>(pq_count);
      gemm.ldd = static_cast<int>(pq_count);
      gemm.trans_a = false;
      gemm.trans_b = false;
      gemm.row_major_a = true;
      gemm.row_major_b = true;
      gemm.row_major_c = true;
      gemm.row_major_d = true;
      gemm.alpha = 1.0f;
      gemm.beta = 0.0f;
      gemm.stream = nullptr;
      const int gemm_rc = opencuda::kernels::LaunchGemmFp32(gemm);
      if (gemm_rc != 0) {
        ok = false;
        failure = "LaunchGemmFp32 返回 " + std::to_string(gemm_rc);
        break;
      }
    } else {
      opencuda::kernels::GemmHalfProblem gemm;
      gemm.a = reinterpret_cast<const void*>(d_w);
      gemm.b = col;
      gemm.c = y_batch;
      gemm.d = y_batch;
      gemm.m = static_cast<int>(k_channels);
      gemm.n = static_cast<int>(pq_count);
      gemm.k = static_cast<int>(j_count);
      gemm.lda = static_cast<int>(j_count);
      gemm.ldb = static_cast<int>(pq_count);
      gemm.ldc = static_cast<int>(pq_count);
      gemm.ldd = static_cast<int>(pq_count);
      gemm.trans_a = false;
      gemm.trans_b = false;
      gemm.row_major_a = true;
      gemm.row_major_b = true;
      gemm.row_major_c = true;
      gemm.row_major_d = true;
      gemm.alpha = 1.0f;
      gemm.beta = 0.0f;
      gemm.bias = nullptr;
      gemm.stream = nullptr;
      const int gemm_rc = dtype_code == kDtypeFp16
                              ? opencuda::kernels::LaunchGemmHalf(gemm)
                              : opencuda::kernels::LaunchGemmBf16(gemm);
      if (gemm_rc != 0) {
        ok = false;
        failure = std::string("LaunchGemmHalf/Bf16 返回 ") + std::to_string(gemm_rc);
        break;
      }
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

  y_out->assign(y_count, 0);
  if (api.memcpy_dtoh_v2(y_out->data(), d_y, y_count) != CUDA_SUCCESS) {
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

// 3D 链入口。
bool RunConvChain3DOnGpu(const ConvShape3D& shape, int dtype_code,
                         const std::vector<uint8_t>& x_bytes,
                         const std::vector<uint8_t>& w_bytes,
                         std::vector<uint8_t>* y_out, std::string* error) {
  return RunConvChainOnGpu(GeometryFrom3D(shape), shape.n, shape.k, dtype_code,
                           x_bytes, w_bytes, y_out, error);
}

// 2D 链入口（**sd=2 分支** —— bf16/fp16+2D 的生产配置）。
bool RunConvChain2DOnGpu(const ConvShape& shape, int dtype_code,
                         const std::vector<uint8_t>& x_bytes,
                         const std::vector<uint8_t>& w_bytes,
                         std::vector<uint8_t>* y_out, std::string* error) {
  return RunConvChainOnGpu(GeometryFrom2D(shape), shape.n, shape.k, dtype_code,
                           x_bytes, w_bytes, y_out, error);
}

// ── 用例主体 ────────────────────────────────────────────────────────────────

// 3D 链用例：量化输入 → GPU 链 → 与 CPU 参考（解码值）比对。
// 容差单一来源：models.cudnn_conv 段（SA-0138 建档；三个 dtype 同读这一段）。
void ExpectChain3DMatches(const ConvShape3D& shape, int dtype_code, uint64_t seed,
                          const char* what) {
  Tolerance tolerance;
  const char* tol_dtype =
      dtype_code == kDtypeFp32 ? "fp32" : (dtype_code == kDtypeFp16 ? "fp16" : "bf16");
  if (!LoadConvTolerance(tol_dtype, &tolerance)) {
    SKIP_TEST(std::string("读不到 tolerance.json 的 models.cudnn_conv.") + tol_dtype +
              " 档位（不另写一份容差）" + ::opencuda::test::LastToleranceResolveTrace());
  }
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }

  const int64_t x_count = shape.n * shape.c * shape.d * shape.h * shape.wid;
  const int64_t w_count = shape.k * shape.c * shape.t * shape.r * shape.s;
  const int64_t pq = shape.pd * shape.p * shape.q;
  const int64_t y_count = shape.n * shape.k * pq;

  const std::vector<float> x_f = ConvRandomValues(static_cast<size_t>(x_count), seed);
  const std::vector<float> w_f = ConvRandomValues(static_cast<size_t>(w_count), seed + 1);
  const std::vector<uint8_t> x_bytes = QuantizeToBytes(x_f, dtype_code);
  const std::vector<uint8_t> w_bytes = QuantizeToBytes(w_f, dtype_code);
  // CPU 参考吃**解码后**的值（与 GPU 看到的逐位相同）。
  const std::vector<float> x_dec = DecodeBytes(x_bytes, dtype_code, static_cast<size_t>(x_count));
  const std::vector<float> w_dec = DecodeBytes(w_bytes, dtype_code, static_cast<size_t>(w_count));

  const std::vector<float> y_old(static_cast<size_t>(y_count), 0.0f);
  const std::vector<float> y_ref =
      ReferenceIm2ColThenGemm3D(x_dec, w_dec, y_old, shape);

  std::vector<uint8_t> y_bytes;
  std::string error;
  if (!RunConvChain3DOnGpu(shape, dtype_code, x_bytes, w_bytes, &y_bytes, &error)) {
    EXPECT_TRUE(false);
    std::fprintf(stderr, "    [chain3d] %s：%s\n", what, error.c_str());
    return;
  }
  const std::vector<float> y_gpu =
      DecodeBytes(y_bytes, dtype_code, static_cast<size_t>(y_count));

  std::string message;
  const int bad = CompareWithTolerance(y_gpu, y_ref, tolerance, &message);
  if (bad != 0) {
    EXPECT_TRUE(false);
    std::fprintf(stderr, "    [chain3d] %s：%d 个元素超差（%s）\n", what, bad,
                 message.c_str());
  }
}

// 2D 链用例（同上）。
void ExpectChain2DMatches(const ConvShape& shape, int dtype_code, uint64_t seed,
                          const char* what) {
  Tolerance tolerance;
  const char* tol_dtype = dtype_code == kDtypeFp16 ? "fp16" : "bf16";
  if (!LoadConvTolerance(tol_dtype, &tolerance)) {
    SKIP_TEST(std::string("读不到 tolerance.json 的 models.cudnn_conv.") + tol_dtype +
              " 档位（不另写一份容差）");
  }
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }

  const int64_t x_count = shape.n * shape.c * shape.h * shape.wid;
  const int64_t w_count = shape.k * shape.c * shape.r * shape.s;
  const int64_t pq = shape.p * shape.q;
  const int64_t y_count = shape.n * shape.k * pq;

  const std::vector<float> x_f = ConvRandomValues(static_cast<size_t>(x_count), seed);
  const std::vector<float> w_f = ConvRandomValues(static_cast<size_t>(w_count), seed + 1);
  const std::vector<uint8_t> x_bytes = QuantizeToBytes(x_f, dtype_code);
  const std::vector<uint8_t> w_bytes = QuantizeToBytes(w_f, dtype_code);
  const std::vector<float> x_dec =
      DecodeBytes(x_bytes, dtype_code, static_cast<size_t>(x_count));
  const std::vector<float> w_dec =
      DecodeBytes(w_bytes, dtype_code, static_cast<size_t>(w_count));

  const std::vector<float> y_old(static_cast<size_t>(y_count), 0.0f);
  const std::vector<float> y_ref =
      ReferenceIm2ColThenGemm(x_dec, w_dec, y_old, shape);

  std::vector<uint8_t> y_bytes;
  std::string error;
  if (!RunConvChain2DOnGpu(shape, dtype_code, x_bytes, w_bytes, &y_bytes, &error)) {
    EXPECT_TRUE(false);
    std::fprintf(stderr, "    [chain2d] %s：%s\n", what, error.c_str());
    return;
  }
  const std::vector<float> y_gpu =
      DecodeBytes(y_bytes, dtype_code, static_cast<size_t>(y_count));

  std::string message;
  const int bad = CompareWithTolerance(y_gpu, y_ref, tolerance, &message);
  if (bad != 0) {
    EXPECT_TRUE(false);
    std::fprintf(stderr, "    [chain2d] %s：%d 个元素超差（%s）\n", what, bad,
                 message.c_str());
  }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1. im2col_nd_kernel 的逐位正确性（收集 = 纯搬运）
// ════════════════════════════════════════════════════════════════════════════

TEST(CudnnConvNdGpu, Im2ColNd2DFp32IsBitwise) {
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }
  ConvShape shape;
  shape.n = 2;
  shape.c = 3;
  shape.h = 5;
  shape.wid = 6;
  shape.k = 2;
  shape.r = 3;
  shape.s = 3;
  shape.sh = 1;
  shape.sw = 2;
  shape.ph = 1;
  shape.pw = 0;
  shape.p = OfficialOutputSize(shape.h, shape.r, shape.sh, shape.ph, 1);
  shape.q = OfficialOutputSize(shape.wid, shape.s, shape.sw, shape.pw, 1);

  const std::vector<float> x =
      ConvRandomValues(static_cast<size_t>(shape.n * shape.c * shape.h * shape.wid), 11);
  const std::vector<uint8_t> x_bytes = QuantizeToBytes(x, kDtypeFp32);

  std::vector<uint8_t> col_bytes;
  std::string error;
  const NdGeometry g = GeometryFrom2D(shape);
  ASSERT_TRUE(RunIm2ColNdOnGpu(g, 4, x_bytes, 0, &col_bytes, &error));

  // CPU 参考（2D 纯函数）→ 位级比对。
  const std::vector<float> col_ref = ReferenceIm2Col(x, shape, 0);
  ASSERT_EQ(col_ref.size() * 4u, col_bytes.size());
  int bad = 0;
  for (size_t i = 0; i < col_ref.size(); ++i) {
    uint32_t bits = 0;
    std::memcpy(&bits, col_bytes.data() + i * 4, 4);
    float got = 0.0f;
    std::memcpy(&got, &bits, 4);
    if (got != col_ref[i]) {
      ++bad;
    }
  }
  EXPECT_EQ(bad, 0);
}

TEST(CudnnConvNdGpu, Im2ColNd3DFp32IsBitwise) {
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }
  ConvShape3D shape;
  shape.n = 2;
  shape.c = 2;
  shape.d = 4;
  shape.h = 5;
  shape.wid = 6;
  shape.k = 2;
  shape.t = 2;
  shape.r = 3;
  shape.s = 3;
  shape.sd = 2;
  shape.sh = 1;
  shape.sw = 2;
  shape.phd = 1;
  shape.phh = 0;
  shape.phw = 1;
  shape.pd = OfficialOutputSize(shape.d, shape.t, shape.sd, shape.phd, 1);
  shape.p = OfficialOutputSize(shape.h, shape.r, shape.sh, shape.phh, 1);
  shape.q = OfficialOutputSize(shape.wid, shape.s, shape.sw, shape.phw, 1);

  const std::vector<float> x = ConvRandomValues(
      static_cast<size_t>(shape.n * shape.c * shape.d * shape.h * shape.wid), 22);
  const std::vector<uint8_t> x_bytes = QuantizeToBytes(x, kDtypeFp32);

  std::vector<uint8_t> col_bytes;
  std::string error;
  const NdGeometry g = GeometryFrom3D(shape);
  ASSERT_TRUE(RunIm2ColNdOnGpu(g, 4, x_bytes, 1, &col_bytes, &error));

  const std::vector<float> col_ref = ReferenceIm2Col3D(x, shape, 1);
  ASSERT_EQ(col_ref.size() * 4u, col_bytes.size());
  int bad = 0;
  for (size_t i = 0; i < col_ref.size(); ++i) {
    uint32_t bits = 0;
    std::memcpy(&bits, col_bytes.data() + i * 4, 4);
    float got = 0.0f;
    std::memcpy(&got, &bits, 4);
    if (got != col_ref[i]) {
      ++bad;
    }
  }
  EXPECT_EQ(bad, 0);
}

TEST(CudnnConvNdGpu, Im2ColNd3DHalfIsBitwise) {
  // bf16 与 fp16 共用 sd=3/es=2 的位搬运路径 → 两种位模式各钉一遍。
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }
  ConvShape3D shape;
  shape.n = 1;
  shape.c = 3;
  shape.d = 2;
  shape.h = 14;
  shape.wid = 14;
  shape.k = 8;
  shape.t = 2;
  shape.r = 14;
  shape.s = 14;
  shape.sd = 2;
  shape.sh = 14;
  shape.sw = 14;
  shape.phd = 0;
  shape.phh = 0;
  shape.phw = 0;
  shape.pd = OfficialOutputSize(shape.d, shape.t, shape.sd, shape.phd, 1);
  shape.p = OfficialOutputSize(shape.h, shape.r, shape.sh, shape.phh, 1);
  shape.q = OfficialOutputSize(shape.wid, shape.s, shape.sw, shape.phw, 1);

  const int64_t x_count = shape.n * shape.c * shape.d * shape.h * shape.wid;
  const std::vector<float> x_f =
      ConvRandomValues(static_cast<size_t>(x_count), 33);

  for (const int dtype_code : {kDtypeBf16, kDtypeFp16}) {
    // x_bytes 就是量化后的位模式（GPU 上传的就是它）→ CPU 参考直接按位收集。
    const std::vector<uint8_t> x_bytes = QuantizeToBytes(x_f, dtype_code);
    std::vector<uint16_t> x_bits(static_cast<size_t>(x_count));
    for (int64_t i = 0; i < x_count; ++i) {
      uint16_t bits = 0;
      std::memcpy(&bits, x_bytes.data() + static_cast<size_t>(i) * 2, 2);
      x_bits[static_cast<size_t>(i)] = bits;
    }
    const std::vector<uint16_t> col_ref = ReferenceIm2Col3DBits(x_bits, shape, 0);

    std::vector<uint8_t> col_bytes;
    std::string error;
    const NdGeometry g = GeometryFrom3D(shape);
    ASSERT_TRUE(RunIm2ColNdOnGpu(g, 2, x_bytes, 0, &col_bytes, &error));
    ASSERT_EQ(col_ref.size() * 2u, col_bytes.size());
    int bad = 0;
    for (size_t i = 0; i < col_ref.size(); ++i) {
      uint16_t got = 0;
      std::memcpy(&got, col_bytes.data() + i * 2, 2);
      if (got != col_ref[i]) {
        ++bad;
      }
    }
    EXPECT_EQ(bad, 0);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 2. 整条链 vs CPU 参考（新档容差；读不到档就 SKIP）
// ════════════════════════════════════════════════════════════════════════════

TEST(CudnnConvNdGpu, Conv3DFp32ChainMatchesReference) {
  ConvShape3D shape;
  shape.n = 2;
  shape.c = 3;
  shape.d = 4;
  shape.h = 5;
  shape.wid = 6;
  shape.k = 4;
  shape.t = 2;
  shape.r = 3;
  shape.s = 3;
  shape.sd = 1;
  shape.sh = 2;
  shape.sw = 1;
  shape.phd = 0;
  shape.phh = 1;
  shape.phw = 1;
  shape.pd = OfficialOutputSize(shape.d, shape.t, shape.sd, shape.phd, 1);
  shape.p = OfficialOutputSize(shape.h, shape.r, shape.sh, shape.phh, 1);
  shape.q = OfficialOutputSize(shape.wid, shape.s, shape.sw, shape.phw, 1);
  ExpectChain3DMatches(shape, kDtypeFp32, 44, "3D fp32（stride/pad 混合）");
}

TEST(CudnnConvNdGpu, Conv2dBf16ChainMatchesReference) {
  ConvShape shape;
  shape.n = 2;
  shape.c = 4;
  shape.h = 9;
  shape.wid = 9;
  shape.k = 6;
  shape.r = 3;
  shape.s = 3;
  shape.sh = 1;
  shape.sw = 1;
  shape.ph = 1;
  shape.pw = 1;
  shape.p = OfficialOutputSize(shape.h, shape.r, shape.sh, shape.ph, 1);
  shape.q = OfficialOutputSize(shape.wid, shape.s, shape.sw, shape.pw, 1);
  ExpectChain2DMatches(shape, kDtypeBf16, 55, "2D bf16");
}

TEST(CudnnConvNdGpu, Conv2dFp16ChainMatchesReference) {
  ConvShape shape;
  shape.n = 1;
  shape.c = 3;
  shape.h = 8;
  shape.wid = 8;
  shape.k = 5;
  shape.r = 3;
  shape.s = 3;
  shape.sh = 2;
  shape.sw = 2;
  shape.ph = 1;
  shape.pw = 1;
  shape.p = OfficialOutputSize(shape.h, shape.r, shape.sh, shape.ph, 1);
  shape.q = OfficialOutputSize(shape.wid, shape.s, shape.sw, shape.pw, 1);
  ExpectChain2DMatches(shape, kDtypeFp16, 66, "2D fp16（stride=2）");
}

TEST(CudnnConvNdGpu, Conv3DBf16MinerUShapeChainMatchesReference) {
  // MinerU（Qwen2VL patch-embed）的真实形状类：
  //   Conv3d(3, 1280, kernel=(2,14,14), stride=(2,14,14))，bf16。
  // PQ = 1 → GEMM 走 **gemv_row** 路径（m=1280, n=1, k=J=3*2*14*14=1176）。
  ConvShape3D shape;
  shape.n = 4;
  shape.c = 3;
  shape.d = 2;
  shape.h = 14;
  shape.wid = 14;
  shape.k = 1280;
  shape.t = 2;
  shape.r = 14;
  shape.s = 14;
  shape.sd = 2;
  shape.sh = 14;
  shape.sw = 14;
  shape.phd = 0;
  shape.phh = 0;
  shape.phw = 0;
  shape.pd = OfficialOutputSize(shape.d, shape.t, shape.sd, shape.phd, 1);
  shape.p = OfficialOutputSize(shape.h, shape.r, shape.sh, shape.phh, 1);
  shape.q = OfficialOutputSize(shape.wid, shape.s, shape.sw, shape.phw, 1);
  ExpectChain3DMatches(shape, kDtypeBf16, 77, "3D bf16 MinerU 形状类（GEMV 路径）");
}

TEST(CudnnConvNdGpu, Conv3DBf16WmmaPathChainMatchesReference) {
  // stride=1 / pad=1 → PQ = 5*17*17 = 1445 > 1 → **WMMA** 路径（m=8, n=1445）。
  ConvShape3D shape;
  shape.n = 1;
  shape.c = 4;
  shape.d = 5;
  shape.h = 17;
  shape.wid = 17;
  shape.k = 8;
  shape.t = 3;
  shape.r = 3;
  shape.s = 3;
  shape.sd = 1;
  shape.sh = 1;
  shape.sw = 1;
  shape.phd = 1;
  shape.phh = 1;
  shape.phw = 1;
  shape.pd = OfficialOutputSize(shape.d, shape.t, shape.sd, shape.phd, 1);
  shape.p = OfficialOutputSize(shape.h, shape.r, shape.sh, shape.phh, 1);
  shape.q = OfficialOutputSize(shape.wid, shape.s, shape.sw, shape.phw, 1);
  ExpectChain3DMatches(shape, kDtypeBf16, 88, "3D bf16（WMMA 路径）");
}

TEST(CudnnConvNdGpu, Conv3DFp16ChainMatchesReference) {
  ConvShape3D shape;
  shape.n = 1;
  shape.c = 3;
  shape.d = 3;
  shape.h = 6;
  shape.wid = 6;
  shape.k = 4;
  shape.t = 2;
  shape.r = 3;
  shape.s = 3;
  shape.sd = 1;
  shape.sh = 1;
  shape.sw = 2;
  shape.phd = 0;
  shape.phh = 1;
  shape.phw = 0;
  shape.pd = OfficialOutputSize(shape.d, shape.t, shape.sd, shape.phd, 1);
  shape.p = OfficialOutputSize(shape.h, shape.r, shape.sh, shape.phh, 1);
  shape.q = OfficialOutputSize(shape.wid, shape.s, shape.sw, shape.phw, 1);
  ExpectChain3DMatches(shape, kDtypeFp16, 99, "3D fp16");
}

// ════════════════════════════════════════════════════════════════════════════
// 3. 判别力（竞争假设对照）：错误实现必须超出容差
// ════════════════════════════════════════════════════════════════════════════

TEST(CudnnConvNdGpu, ComparatorDetectsFlippedKernel) {
  // 竞争假设：把 W 的 (r, s) 反序（kernel 翻转）—— 这是「padding/下标搞错」
  // 类错误的典型形态。正确比对必须判它**超差**（bad > 0），否则比对本身
  // 没有判别力（「怎么比都绿」= 假绿）。
  Tolerance tolerance;
  if (!LoadConvTolerance("bf16", &tolerance)) {
    SKIP_TEST("读不到 tolerance.json 的 models.cudnn_conv.bf16 档位");
  }
  if (!EnsureCurrentContext()) {
    SKIP_TEST("建不出 CUDA 上下文（当前环境没有可用 GPU？）");
  }

  ConvShape shape;
  shape.n = 1;
  shape.c = 3;
  shape.h = 7;
  shape.wid = 7;
  shape.k = 4;
  shape.r = 3;
  shape.s = 3;
  shape.sh = 1;
  shape.sw = 1;
  shape.ph = 1;
  shape.pw = 1;
  shape.p = OfficialOutputSize(shape.h, shape.r, shape.sh, shape.ph, 1);
  shape.q = OfficialOutputSize(shape.wid, shape.s, shape.sw, shape.pw, 1);

  const int64_t x_count = shape.n * shape.c * shape.h * shape.wid;
  const int64_t w_count = shape.k * shape.c * shape.r * shape.s;
  const int64_t y_count = shape.n * shape.k * shape.p * shape.q;

  const std::vector<float> x_f = ConvRandomValues(static_cast<size_t>(x_count), 123);
  const std::vector<float> w_f = ConvRandomValues(static_cast<size_t>(w_count), 124);
  const std::vector<uint8_t> x_bytes = QuantizeToBytes(x_f, kDtypeBf16);
  const std::vector<uint8_t> w_bytes = QuantizeToBytes(w_f, kDtypeBf16);
  const std::vector<float> x_dec =
      DecodeBytes(x_bytes, kDtypeBf16, static_cast<size_t>(x_count));
  const std::vector<float> w_dec =
      DecodeBytes(w_bytes, kDtypeBf16, static_cast<size_t>(w_count));

  // 翻转 W 的 (r, s)：w[k][c][r][s] → w[k][c][R-1-r][S-1-s]
  std::vector<float> w_flipped = w_dec;
  for (int64_t kk = 0; kk < shape.k; ++kk) {
    for (int64_t cc = 0; cc < shape.c; ++cc) {
      for (int64_t rr = 0; rr < shape.r; ++rr) {
        for (int64_t ss = 0; ss < shape.s; ++ss) {
          const size_t src =
              static_cast<size_t>(((kk * shape.c + cc) * shape.r + rr) * shape.s + ss);
          const size_t dst =
              static_cast<size_t>(((kk * shape.c + cc) * shape.r +
                                   (shape.r - 1 - rr)) * shape.s +
                                  (shape.s - 1 - ss));
          w_flipped[dst] = w_dec[src];
        }
      }
    }
  }

  const std::vector<float> y_old(static_cast<size_t>(y_count), 0.0f);
  const std::vector<float> y_ref_correct =
      ReferenceIm2ColThenGemm(x_dec, w_dec, y_old, shape);
  const std::vector<float> y_ref_flipped =
      ReferenceIm2ColThenGemm(x_dec, w_flipped, y_old, shape);

  std::vector<uint8_t> y_bytes;
  std::string error;
  ASSERT_TRUE(RunConvChain2DOnGpu(shape, kDtypeBf16, x_bytes, w_bytes, &y_bytes,
                                  &error));
  const std::vector<float> y_gpu =
      DecodeBytes(y_bytes, kDtypeBf16, static_cast<size_t>(y_count));

  // ① 与正确参考：必须档位内（bad == 0）。
  std::string message;
  const int bad_correct = CompareWithTolerance(y_gpu, y_ref_correct, tolerance, &message);
  EXPECT_EQ(bad_correct, 0);

  // ② 与翻转参考：必须超差（bad > 0）—— 判别力证明。
  //    （随机输入下翻转 kernel 的结果必然不同；若两者逐位相同说明用例本身
  //    无判别力 —— 那是用例 bug，不是「通过」。）
  const int bad_flipped =
      CompareWithTolerance(y_gpu, y_ref_flipped, tolerance, &message);
  EXPECT_TRUE(bad_flipped > 0);
}
