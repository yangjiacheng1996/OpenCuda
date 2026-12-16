// OpenCuda · cuDNN · 批 C1 conv legacy 族 —— 共享辅助（SA-0141 · 内部头，不导出）
//
// 任务：T-cudnn-v1-c1-convlegacy
//
// 3 个实现文件（cudnn_c1_forward.cc / cudnn_c1_backward.cc）共用的：
//   * 官方 getter 解析（ResolveAs → 改名副本，**不解引用**不透明结构）：
//     conv desc（Nd/2d/mathType/groupCount）、filter desc、activation desc；
//     tensor desc 复用 cudnn_b1_common.h（TensorSnapshot/ReadTensorSnapshot/
//     IsContiguous/ReadScalarAsDouble/ResolveStreamChoice）。
//   * 准入判据的共享片段（dtype/compute 配对、通道一致性、输出维公式）。
//   * legacy desc → ConvPlan 的构建（Forward 路径复用 own-conv 内核 ——
//     **第 18 次预警的判别结论**：ExecuteOwnConv/ConvPlan 是纯结构体 + 公开
//     函数，legacy 面自建 ConvPlan 即可复用，**不改任何既有文件**）。
//
// ── desc 状态读取纪律（cudnn 特有；SA-0138 ResolveAs 模式）────────────────────
//
//   conv/filter/act desc 是 policy（官方持有状态）—— 本头**只经官方 getter 读**
//   （ResolveAs 解析到改名副本），不解引用不透明结构、不接管 desc 生命周期。
//   读不到不猜 → 准入拒绝（kRejectDescGetter）→ 转发。
//
// ── conv Nd getter 的 req 陷阱（SA-0141 探针钉死；B2「getter 请求 8 出垃圾」
//     教训的 conv 版）──────────────────────────────────────────────────────────
//
//   cudnnGetConvolutionNdDescriptor 的 arrayLengthRequested **必须等于**desc 的
//   实际空间秩：req=8 对 2D/3D desc **恒 3000 且不出参**（哨兵实证）；
//   req=2 对 3D desc 返回 3000→rc=0 但**只填前 2 维**（len=3 如实）；
//   req=3 对 3D desc 全填 rc=0。→ 本协议：先 req=2，len==2 即 2D；len==3 再
//   req=3；其余 → 读不到 → 转发。get_conv_2d 对 Nd-set 的 2D desc 也可用
//   （rc=0 全对），但只覆盖 2D → 统一走 Nd 协议。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_C1_COMMON_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_C1_COMMON_H_

#include <cudnn.h>

#include <cstdint>
#include <string>

#include "forward/forward_dispatch.h"
#include "libcudart/cudnn/cudnn_b1_common.h"
#include "libcudart/cudnn/cudnn_conv_plan.h"

namespace opencuda {
namespace cudnn {
namespace c1 {

using namespace opencuda::cudnn::b1;  // TensorSnapshot 等（B1 已钉死的读取件）

// ── 官方公开 getter（**只读**；decltype 取指针类型不触发 -Wdeprecated）────────

using GetConvNdFn = decltype(&::cudnnGetConvolutionNdDescriptor);
using GetConvMathTypeFn = decltype(&::cudnnGetConvolutionMathType);
using GetConvGroupCountFn = decltype(&::cudnnGetConvolutionGroupCount);
using GetFilterNdFn = decltype(&::cudnnGetFilterNdDescriptor);

inline GetConvNdFn ResolveGetConvNd() {
  return opencuda::forward::ResolveAs<GetConvNdFn>(
      "cudnnGetConvolutionNdDescriptor", "cudnn");
}
inline GetConvMathTypeFn ResolveGetConvMathType() {
  return opencuda::forward::ResolveAs<GetConvMathTypeFn>(
      "cudnnGetConvolutionMathType", "cudnn");
}
inline GetConvGroupCountFn ResolveGetConvGroupCount() {
  return opencuda::forward::ResolveAs<GetConvGroupCountFn>(
      "cudnnGetConvolutionGroupCount", "cudnn");
}
inline GetFilterNdFn ResolveGetFilterNd() {
  return opencuda::forward::ResolveAs<GetFilterNdFn>(
      "cudnnGetFilterNdDescriptor", "cudnn");
}

// ── filter desc 快照（经官方 getter；读不到不猜）──────────────────────────────

struct FilterSnapshot {
  int data_type = -1;
  int format = -1;  // cudnnTensorFormat_t（0=NCHW 1=NHWC）
  int nb_dims = -1;
  int dims[kMaxTensorDims] = {};
};

inline bool ReadFilterSnapshot(GetFilterNdFn getter,
                               const cudnnFilterDescriptor_t desc,
                               FilterSnapshot* out) {
  if (getter == nullptr || desc == nullptr || out == nullptr) {
    return false;
  }
  cudnnDataType_t type = CUDNN_DATA_FLOAT;
  cudnnTensorFormat_t format = CUDNN_TENSOR_NCHW;
  int nb = -1;
  int dims[kMaxTensorDims] = {};
  if (getter(desc, kMaxTensorDims, &type, &format, &nb, dims) !=
      CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->data_type = static_cast<int>(type);
  out->format = static_cast<int>(format);
  out->nb_dims = nb;
  for (int i = 0; i < kMaxTensorDims; ++i) {
    out->dims[i] = dims[i];
  }
  return true;
}

// ── conv desc 快照（getter 协议见文件头「req 陷阱」）──────────────────────────

struct ConvDescSnapshot {
  int spatial = -1;             // 实际空间秩（2 或 3；1 → 读不到）
  int pad[3] = {};
  int stride[3] = {};
  int dil[3] = {};
  int mode = -1;                // cudnnConvolutionMode_t（0=CONVOLUTION 1=CROSS_CORRELATION）
  int compute_type = -1;        // cudnnDataType_t
  int math_type = -1;           // cudnnMathType_t（0=DEFAULT 1=TENSOR_OP 2=ALLOW_CONV 3=FMA）
  int group = -1;               // group count（默认 1）
};

inline bool ReadConvSnapshot(const cudnnConvolutionDescriptor_t desc,
                             ConvDescSnapshot* out) {
  if (desc == nullptr || out == nullptr) {
    return false;
  }
  GetConvNdFn getter = ResolveGetConvNd();
  GetConvMathTypeFn math_getter = ResolveGetConvMathType();
  GetConvGroupCountFn group_getter = ResolveGetConvGroupCount();
  if (getter == nullptr || math_getter == nullptr || group_getter == nullptr) {
    return false;
  }

  *out = ConvDescSnapshot();
  int len = -1;
  int pad[3] = {};
  int stride[3] = {};
  int dil[3] = {};
  cudnnConvolutionMode_t mode = CUDNN_CONVOLUTION;
  cudnnDataType_t compute = CUDNN_DATA_DOUBLE;

  // 第一步：req=2。len==2 → 2D 全填；len==3 → 3D 只填了前 2 维（需再 req=3）；
  // 其余（rc≠0 / len==1 / len>3）→ 读不到。
  if (getter(desc, 2, &len, pad, stride, dil, &mode, &compute) !=
      CUDNN_STATUS_SUCCESS) {
    return false;
  }
  if (len == 2) {
    out->spatial = 2;
  } else if (len == 3) {
    if (getter(desc, 3, &len, pad, stride, dil, &mode, &compute) !=
        CUDNN_STATUS_SUCCESS) {
      return false;
    }
    if (len != 3) {
      return false;
    }
    out->spatial = 3;
  } else {
    return false;  // len==1（1D）或异常 → 不准入（官方对 1D conv 也 3000）。
  }
  for (int i = 0; i < 3; ++i) {
    out->pad[i] = pad[i];
    out->stride[i] = stride[i];
    out->dil[i] = dil[i];
  }
  out->mode = static_cast<int>(mode);
  out->compute_type = static_cast<int>(compute);

  cudnnMathType_t math = CUDNN_DEFAULT_MATH;
  if (math_getter(desc, &math) != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->math_type = static_cast<int>(math);

  int group = -1;
  if (group_getter(desc, &group) != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->group = group;
  return true;
}

// ── activation desc 快照（fused 用；B1 同款 getter）───────────────────────────

struct ActSnapshot {
  int mode = -1;
  int nanopt = -1;
  double coef = 0.0;
};

inline bool ReadActSnapshot(const cudnnActivationDescriptor_t desc,
                            ActSnapshot* out) {
  if (desc == nullptr || out == nullptr) {
    return false;
  }
  GetActivationDescriptorFn getter = ResolveGetActivationDescriptor();
  if (getter == nullptr) {
    return false;
  }
  cudnnActivationMode_t mode = CUDNN_ACTIVATION_SIGMOID;
  cudnnNanPropagation_t nanopt = CUDNN_NOT_PROPAGATE_NAN;
  double coef = 0.0;
  if (getter(desc, &mode, &nanopt, &coef) != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->mode = static_cast<int>(mode);
  out->nanopt = static_cast<int>(nanopt);
  out->coef = coef;
  return true;
}

// ── 共享准入片段 ──────────────────────────────────────────────────────────────

// dtype → 期望的 convDesc computeType（探针配对实证：fp32/fp16/bf16 张量 →
// FLOAT 计算；fp64 张量 → DOUBLE 计算）。不在表内 → -1（不准入）。
inline int ExpectedComputeType(int dtype) {
  switch (dtype) {
    case 0:  // CUDNN_DATA_FLOAT
    case 2:  // CUDNN_DATA_HALF
    case 9:  // CUDNN_DATA_BFLOAT16
      return 0;  // CUDNN_DATA_FLOAT
    case 1:  // CUDNN_DATA_DOUBLE
      return 1;  // CUDNN_DATA_DOUBLE
    default:
      return -1;
  }
}

// cudnnDataType_t → ConvPlan 的 DataType（own-conv 内核准入集 {fp32,fp16,bf16}）。
inline bool MapPlanDataType(int dtype, DataType* out) {
  switch (dtype) {
    case 0:
      *out = DataType::kFloat;
      return true;
    case 2:
      *out = DataType::kHalf;
      return true;
    case 9:
      *out = DataType::kBfloat16;
      return true;
    default:
      return false;
  }
}

// rank-4 NCHW 连续快照的通道/空间维提取（dims = [N,C,H,W]）。
inline bool Rank4Contiguous(const TensorSnapshot& s, long long* n, long long* c,
                            long long* h, long long* w) {
  if (s.nb_dims != 4 || !IsContiguous(s)) {
    return false;
  }
  for (int d = 0; d < 4; ++d) {
    if (s.dims[d] <= 0) {
      return false;
    }
  }
  *n = s.dims[0];
  *c = s.dims[1];
  *h = s.dims[2];
  *w = s.dims[3];
  return true;
}

// rank-4 filter（KCRS）提取（dims = [K,C,R,S]）。
inline bool Rank4Filter(const FilterSnapshot& s, long long* k, long long* c,
                        long long* r, long long* ss) {
  if (s.nb_dims != 4 || s.format != 0) {  // 0 = NCHW
    return false;
  }
  for (int d = 0; d < 4; ++d) {
    if (s.dims[d] <= 0) {
      return false;
    }
  }
  *k = s.dims[0];
  *c = s.dims[1];
  *r = s.dims[2];
  *ss = s.dims[3];
  return true;
}

// 溢出防御的乘积（任一因子 ≤ 0 或溢出 → false）。
inline bool SafeProduct(long long a, long long b, long long* out) {
  if (a <= 0 || b <= 0) {
    return false;
  }
  const long long max_ll = 4611686018427387903LL;  // ~2^62，防御性上界
  if (a > max_ll / b) {
    return false;
  }
  *out = a * b;
  return true;
}

// ── legacy desc → ConvPlan（Forward 路径；2D + dil=1 + beta=0 + fp32/fp16/bf16）──
//
// 判据全部显式（与 MakeConvPlan 的 legacy 对应子集一致）；任何一条不过 → false
// 且 *reason 填拒绝原因枚举（cudnn_c1_admit_stats.h）。**宁可转发，不要差不多对**。
inline bool BuildLegacyConvPlan(const TensorSnapshot& xs,
                                const FilterSnapshot& ws,
                                const ConvDescSnapshot& cd,
                                const TensorSnapshot& ys, double alpha,
                                double beta, const void* x, const void* w,
                                void* y, ConvPlan* plan, int* reason) {
  auto reject = [reason](int r) {
    if (reason != nullptr) *reason = r;
    return false;
  };
  if (plan == nullptr) {
    return reject(kRejectShape);
  }
  *plan = ConvPlan();

  // ── 几何：2D（spatial==2）+ rank-4 + NCHW filter ──────────────────────────
  if (cd.spatial != 2) {
    return reject(kRejectRank);  // 3D legacy 未钉死 → 转发（v1 只收 2D）。
  }
  long long xn, xc, xh, xw;
  if (!Rank4Contiguous(xs, &xn, &xc, &xh, &xw)) {
    return reject(kRejectNonContiguous);
  }
  long long wk, wc, wr, ws2;
  if (!Rank4Filter(ws, &wk, &wc, &wr, &ws2)) {
    return reject(kRejectFilterFormat);
  }
  // x 与 filter 的 C 一致（group=1 的前提；group 判据在调用方已查）。
  if (xc != wc) {
    return reject(kRejectShape);
  }
  // y 维数 = 公式推出值（官方公式；越界 → 0 → 拒）。
  const long long yp = ConvOutputSize(xh, wr, cd.stride[0], cd.pad[0],
                                      cd.dil[0]);
  const long long yq = ConvOutputSize(xw, ws2, cd.stride[1], cd.pad[1],
                                      cd.dil[1]);
  if (yp <= 0 || yq <= 0) {
    return reject(kRejectShape);
  }
  if (ys.nb_dims != 4 || !IsContiguous(ys)) {
    return reject(kRejectNonContiguous);
  }
  if (ys.dims[0] != xn || ys.dims[1] != wk || ys.dims[2] != yp ||
      ys.dims[3] != yq) {
    return reject(kRejectShape);
  }
  // ── dilation == 1（fwd v1：im2col 路径只在 dil=1 上有 SA-0029/0138 差分
  //      证据；dgrad/wgrad 的 gather 公式不受此限 —— 逐符号决策见报告）──────
  if (cd.dil[0] != 1 || cd.dil[1] != 1) {
    return reject(kRejectDilation);
  }
  // ── beta == 0（部分失败回退污染纪律 —— MakeConvPlan 同款理由）─────────────
  if (beta != 0.0) {
    return reject(kRejectBeta);
  }
  // ── dtype ∈ {fp32, fp16, bf16} 且三者一致 ─────────────────────────────────
  DataType plan_dtype;
  if (!MapPlanDataType(xs.data_type, &plan_dtype)) {
    return reject(kRejectDataType);
  }
  if (xs.data_type != ys.data_type || xs.data_type != ws.data_type) {
    return reject(kRejectDataType);
  }
  // ── 溢出防御（元素总数 ≤ 2^62；内核 int32 维度由 ExecuteOwnConv 复查）─────
  long long tmp = 0;
  if (!SafeProduct(xn, xc, &tmp) || !SafeProduct(tmp, xh, &tmp) ||
      !SafeProduct(tmp, xw, &tmp)) {
    return reject(kRejectShape);
  }
  if (!SafeProduct(wk, wc, &tmp) || !SafeProduct(tmp, wr, &tmp) ||
      !SafeProduct(tmp, ws2, &tmp)) {
    return reject(kRejectShape);
  }
  if (!SafeProduct(xn, wk, &tmp) || !SafeProduct(tmp, yp, &tmp) ||
      !SafeProduct(tmp, yq, &tmp)) {
    return reject(kRejectShape);
  }

  // ── 填 ConvPlan（2D 中性缺省：spatial_dims=2, t=1, pd=0, *_d=1/0）─────────
  plan->batch = xn;
  plan->c = xc;
  plan->h = xh;
  plan->w = xw;
  plan->k = wk;
  plan->r = wr;
  plan->s = ws2;
  plan->p = yp;
  plan->q = yq;
  plan->stride_h = cd.stride[0];
  plan->stride_w = cd.stride[1];
  plan->pad_h = cd.pad[0];
  plan->pad_w = cd.pad[1];
  plan->dilation_h = 1;  // 已核 == 1
  plan->dilation_w = 1;
  plan->spatial_dims = 2;
  plan->dtype = plan_dtype;
  plan->alpha = static_cast<float>(alpha);
  plan->beta = 0.0f;     // 已核 == 0
  plan->x_ptr = x;
  plan->w_ptr = w;
  plan->y_ptr = y;
  if (reason != nullptr) {
    *reason = kRejectNone;
  }
  return true;
}

}  // namespace c1
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_C1_COMMON_H_
