// OpenCuda · cuDNN · 批 B1 小算子 —— 共享辅助（SA-0139 · 内部头，不导出）
//
// 任务：T-cudnn-v1-b1-smallops
//
// 5 个实现文件（cudnn_b1_softmax/activation/optensor/reducetensor/addscale.cc）
// 共用的：官方 getter 解析（ResolveAs → 改名副本，**不解引用**不透明结构）、
// 张量描述符快照 + 连续性/形状判据、alpha/beta 标量读取（逐 dtype 规则）、
// 流三态判据（复用 cudnn_conv_stream.h）。
//
// ── desc 状态读取纪律（cudnn 特有；SA-0138 ResolveAs 模式）────────────────────
//
//   activation/optensor/reducetensor 的 desc 是 policy（官方持有状态）——
//   本头**只经官方 getter 读**（ResolveAs 解析到改名副本），不解引用不透明
//   结构、不接管 desc 生命周期（Create/Destroy 是 policy，不碰）。
//   读不到不猜 → 准入拒绝（kRejectDescGetter）→ 转发。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_B1_COMMON_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_B1_COMMON_H_

#include <cudnn.h>

#include <cstdint>
#include <limits>

#include "forward/forward_dispatch.h"
#include "libcudart/cudnn/cudnn_conv_stream.h"

namespace opencuda {
namespace cudnn {
namespace b1 {

// ── 官方公开 getter（**只读**，不解引用官方不透明结构体 —— §7.2 红线）──────────
//
// ⚠️ 走转发层解析（ResolveAs → 改名副本的绝对路径 dlopen），而不是直接调我们
//    自己的弱桩 —— 后者会多记一次调用计数，污染 coverage（SA-0029 同款）。
// 这些声明带 CUDNN_DEPRECATED —— decltype(&::sym) 取指针类型不触发
// -Wdeprecated-declarations（SA-0102/0107 同款，本环境零警告实证）。

using GetStreamFn = decltype(&::cudnnGetStream);
using GetTensorNdDescriptorFn = decltype(&::cudnnGetTensorNdDescriptor);
using GetActivationDescriptorFn = decltype(&::cudnnGetActivationDescriptor);
using GetActivationDescriptorSwishBetaFn =
    decltype(&::cudnnGetActivationDescriptorSwishBeta);
using GetOpTensorDescriptorFn = decltype(&::cudnnGetOpTensorDescriptor);
using GetReduceTensorDescriptorFn = decltype(&::cudnnGetReduceTensorDescriptor);
using GetReductionWorkspaceSizeFn = decltype(&::cudnnGetReductionWorkspaceSize);

inline GetStreamFn ResolveGetStream() {
  return opencuda::forward::ResolveAs<GetStreamFn>("cudnnGetStream", "cudnn");
}
inline GetTensorNdDescriptorFn ResolveGetTensorNdDescriptor() {
  return opencuda::forward::ResolveAs<GetTensorNdDescriptorFn>(
      "cudnnGetTensorNdDescriptor", "cudnn");
}
inline GetActivationDescriptorFn ResolveGetActivationDescriptor() {
  return opencuda::forward::ResolveAs<GetActivationDescriptorFn>(
      "cudnnGetActivationDescriptor", "cudnn");
}
inline GetActivationDescriptorSwishBetaFn
ResolveGetActivationDescriptorSwishBeta() {
  return opencuda::forward::ResolveAs<GetActivationDescriptorSwishBetaFn>(
      "cudnnGetActivationDescriptorSwishBeta", "cudnn");
}
inline GetOpTensorDescriptorFn ResolveGetOpTensorDescriptor() {
  return opencuda::forward::ResolveAs<GetOpTensorDescriptorFn>(
      "cudnnGetOpTensorDescriptor", "cudnn");
}
inline GetReduceTensorDescriptorFn ResolveGetReduceTensorDescriptor() {
  return opencuda::forward::ResolveAs<GetReduceTensorDescriptorFn>(
      "cudnnGetReduceTensorDescriptor", "cudnn");
}
inline GetReductionWorkspaceSizeFn ResolveGetReductionWorkspaceSize() {
  return opencuda::forward::ResolveAs<GetReductionWorkspaceSizeFn>(
      "cudnnGetReductionWorkspaceSize", "cudnn");
}

// ── 流三态判据（复用 cudnn_conv_stream.h 的纯函数）────────────────────────────
// 问官方要流 → StreamChoice（用哪条流 + 要不要同步）。getter 解析不到 / 出错
// → kFallbackAndSync（默认流 + 返回前同步）。
// ⚠️ cudnnGetStream 的出参是 cudaStream_t*（= CUstream_st**），不是 void**
// （cudnn_conv_exec.cc 同款：先收 cudaStream_t 再 reinterpret_cast<void*>）。
inline opencuda::cudnn::StreamChoice ResolveStreamChoice(cudnnHandle_t handle) {
  cudaStream_t official_stream = nullptr;
  GetStreamFn get_stream = ResolveGetStream();
  const bool getter_ok =
      (get_stream != nullptr) &&
      (get_stream(handle, &official_stream) == CUDNN_STATUS_SUCCESS);
  return opencuda::cudnn::DecideStream(getter_ok,
                                       reinterpret_cast<void*>(official_stream));
}

// ── 张量描述符快照（经官方 getter 读；读不到不猜）──────────────────────────────

constexpr int kMaxTensorDims = 8;  // CUDNN_DIM_MAX（公开头 cudnn_graph.h）

struct TensorSnapshot {
  int data_type = -1;
  int nb_dims = -1;
  int dims[kMaxTensorDims] = {};
  int strides[kMaxTensorDims] = {};
};

// 读张量描述符（nbDimsRequested=8）。成功 → true。
inline bool ReadTensorSnapshot(GetTensorNdDescriptorFn getter,
                               const cudnnTensorDescriptor_t desc,
                               TensorSnapshot* out) {
  if (getter == nullptr || desc == nullptr) {
    return false;
  }
  cudnnDataType_t type = CUDNN_DATA_FLOAT;
  int nb = -1;
  int dims[kMaxTensorDims] = {};
  int strides[kMaxTensorDims] = {};
  const cudnnStatus_t rc =
      getter(desc, kMaxTensorDims, &type, &nb, dims, strides);
  if (rc != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->data_type = static_cast<int>(type);
  out->nb_dims = nb;
  for (int i = 0; i < kMaxTensorDims; ++i) {
    out->dims[i] = dims[i];
    out->strides[i] = strides[i];
  }
  return true;
}

// 连续步长核对：strides[d] == Π dims[d+1..nb_dims-1]。
inline bool IsContiguous(const TensorSnapshot& s) {
  if (s.nb_dims <= 0 || s.nb_dims > kMaxTensorDims) {
    return false;
  }
  long long acc = 1;
  for (int d = s.nb_dims - 1; d >= 0; --d) {
    if (s.dims[d] <= 0) {
      return false;  // 维度 ≤ 0（合法 desc 不可达；防御）。
    }
    if (s.strides[d] != acc) {
      return false;
    }
    acc *= s.dims[d];
  }
  return true;
}

// 元素总数（Π dims）。溢出防御 → 返回 false。
inline bool TensorTotal(const TensorSnapshot& s, long long* total) {
  long long acc = 1;
  for (int d = 0; d < s.nb_dims; ++d) {
    if (s.dims[d] <= 0) {
      return false;
    }
    if (acc > (std::numeric_limits<long long>::max)() / s.dims[d]) {
      return false;
    }
    acc *= s.dims[d];
  }
  *total = acc;
  return true;
}

// 同形核对（nb_dims + 逐维 dims）。
inline bool SameShape(const TensorSnapshot& a, const TensorSnapshot& b) {
  if (a.nb_dims != b.nb_dims) {
    return false;
  }
  for (int d = 0; d < a.nb_dims; ++d) {
    if (a.dims[d] != b.dims[d]) {
      return false;
    }
  }
  return true;
}

// ── dtype → 每元素字节数（官方库实测 + 公开枚举锚定；SA-0108 同款表）──────────
inline int DtypeElemSize(int data_type) {
  switch (data_type) {
    case 0:  // CUDNN_DATA_FLOAT
      return 4;
    case 1:  // CUDNN_DATA_DOUBLE
      return 8;
    case 2:  // CUDNN_DATA_HALF
      return 2;
    case 3:  // CUDNN_DATA_INT8
      return 1;
    case 5:  // CUDNN_DATA_INT8x4
      return 4;
    case 6:  // CUDNN_DATA_UINT8
      return 1;
    case 7:  // CUDNN_DATA_UINT8x4
      return 4;
    case 8:  // CUDNN_DATA_INT8x32
      return 32;
    case 9:  // CUDNN_DATA_BFLOAT16
      return 2;
    default:
      return 0;
  }
}

// ── alpha/beta 标量读取（逐 dtype 规则；SA-0139 探针钉死）──────────────────────
//
//   官方 legacy 算子的 alpha/beta 是 **host 标量**，类型随张量 dtype：
//     DOUBLE 张量 → double*；FLOAT/HALF/BFLOAT16/INT8 张量 → float*。
//   （探针：FLOAT 张量给 double 缓冲 → 官方读低 32 位 = 0 → 输出全 0；
//     HALF 张量给 half 缓冲 → inf 垃圾、给 float 缓冲 → 正确。）
//   本 helper 按同一规则读 → 与官方读到**同一位模式**（比较 1.0/0.0 一致）。
inline bool ReadScalarAsDouble(const void* p, int dtype, double* out) {
  if (p == nullptr) {
    return false;
  }
  if (dtype == 1) {  // CUDNN_DATA_DOUBLE → double*
    *out = *static_cast<const double*>(p);
    return true;
  }
  // 其余（FLOAT/HALF/BFLOAT16/INT8…）→ float*。
  *out = static_cast<double>(*static_cast<const float*>(p));
  return true;
}

// ── 准入 dtype 集判据（逐符号；探针钉死的可自算集）────────────────────────────
// 浮点四件套（FLOAT/DOUBLE/HALF/BFLOAT16）—— elementwise 类符号用。
inline bool IsAdmittedFloatDtype(int dt) {
  return dt == 0 || dt == 1 || dt == 2 || dt == 9;
}
// softmax / reducetensor 累加面：仅 FLOAT/DOUBLE（HALF/BF16 累加序钉不死 → 转发）。
inline bool IsAdmittedAccumDtype(int dt) {
  return dt == 0 || dt == 1;
}

}  // namespace b1
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_B1_COMMON_H_
