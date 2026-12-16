// OpenCuda · cuDNN · 「自己算 cudnnIm2Col」的强定义（SA-0140 批 B2）
//
// 任务：T-cudnn-v1-b2-transform · SA-0140
//
// ── 本文件负责的符号（1 个）────────────────────────────────────────────────────
//
//   cudnnIm2Col —— 准入到自研 legacy 布局 im2col 内核（b2_im2col_legacy_kernel）
//
// ── 第 17 次预警复核结论（SA-0138 im2col 复用判别）────────────────────────────
//
//   SA-0138 的 im2col_kernel / im2col_nd_kernel 是 backend conv 内部路径：
//   col [J=C·R·S][P·Q]、**每 batch 一份**（batch_index 参数）。legacy
//   cudnnIm2Col 的输出是 **[J][N·P·Q]、batch 在列内**（SA-0140 探针 H1 假设
//   A/B/C/G 全 0 mismatch 实证）—— 公式同源但布局不同，且既有内核只读
//   （任务书禁令）→ **新内核**（三选一之三），见 b2_transform_kernel.cu。
//
// ── desc 状态读取（hybrid 正常面；SA-0138 ResolveAs 模式）────────────────────
//
//   xDesc（tensor）经 cudnnGetTensorNdDescriptor 读；wDesc（filter）经
//   cudnnGetFilterNdDescriptor 读；convDesc 经 cudnnGetConvolutionNdDescriptor
//   读 —— 全部 ResolveAs → 改名副本官方 getter，不解引用不透明结构、不接管
//   Create/Destroy 生命周期。读不到不猜 → 准入拒绝（kRejectDescGetter）→ 转发。
//
// ── 语义 grounding（官方公开头 cudnn_cnn.h + SA-0140 值级探针实测，证据链
//    ~/sa0140/probe_out/*.out + docs/reports/surface/SA-0140.md）──────────────
//
//   签名（公开头钉死，6 参 —— 与任务书路标的「n/c/h/w + kernel/dilation/zero
//   padding + b?」不同，纪律 ② 实证）：几何全在 xDesc/wDesc/convDesc 里。
//   输出布局 H1：col 行主序 [J=C·R·S][N·P·Q]，index = j·(N·P·Q) + n·P·Q +
//   p·Q + q，j = c·R·S + r·S + s；源越界 → 写 0（padding 清零，case B 实证：
//   写入范围 = 全矩阵且 padding 区为 0）。纯字节搬运（FLOAT/DOUBLE/HALF/
//   BFLOAT16 逐位 = 源，D_dtype_* 全 match）。
//   接受域（探针钉死）：xDesc rank 4 + filter rank 4（format NCHW=KCRS）+
//   convDesc arrayLength 2；mode 仅 CROSS_CORRELATION（⚠️ 枚举值与直觉相反：
//   CONVOLUTION=0 / CROSS_CORRELATION=1 —— cudnn_graph.h 钉死；CONVOLUTION =
//   核翻转，G 组实证但**不准入** → 转发）；3D（rank 5）/1D（rank 3）→ 官方
//   3000；INT8/UINT8 → 官方 3000；INT32 filter Set 即 2000。
//   ⚠️ conv getter quirk（gaps6/gaps7 钉死）：cudnnGetConvolutionNdDescriptor
//   的 arrayLengthRequested 过大（8）→ 3000 + 出参垃圾；∈ {1..4} → rc=0 且
//   *arrayLength = 真实 rank → 实现请求 4（覆盖 2D/3D 全谱）。
//   非连续 xDesc 官方 rc=0 但值未钉死 → 不准入（要求连续）。
//   x/filter dtype 不一致官方 rc=0 但值未钉死 → 不准入（要求同 dtype）。
//   computeType 不影响搬运（纯 move；gap6a rc=0）→ 不检查。
//   **NULL handle / xDesc / wDesc / convDesc 官方段错误**（errors.out exit=139）
//   → 我们只判空不 deref → 转发 → 行为与纯 W 桩一致；这些路径不进共享套件。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）─────────────────────────────────
//
// tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
// src/libcudart/** 下的强定义：定义必须写在一行里；块注释里独占一行的完整签名
// 会被误判 → 本文件只用 // 行注释，且不在注释里写出完整形态的签名。

#include <cudnn.h>

#include "forward/forward_dispatch.h"
#include "kernels/b2_transform_launcher.h"
#include "kernels/im2col_launcher.h"  // 只用其中的 SynchronizeStream（兜底同步）
#include "libcudart/cudnn/cudnn_b1_common.h"
#include "libcudart/cudnn/cudnn_b2_admit_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

using namespace opencuda::cudnn::b1;
using namespace opencuda::cudnn::b2;

// ── filter / conv desc 的官方 getter（只读；decltype 取指针类型不触发
//    -Wdeprecated-declarations —— b1_common.h 同款）──────────────────────────

using GetFilterNdDescriptorFn = decltype(&::cudnnGetFilterNdDescriptor);
using GetConvolutionNdDescriptorFn = decltype(&::cudnnGetConvolutionNdDescriptor);

inline GetFilterNdDescriptorFn ResolveGetFilterNdDescriptor() {
  return opencuda::forward::ResolveAs<GetFilterNdDescriptorFn>(
      "cudnnGetFilterNdDescriptor", "cudnn");
}
inline GetConvolutionNdDescriptorFn ResolveGetConvolutionNdDescriptor() {
  return opencuda::forward::ResolveAs<GetConvolutionNdDescriptorFn>(
      "cudnnGetConvolutionNdDescriptor", "cudnn");
}

struct FilterSnapshot {
  int data_type = -1;
  int format = -1;
  int nb_dims = -1;
  int dims[8] = {};
};

struct ConvSnapshot {
  int array_length = -1;
  int pad[8] = {};
  int stride[8] = {};
  int dilation[8] = {};
  int mode = -1;
};

bool ReadFilterSnapshot(const cudnnFilterDescriptor_t desc,
                        FilterSnapshot* out) {
  GetFilterNdDescriptorFn getter = ResolveGetFilterNdDescriptor();
  if (getter == nullptr || desc == nullptr) {
    return false;
  }
  cudnnDataType_t type = CUDNN_DATA_FLOAT;
  cudnnTensorFormat_t format = CUDNN_TENSOR_NCHW;
  int nb = -1;
  int dims[8] = {};
  if (getter(desc, 8, &type, &format, &nb, dims) != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->data_type = static_cast<int>(type);
  out->format = static_cast<int>(format);
  out->nb_dims = nb;
  for (int i = 0; i < 8; ++i) out->dims[i] = dims[i];
  return true;
}

bool ReadConvSnapshot(const cudnnConvolutionDescriptor_t desc,
                      ConvSnapshot* out) {
  GetConvolutionNdDescriptorFn getter = ResolveGetConvolutionNdDescriptor();
  if (getter == nullptr || desc == nullptr) {
    return false;
  }
  int array_length = -1;
  int pad[8] = {};
  int stride[8] = {};
  int dilation[8] = {};
  cudnnConvolutionMode_t mode = CUDNN_CROSS_CORRELATION;
  cudnnDataType_t compute = CUDNN_DATA_FLOAT;
  // ⚠️ 官方 quirk（SA-0140 探针 gaps6/gaps7 钉死，cuDNN 9.24.0）：
  // arrayLengthRequested 过大（实测 8）→ 3000 且出参垃圾；请求 ∈ {1..4} →
  // rc=0 且 *arrayLength = **真实 rank**（pad/stride/dilation 只填前
  // min(request, actual) 个）。conv 的 spatial rank 只会是 2 或 3 → 请求 4
  // 覆盖全谱且 ≤ 安全阈值。准入面另查 array_length == 2。
  if (getter(desc, 4, &array_length, pad, stride, dilation, &mode,
             &compute) != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->array_length = array_length;
  for (int i = 0; i < 8; ++i) {
    out->pad[i] = pad[i];
    out->stride[i] = stride[i];
    out->dilation[i] = dilation[i];
  }
  out->mode = static_cast<int>(mode);
  return true;
}

// ── 准入 ─────────────────────────────────────────────────────────────────────
bool TryBuildLocalIm2Col(cudnnHandle_t handle,
                         const cudnnTensorDescriptor_t x_desc, const void* x,
                         const cudnnFilterDescriptor_t w_desc,
                         const cudnnConvolutionDescriptor_t conv_desc,
                         void* col_buffer,
                         opencuda::kernels::B2Im2ColProblem* problem) {
  const int sym = kSymIm2Col;
  auto reject = [sym](int reason) {
    B2NoteReject(sym, reason);
    return false;
  };
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // NULL desc 官方段错误（探针实证）—— 我们只判空不 deref，转发放行。
  if (x_desc == nullptr || w_desc == nullptr || conv_desc == nullptr ||
      x == nullptr || col_buffer == nullptr) {
    return reject(kRejectNullPointer);
  }
  // xDesc（tensor）快照。
  GetTensorNdDescriptorFn tensor_getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot xs;
  if (!ReadTensorSnapshot(tensor_getter, x_desc, &xs)) {
    return reject(kRejectDescGetter);
  }
  // rank 4（2D conv；rank 3/5 官方 3000 —— 探针钉死）。
  if (xs.nb_dims != 4) {
    return reject(kRejectRank);
  }
  // dtype 准入集（FLOAT/DOUBLE/HALF/BFLOAT16；INT8/UINT8 官方 3000）。
  if (!IsAdmittedFloatDtype(xs.data_type)) {
    return reject(kRejectDataType);
  }
  // 连续步长（非连续官方 rc=0 但值未钉死 → 不准入）。
  if (!IsContiguous(xs)) {
    return reject(kRejectNonContiguous);
  }
  const int n = xs.dims[0];
  const int c = xs.dims[1];
  const int h = xs.dims[2];
  const int w = xs.dims[3];
  if (n <= 0 || c <= 0 || h <= 0 || w <= 0) {
    return reject(kRejectShape);
  }
  // filter 快照（rank 4 + format NCHW + 与 x 同 dtype）。
  FilterSnapshot fs;
  if (!ReadFilterSnapshot(w_desc, &fs)) {
    return reject(kRejectDescGetter);
  }
  if (fs.nb_dims != 4) {
    return reject(kRejectRank);
  }
  if (fs.format != static_cast<int>(CUDNN_TENSOR_NCHW)) {
    return reject(kRejectEnumValue);
  }
  if (fs.data_type != xs.data_type) {
    return reject(kRejectDataType);
  }
  const int r = fs.dims[2];
  const int s = fs.dims[3];
  if (r <= 0 || s <= 0) {
    return reject(kRejectShape);
  }
  // conv 快照（arrayLength 2 + CROSS_CORRELATION）。
  ConvSnapshot cs;
  if (!ReadConvSnapshot(conv_desc, &cs)) {
    return reject(kRejectDescGetter);
  }
  if (cs.array_length != 2) {
    return reject(kRejectRank);
  }
  if (cs.mode != static_cast<int>(CUDNN_CROSS_CORRELATION)) {
    return reject(kRejectEnumValue);
  }
  const int pad_h = cs.pad[0];
  const int pad_w = cs.pad[1];
  const int stride_h = cs.stride[0];
  const int stride_w = cs.stride[1];
  const int dilation_h = cs.dilation[0];
  const int dilation_w = cs.dilation[1];
  if (pad_h < 0 || pad_w < 0 || stride_h <= 0 || stride_w <= 0 ||
      dilation_h <= 0 || dilation_w <= 0) {
    return reject(kRejectShape);
  }
  // 输出维（conv 公式；与 cudnn_conv_plan.h 同款）。
  const long long p =
      (static_cast<long long>(h) + 2 * pad_h -
       static_cast<long long>(dilation_h) * (r - 1) - 1) /
          stride_h +
      1;
  const long long q =
      (static_cast<long long>(w) + 2 * pad_w -
       static_cast<long long>(dilation_w) * (s - 1) - 1) /
          stride_w +
      1;
  if (p <= 0 || q <= 0) {
    return reject(kRejectShape);
  }
  const int element_size = DtypeElemSize(xs.data_type);
  if (element_size != 2 && element_size != 4 && element_size != 8) {
    return reject(kRejectDataType);
  }
  problem->x = x;
  problem->col = col_buffer;
  problem->element_size = element_size;
  problem->c_count = c;
  problem->h_size = h;
  problem->w_size = w;
  problem->r_size = r;
  problem->s_size = s;
  problem->p_size = static_cast<int>(p);
  problem->q_size = static_cast<int>(q);
  problem->stride_h = stride_h;
  problem->stride_w = stride_w;
  problem->pad_h = pad_h;
  problem->pad_w = pad_w;
  problem->dilation_h = dilation_h;
  problem->dilation_w = dilation_w;
  problem->npq = static_cast<long long>(n) * p * q;
  return true;
}

bool LaunchAndReportIm2Col(cudnnHandle_t handle,
                           const opencuda::kernels::B2Im2ColProblem* problem) {
  const auto choice = ResolveStreamChoice(handle);
  const int rc =
      opencuda::kernels::LaunchB2Im2ColLegacy(*problem, choice.stream);
  if (rc == opencuda::kernels::kB2NoContext) {
    B2NoteReject(kSymIm2Col, kRejectLaunchNoContext);
    return false;
  }
  if (rc != 0) {
    B2NoteFail(kSymIm2Col);
    return false;
  }
  if (choice.need_sync) {
    const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
    if (sync_rc != 0) {
      B2NoteFail(kSymIm2Col);
      return false;
    }
  }
  opencuda::forward::RecordCall("cudnn", "cudnnIm2Col", /*forwarded=*/false);
  B2NoteLocal(kSymIm2Col);
  return true;
}

}  // namespace

// ── cudnnIm2Col ──────────────────────────────────────────────────────────────
extern "C" cudnnStatus_t cudnnIm2Col(cudnnHandle_t handle, const cudnnTensorDescriptor_t xDesc, const void *x, const cudnnFilterDescriptor_t wDesc, const cudnnConvolutionDescriptor_t convDesc, void *colBuffer) {
  opencuda::kernels::B2Im2ColProblem problem;
  if (TryBuildLocalIm2Col(handle, xDesc, x, wDesc, convDesc, colBuffer,
                          &problem) &&
      LaunchAndReportIm2Col(handle, &problem)) {
    return CUDNN_STATUS_SUCCESS;
  }
  B2NoteForwarded(kSymIm2Col);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnIm2Col, handle, xDesc, x,
                                  wDesc, convDesc, colBuffer);
}