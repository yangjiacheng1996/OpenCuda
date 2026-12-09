// OpenCuda · cuDNN · Norm 派生 + 滤波器尺寸 hybrid 两枚（SA-0108 · 类 (i) frontier 收口批）
//
// 任务：T-class1-final-five · SA-0108
//
// ── 本文件负责的符号（2 个）────────────────────────────────────────────────────
//
//   cudnnDeriveNormTensorDescriptor —— hybrid（官方 getter 读 xDesc + 模式语义 +
//                                      官方 setter 写两个派生描述符）
//   cudnnGetFilterSizeInBytes       —— hybrid（官方 getter 读滤波器描述符 +
//                                      我们的乘积公式 + dtype 字节表）
//
// ── 判定依据（SA-0107 §1.5 #3 候选 ②③；任务书 §一 判定规则第 1 条）──────────────
//
//   DeriveNorm 与 SA-0107 的 cudnnDeriveBNTensorDescriptor 同族（描述符派生）：
//   模式语义是我们的纯逻辑（公开头 + 探针实证），读经官方 getter、写经官方
//   setter（对象归官方 —— SA-0104「永不接管」红线）。
//   GetFilterSizeInBytes = 滤波器元素总数 × 每元素字节数（公开文档语义
//   「memory size in bytes required by a filter」；字节表以官方库实测为准）。
//
// ── 语义 grounding（官方行为探针 ~/sa0108/probe*.out，cudnn 9.24.0 实测）────────
//
//   **DeriveNorm 契约**（xDesc = 16x3x224x224 FLOAT 等，实测）：
//     mode=0 PER_ACTIVATION → 两个派生 desc 都是 [1, C, H, W, ...]（仅 N 折叠）；
//     mode=1 PER_CHANNEL    → 两个派生 desc 都是 [1, C, 1, 1, ...]（空间折叠）；
//     5D xDesc 同样可行（nbDims 保持；PER_CHANNEL → [1,C,1,1,1] 实证）；
//     dtype 跟随 xDesc（DOUBLE 实证）；strides = 派生形状的连续布局（读回逐值一致）。
//     groupCnt 必须 == 1（公开头注释「reserved, should be set to 1 now」）：
//       groupCnt ∈ {0, 2, -1} → rc=3000（NOT_SUPPORTED）且两个 desc **不改动**。
//     mode ∉ {0, 1} → rc=2000 且**不改动**。
//     NULL scaleBiasDesc → 2000 且 meanVar **不改动**（mv 保持已知状态，实证）。
//     NULL meanVarDesc   → 2000 但 **scaleBias 已被写入派生值**（部分写纪律，
//       实证：sb 读回 = [1,C,1,1]）—— 逐函数复刻，不混。
//     NULL xDesc → 官方**段错误**（探针实证 exit 139）→ 防御 2000 不改动。
//     校验顺序（防御性选择，未观测组合格）：mode → group → NULL sb → 写 sb →
//     NULL mv → 写 mv。依据：mode/group 错误时两 desc 均不改动（实证），
//     故它们必先于任何写；null_sb 时 mv 不改动 → sb 的 NULL 检查先于写 sb。
//
//   **GetFilterSizeInBytes 契约**（实测）：
//     size = prod(filterDimA) × 每元素字节数；与 format（NCHW/NHWC）无关（实证）。
//     dtype 字节表（官方库实测 + 公开枚举注释「vectorized」锚定）：
//       FLOAT(0)=4 DOUBLE(1)=8 HALF(2)=2 INT8(3)=1 INT8x4(5)=4 UINT8(6)=1
//       UINT8x4(7)=4 INT8x32(8)=32 BFLOAT16(9)=2
//       （INT32(4)/10/11/12 被 SetFilterNdDescriptor 拒绝 → 合法 desc 不可达）
//     未 Set 的 desc（getter 回 nb=0）→ rc=0 且 size=0（实证）。
//     1D 滤波器 → Set 拒绝（合法 desc 至少 2D，实证）。
//     NULL filterDesc → 2000 且 **size 写 0**（实证）。
//     NULL size 指针 → 官方**段错误**（探针实证 exit 139）→ 防御 2000 不写。
//
//   **防御性接受域**（未观测格 → 对应纪律的错误码，报告标注「无官方对照」）：
//     DeriveNorm 的 xDesc 维数 < 2（Set 可建 1D 张量 desc 但官方派生行为未观测）、
//     维度 ≤ 0（Set 拒绝，不可达）→ 2000 不改动；
//     GetFilterSizeInBytes 的 getter 失败 / 未知 dtype / 维度 ≤ 0 → 2000 + size=0
//     （与 NULL desc 的观测纪律一致）或 size=0 rc=0（乘积语义，维度 ≤ 0 格）。
//
// ── 打点 ───────────────────────────────────────────────────────────────────────
//
//   本地路径（成功与错误都算我们作答）→ RecordCall("cudnn", <符号>, false)；
//   per-symbol local / error 计数（opencuda_cudnn_normfilter_* 钩子）。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
// src/libcudart/** 下的强定义，据此跳过为这些符号生成弱桩：
//   * 真正的定义**必须能被「行首完整定义形态」的正则认出**（定义写在一行里）；
//   * 块注释里独占一行的完整签名会被误判 → 本文件只用 // 行注释，
//     且不在注释里写出完整形态的签名。

#include <cudnn.h>

#include <mutex>

#include "forward/forward_dispatch.h"

namespace {

// ── 官方公开 getter / setter（**只经官方调用**，不解引用官方不透明结构体）────────
//
// 这些声明带 CUDNN_DEPRECATED —— decltype(&::sym) 取指针类型不触发
// -Wdeprecated-declarations（SA-0102/0107 同款，本环境零警告实证）。
using GetTensorNdDescriptorFn = decltype(&::cudnnGetTensorNdDescriptor);
using SetTensorNdDescriptorFn = decltype(&::cudnnSetTensorNdDescriptor);
using GetFilterNdDescriptorFn = decltype(&::cudnnGetFilterNdDescriptor);

GetTensorNdDescriptorFn ResolveGetTensorNdDescriptor() {
  return opencuda::forward::ResolveAs<GetTensorNdDescriptorFn>(
      "cudnnGetTensorNdDescriptor", "cudnn");
}

SetTensorNdDescriptorFn ResolveSetTensorNdDescriptor() {
  return opencuda::forward::ResolveAs<SetTensorNdDescriptorFn>(
      "cudnnSetTensorNdDescriptor", "cudnn");
}

GetFilterNdDescriptorFn ResolveGetFilterNdDescriptor() {
  return opencuda::forward::ResolveAs<GetFilterNdDescriptorFn>(
      "cudnnGetFilterNdDescriptor", "cudnn");
}

// 张量/滤波器描述符读取上限（CUDNN_DIM_MAX = 8，公开头 cudnn_graph.h）。
constexpr int kMaxTensorDims = 8;

// Norm 模式（公开头 cudnn_ops.h：cudnnNormMode_t，deprecated typedef ——
// 用数字键 + 注释锚定出处，规避 -Wdeprecated-declarations，SA-0107 坑 #4 同款）：
//   0 = CUDNN_NORM_PER_ACTIVATION（1xCxHxWx..，对 N 归一）
//   1 = CUDNN_NORM_PER_CHANNEL   （1xCx1x1..，对 NxHxW 归一）
constexpr int kNormPerActivation = 0;
constexpr int kNormPerChannel = 1;

// ── 观测计数（纯观测，零行为影响）──────────────────────────────────────────────
struct NormFilterStats {
  std::mutex mutex;
  unsigned long long derivednorm_local = 0;
  unsigned long long derivednorm_error = 0;
  unsigned long long filtersize_local = 0;
  unsigned long long filtersize_error = 0;
};

NormFilterStats& NormFilterStatsRef() {
  static NormFilterStats* stats = new NormFilterStats();
  return *stats;
}

void NoteDerivedNorm(bool error) {
  try {
    NormFilterStats& stats = NormFilterStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.derivednorm_local;
    if (error) {
      ++stats.derivednorm_error;
    }
  } catch (...) {
  }
}

void NoteFilterSize(bool error) {
  try {
    NormFilterStats& stats = NormFilterStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.filtersize_local;
    if (error) {
      ++stats.filtersize_error;
    }
  } catch (...) {
  }
}

// ── 描述符快照（与 SA-0107 cudnn_desc_helpers.cc 同款形态）───────────────────────

struct TensorSnapshot {
  int data_type = -1;
  int nb_dims = -1;
  int dims[kMaxTensorDims] = {};
};

// 读张量描述符（经官方 getter；nbDimsRequested=8 = CUDNN_DIM_MAX，
// SA-0102/0107 同款 —— 张量 getter 无请求长度问题，实证）。
bool ReadTensorSnapshot(GetTensorNdDescriptorFn getter,
                        const cudnnTensorDescriptor_t desc,
                        TensorSnapshot* out) {
  if (getter == nullptr || desc == nullptr) {
    return false;
  }
  cudnnDataType_t type = CUDNN_DATA_FLOAT;
  int nb = -1;
  int dims[kMaxTensorDims] = {};
  int strides[kMaxTensorDims] = {};
  const cudnnStatus_t rc = getter(desc, kMaxTensorDims, &type, &nb, dims,
                                  strides);
  if (rc != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->data_type = static_cast<int>(type);
  out->nb_dims = nb;
  for (int i = 0; i < kMaxTensorDims; ++i) {
    out->dims[i] = dims[i];
  }
  return true;
}

struct FilterSnapshot {
  int data_type = -1;
  int nb_dims = -1;
  int dims[kMaxTensorDims] = {};
};

// 读滤波器描述符（经官方 getter；req=8 对 2D..8D 实证 rc=0；
// 未 Set 的 desc → rc=0 且 nb=0，实证 —— 由调用方按 nb ≤ 0 处理）。
bool ReadFilterSnapshot(GetFilterNdDescriptorFn getter,
                        const cudnnFilterDescriptor_t desc,
                        FilterSnapshot* out) {
  if (getter == nullptr || desc == nullptr) {
    return false;
  }
  cudnnDataType_t type = CUDNN_DATA_FLOAT;
  cudnnTensorFormat_t format = CUDNN_TENSOR_NCHW;
  int nb = -1;
  int dims[kMaxTensorDims] = {};
  const cudnnStatus_t rc =
      getter(desc, kMaxTensorDims, &type, &format, &nb, dims);
  if (rc != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->data_type = static_cast<int>(type);
  out->nb_dims = nb;
  for (int i = 0; i < kMaxTensorDims; ++i) {
    out->dims[i] = dims[i];
  }
  return true;
}

// dtype → 每元素字节数（官方库实测 + 公开枚举注释锚定；见文件头）。
// 返回 false = 未知 dtype（合法 desc 不可达：Set 拒绝这些 dtype，实证）。
bool ElemSizeBytes(int data_type, unsigned long long* bytes) {
  switch (data_type) {
    case 0:  // CUDNN_DATA_FLOAT
      *bytes = 4;
      return true;
    case 1:  // CUDNN_DATA_DOUBLE
      *bytes = 8;
      return true;
    case 2:  // CUDNN_DATA_HALF
      *bytes = 2;
      return true;
    case 3:  // CUDNN_DATA_INT8
      *bytes = 1;
      return true;
    case 5:  // CUDNN_DATA_INT8x4（向量化 → 向量长度即字节数）
      *bytes = 4;
      return true;
    case 6:  // CUDNN_DATA_UINT8
      *bytes = 1;
      return true;
    case 7:  // CUDNN_DATA_UINT8x4（deprecated 枚举，值仍有效 —— 官方实测 4B）
      *bytes = 4;
      return true;
    case 8:  // CUDNN_DATA_INT8x32（官方实测 32B）
      *bytes = 32;
      return true;
    case 9:  // CUDNN_DATA_BFLOAT16
      *bytes = 2;
      return true;
    default:
      return false;
  }
}

}  // namespace

// 派生归一化参数张量描述符（hybrid：官方 getter 读 xDesc + 模式语义 +
// 官方 setter 写两个派生 desc —— 写路径只能经官方，见文件头）。
// 模式语义（公开头 cudnn_ops.h + 探针实证）：
//   PER_ACTIVATION(0) → [1, C, H, W, ...]（仅 N 折叠）
//   PER_CHANNEL(1)    → [1, C, 1, 1, ...]（空间折叠）
//   dtype 跟随 xDesc；nbDims 保持；strides = 派生形状的连续布局。
// 错误契约（官方实测）：mode 非法 → 2000 不改动；groupCnt != 1 → 3000 不改动；
//   NULL sb → 2000 不改动（mv 保持）；NULL mv → 2000 但 **sb 已写入**；
//   NULL xDesc → 官方段错误（不观测）→ 防御 2000 不改动。
extern "C" cudnnStatus_t cudnnDeriveNormTensorDescriptor(cudnnTensorDescriptor_t derivedNormScaleBiasDesc, cudnnTensorDescriptor_t derivedNormMeanVarDesc, const cudnnTensorDescriptor_t xDesc, cudnnNormMode_t mode, int groupCnt) {
  // ① mode 接受域（公开枚举 0/1；官方实测 2/-1 → 2000 不改动）。
  //    顺序依据：mode/group 错误时两 desc 均不改动（实证）→ 必先于任何写。
  const int mode_value = static_cast<int>(mode);
  if (mode_value != kNormPerActivation && mode_value != kNormPerChannel) {
    NoteDerivedNorm(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnDeriveNormTensorDescriptor",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ② groupCnt 必须 == 1（公开头「reserved, should be set to 1 now」；
  //    官方实测 0/2/-1 → 3000 NOT_SUPPORTED 不改动）。
  if (groupCnt != 1) {
    NoteDerivedNorm(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnDeriveNormTensorDescriptor",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
  // ③ xDesc NULL → 官方段错误（探针实证）→ 防御 2000 不改动（报告标注）。
  if (xDesc == nullptr) {
    NoteDerivedNorm(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnDeriveNormTensorDescriptor",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ④ 读 xDesc（经官方 getter；读不到不猜）。
  GetTensorNdDescriptorFn tensor_getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot x;
  if (!ReadTensorSnapshot(tensor_getter, xDesc, &x)) {
    NoteDerivedNorm(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnDeriveNormTensorDescriptor",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ⑤ 维数接受域（防御：至少 N+C 两维；上限 CUDNN_DIM_MAX。
  //    观测：4D / 5D 可行；1D 未观测 → 拒绝，不猜）。
  if (x.nb_dims < 2 || x.nb_dims > kMaxTensorDims) {
    NoteDerivedNorm(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnDeriveNormTensorDescriptor",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ⑥ 派生维度（我们的逻辑；公开模式语义 + 探针实证）。
  int dims[kMaxTensorDims] = {};
  dims[0] = 1;  // N → 1
  for (int d = 1; d < x.nb_dims; ++d) {
    if (x.dims[d] <= 0) {
      NoteDerivedNorm(/*error=*/true);
      opencuda::forward::RecordCall("cudnn", "cudnnDeriveNormTensorDescriptor",
                                    /*forwarded=*/false);
      return CUDNN_STATUS_BAD_PARAM;
    }
    if (mode_value == kNormPerActivation) {
      dims[d] = x.dims[d];  // 保持（仅 N 折叠）
    } else {
      dims[d] = (d == 1) ? x.dims[d] : 1;  // C 保持，空间 → 1
    }
  }
  // ⑦ 连续 strides（派生形状的连续布局；探针实证与官方写回逐值一致）。
  int strides[kMaxTensorDims] = {};
  strides[x.nb_dims - 1] = 1;
  for (int d = x.nb_dims - 2; d >= 0; --d) {
    strides[d] = strides[d + 1] * dims[d + 1];
  }
  // ⑧ 写 derivedNormScaleBiasDesc —— **经官方 setter**（对象归官方，唯一真相源）。
  //    NULL sb → 官方实测 2000 且 mv 不改动（sb 写失败即返回，实证）。
  SetTensorNdDescriptorFn setter = ResolveSetTensorNdDescriptor();
  if (derivedNormScaleBiasDesc == nullptr || setter == nullptr) {
    NoteDerivedNorm(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnDeriveNormTensorDescriptor",
                                  /*forwarded=*/false);
    return (setter == nullptr) ? CUDNN_STATUS_INTERNAL_ERROR
                               : CUDNN_STATUS_BAD_PARAM;
  }
  cudnnStatus_t rc = setter(
      derivedNormScaleBiasDesc, static_cast<cudnnDataType_t>(x.data_type),
      x.nb_dims, dims, strides);
  if (rc != CUDNN_STATUS_SUCCESS) {
    NoteDerivedNorm(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnDeriveNormTensorDescriptor",
                                  /*forwarded=*/false);
    return rc;
  }
  // ⑨ 写 derivedNormMeanVarDesc（同形状同 dtype）。
  //    NULL mv → 官方实测 2000 且 **sb 已写入**（部分写纪律，实证）→ 复刻。
  if (derivedNormMeanVarDesc == nullptr) {
    NoteDerivedNorm(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnDeriveNormTensorDescriptor",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  rc = setter(derivedNormMeanVarDesc, static_cast<cudnnDataType_t>(x.data_type),
              x.nb_dims, dims, strides);
  if (rc != CUDNN_STATUS_SUCCESS) {
    NoteDerivedNorm(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnDeriveNormTensorDescriptor",
                                  /*forwarded=*/false);
    return rc;
  }
  opencuda::forward::RecordCall("cudnn", "cudnnDeriveNormTensorDescriptor",
                                /*forwarded=*/false);
  NoteDerivedNorm(/*error=*/false);
  return CUDNN_STATUS_SUCCESS;
}

// 返回滤波器所需内存字节数（hybrid：官方 getter 读描述符 + 我们的乘积公式）。
// 公式（公开文档语义 + 实测）：size = prod(filterDimA) × 每元素字节数（与 format 无关）。
// 错误契约（官方实测）：NULL filterDesc → 2000 且 size 写 0；
//   未 Set 的 desc（nb=0）→ rc=0 且 size=0。
// NULL size 指针：官方段错误（不观测）→ 防御回 2000 不写（报告标注）。
extern "C" cudnnStatus_t cudnnGetFilterSizeInBytes(const cudnnFilterDescriptor_t filterDesc, size_t *size) {
  // ① size NULL → 官方段错误（探针实证）→ 防御 2000 不写（报告标注）。
  if (size == nullptr) {
    NoteFilterSize(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetFilterSizeInBytes",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ② filterDesc NULL → 官方实测 2000 + size 写 0 → 复刻。
  if (filterDesc == nullptr) {
    *size = 0;
    NoteFilterSize(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetFilterSizeInBytes",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ③ 读描述符（经官方 getter；读不到不猜 → 与 NULL desc 同纪律 2000 + 写 0）。
  FilterSnapshot filter;
  if (!ReadFilterSnapshot(ResolveGetFilterNdDescriptor(), filterDesc,
                          &filter)) {
    *size = 0;
    NoteFilterSize(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetFilterSizeInBytes",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ④ 未 Set 的 desc（getter 回 nb=0，实证）→ rc=0 且 size=0 → 复刻。
  if (filter.nb_dims <= 0) {
    *size = 0;
    opencuda::forward::RecordCall("cudnn", "cudnnGetFilterSizeInBytes",
                                  /*forwarded=*/false);
    NoteFilterSize(/*error=*/false);
    return CUDNN_STATUS_SUCCESS;
  }
  // ⑤ 维度 ≤ 0（Set 拒绝，合法 desc 不可达）→ 乘积语义 size=0 rc=0（防御，报告标注）。
  unsigned long long elements = 1;
  for (int d = 0; d < filter.nb_dims; ++d) {
    if (filter.dims[d] <= 0) {
      *size = 0;
      opencuda::forward::RecordCall("cudnn", "cudnnGetFilterSizeInBytes",
                                    /*forwarded=*/false);
      NoteFilterSize(/*error=*/false);
      return CUDNN_STATUS_SUCCESS;
    }
    if (elements > static_cast<unsigned long long>(-1) /
                       static_cast<unsigned long long>(filter.dims[d])) {
      // 乘积溢出防御（合法 desc 不可达；同 ⑥ 纪律）。
      *size = 0;
      NoteFilterSize(/*error=*/true);
      opencuda::forward::RecordCall("cudnn", "cudnnGetFilterSizeInBytes",
                                    /*forwarded=*/false);
      return CUDNN_STATUS_BAD_PARAM;
    }
    elements *= static_cast<unsigned long long>(filter.dims[d]);
  }
  // ⑥ dtype 字节表（官方实测 + 公开枚举锚定；未知 dtype 合法 desc 不可达
  //    —— Set 拒绝 → 防御 2000 + 写 0，报告标注）。
  unsigned long long bytes = 0;
  if (!ElemSizeBytes(filter.data_type, &bytes)) {
    *size = 0;
    NoteFilterSize(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetFilterSizeInBytes",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // 溢出防御（现实滤波器不可达；不伪造一个截断值）——先除后乘避免 UB。
  if (elements > static_cast<unsigned long long>(-1) / bytes) {
    *size = 0;
    NoteFilterSize(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetFilterSizeInBytes",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  const unsigned long long total = elements * bytes;
  *size = static_cast<size_t>(total);
  opencuda::forward::RecordCall("cudnn", "cudnnGetFilterSizeInBytes",
                                /*forwarded=*/false);
  NoteFilterSize(/*error=*/false);
  return CUDNN_STATUS_SUCCESS;
}

// ── 对外观测钩子（cudnn 产物 hook_patterns = opencuda_cudnn_*，已覆盖）──────────

extern "C" unsigned long long opencuda_cudnn_normfilter_derivednorm_local_count(void) {
  NormFilterStats& stats = NormFilterStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.derivednorm_local;
}

extern "C" unsigned long long opencuda_cudnn_normfilter_derivednorm_error_count(void) {
  NormFilterStats& stats = NormFilterStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.derivednorm_error;
}

extern "C" unsigned long long opencuda_cudnn_normfilter_filtersize_local_count(void) {
  NormFilterStats& stats = NormFilterStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.filtersize_local;
}

extern "C" unsigned long long opencuda_cudnn_normfilter_filtersize_error_count(void) {
  NormFilterStats& stats = NormFilterStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.filtersize_error;
}

// 清空全部计数（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cudnn_normfilter_admit_reset_stats(void) {
  NormFilterStats& stats = NormFilterStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  stats.derivednorm_local = 0;
  stats.derivednorm_error = 0;
  stats.filtersize_local = 0;
  stats.filtersize_error = 0;
}