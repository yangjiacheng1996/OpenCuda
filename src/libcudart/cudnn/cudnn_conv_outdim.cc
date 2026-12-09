// OpenCuda · cuDNN · Conv 输出维度 hybrid 两枚（SA-0108 · 类 (i) frontier 收口批）
//
// 任务：T-class1-final-five · SA-0108
//
// ── 本文件负责的符号（2 个）────────────────────────────────────────────────────
//
//   cudnnGetConvolution2dForwardOutputDim —— hybrid（官方 getter 读三个描述符 + 我们的公式）
//   cudnnGetConvolutionNdForwardOutputDim —— hybrid（同上）
//
// ── 判定依据（SA-0107 §1.5 #3 候选 ①②；任务书 §一 判定规则第 1 条）──────────────
//
//   两个符号都是「描述符的纯函数」：输入 = 三个描述符的状态（官方不透明对象），
//   输出 = 输出张量维度。状态读取**经官方 getter**（ResolveAs 解析改名副本；
//   不解引用官方结构体 —— §7.2 红线），计算逻辑是**我们的**（公开卷积输出公式）。
//   与 SA-0107 的 Pooling OutputDim 同模式（cudnn_desc_helpers.cc 先例），
//   公式多了 dilation 与 groups 一致性检查。
//
// ── 语义 grounding（官方行为探针 ~/sa0108/probe_sa0108.out 等，cudnn 9.24.0 实测）──
//
//   **公式**（多组配置实证，含 dilation / 非对称 pad / stride / groups）：
//     out[d] = (in[d] + 2*pad[d] - dilation[d]*(k[d]-1) - 1) / stride[d] + 1
//     其中 in = 输入张量空间维，k = 滤波器空间维，pad/stride/dilation = 卷积描述符。
//     实证例：7x7 s2 p3 dil1：(224 + 6 - 6 - 1)/2 + 1 = 223/2 + 1 = 112 ✓
//             dil2：(224 + 6 - 2*6 - 1)/2 + 1 = 217/2 + 1 = 109 ✓
//             非对称 pad(1,2) s(2,1) dil(1,2) 3x5：h=18 w=31 ✓
//     2d 版：n = 输入 N，c = 滤波器 K（**与 groups 无关**，groups8 实证 c=64=K）✓
//     Nd 版：out[0]=N，out[1]=K，out[2+d] 按上式（逐维独立）✓
//
//   **2d 版错误契约**（实测，两种纪律）：
//     结构错误（NULL 描述符 / 张量非 4D / 滤波器非 4D / 卷积非 2D / C 不匹配 /
//     groups 不整除 C）→ rc=2000 且**四个出参全部写 0**。
//     几何错误（输出维 ≤ 0）→ rc=2000 且 **n/c 写实际值、h/w 写「有效则计算值
//     否则 0」**（partial_wbad：h=30 有效写入、w=0；partial_hbad：h=0,w=0）。
//     NULL 出参指针 → 官方**直接解引用 → 段错误**（探针实证 exit 139 ×2）。
//       §9.2.1 第 3 条：官方会段错误的路径不进差分/单测；我们防御（回 2000 不写）。
//
//   **Nd 版错误契约**（实测，与 2d 版不同 —— 逐函数复刻，不混）：
//     结构错误（NULL / 维数约束破坏 / C 不匹配 / groups 不整除 / nb 越界）
//       → rc=2000 且**出参完全不动**（哨兵保持；含 NULL 出参数组 —— 不崩，
//       与 2d 版的段错误不同）。
//     几何错误 → rc=2000 且 **out[0]/out[1] 已写（N/K），空间维按序写入、
//     遇第一个无效即停**（ndgeom：2,4 写入后停；ndpartial：2,16,30 写入后停）。
//     维数约束（实测收敛）：
//       * 张量实际维数 == 卷积空间维数 + 2（**严格**；8D 张量 + 2d 卷积 + nb=4 → 2000）；
//       * 滤波器维数 == 卷积空间维数 + 2（全部实证成功例满足；防御性执行）；
//       * nb ∈ [0, min(8, 张量实际维数)]（nb=0/1/2 → 只写 N/K 且 rc=0；
//         nb=7 > 6D 张量 → 2000；nb=9 → 2000；nb=8 + 8D → rc=0）；
//       * nb 只决定**写几个条目**，与卷积/张量维数解耦（nb=4 + 3d 卷积 + 5D 张量
//         → rc=0 写 4 个条目，实证）。
//     groups 一致性（与 2d 同款）：groups 整除输入 C 且 滤波器 C == 输入 C / groups
//       （ndg2ok ✓ / ndg3bad → 2000 不动）。
//
//   **官方 getter 的请求长度语义**（实测，实现读取策略的依据）：
//     cudnnGetConvolutionNdDescriptor：req ≤ 6 恒 rc=0 且写回实际维数 al；
//     req ∈ {7,8} → 3000（与实际维数无关）。req=1 也写回 al=实际值。
//     → 读取策略：先 req=1 探 al，再 req=al 全量读（al ≤ 6 恒成立 ——
//     张量维数上限 CUDNN_DIM_MAX=8 → 空间维 ≤ 6）。
//
//   **防御性接受域**（未观测格 → 一律对应纪律的错误码，报告标注「无官方对照」）：
//     卷积空间维 > 6（getter req 上界外）、Nb 版 nb > 8、维度 ≤ 0（Set 拒绝，
//     不可达）—— 我们拒绝（2000 + 对应出参纪律），不伪造成功（§5.3 红线）。
//
// ── 打点 ───────────────────────────────────────────────────────────────────────
//
//   本地路径（成功与错误都算我们作答）→ RecordCall("cudnn", <符号>, false)；
//   per-symbol local / error 计数（opencuda_cudnn_convoutdim_* 钩子）。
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

// ── 官方公开 getter（**只经官方调用**，不解引用官方不透明结构体）────────────────
//
// 这些声明带 CUDNN_DEPRECATED —— decltype(&::sym) 取指针类型不触发
// -Wdeprecated-declarations（SA-0102/0107 同款，本环境零警告实证）。
using GetConvolutionNdDescriptorFn = decltype(&::cudnnGetConvolutionNdDescriptor);
using GetConvolutionGroupCountFn = decltype(&::cudnnGetConvolutionGroupCount);
using GetTensorNdDescriptorFn = decltype(&::cudnnGetTensorNdDescriptor);
using GetFilterNdDescriptorFn = decltype(&::cudnnGetFilterNdDescriptor);

GetConvolutionNdDescriptorFn ResolveGetConvolutionNdDescriptor() {
  return opencuda::forward::ResolveAs<GetConvolutionNdDescriptorFn>(
      "cudnnGetConvolutionNdDescriptor", "cudnn");
}

GetConvolutionGroupCountFn ResolveGetConvolutionGroupCount() {
  return opencuda::forward::ResolveAs<GetConvolutionGroupCountFn>(
      "cudnnGetConvolutionGroupCount", "cudnn");
}

GetTensorNdDescriptorFn ResolveGetTensorNdDescriptor() {
  return opencuda::forward::ResolveAs<GetTensorNdDescriptorFn>(
      "cudnnGetTensorNdDescriptor", "cudnn");
}

GetFilterNdDescriptorFn ResolveGetFilterNdDescriptor() {
  return opencuda::forward::ResolveAs<GetFilterNdDescriptorFn>(
      "cudnnGetFilterNdDescriptor", "cudnn");
}

// 张量描述符读取上限（CUDNN_DIM_MAX = 8，公开头 cudnn_graph.h）。
constexpr int kMaxTensorDims = 8;
// 卷积空间维数上限：张量维数上限 8 → 空间维 ≤ 6；且官方 getter 的
// arrayLengthRequested ≤ 6 才恒成功（req 7/8 → 3000，探针实证）。
constexpr int kMaxConvSpatialDims = 6;

// ── 观测计数（纯观测，零行为影响）──────────────────────────────────────────────
struct ConvOutDimStats {
  std::mutex mutex;
  unsigned long long conv2d_local = 0;
  unsigned long long conv2d_error = 0;
  unsigned long long convnd_local = 0;
  unsigned long long convnd_error = 0;
};

ConvOutDimStats& ConvOutDimStatsRef() {
  static ConvOutDimStats* stats = new ConvOutDimStats();
  return *stats;
}

void NoteConv2d(bool error) {
  try {
    ConvOutDimStats& stats = ConvOutDimStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.conv2d_local;
    if (error) {
      ++stats.conv2d_error;
    }
  } catch (...) {
  }
}

void NoteConvNd(bool error) {
  try {
    ConvOutDimStats& stats = ConvOutDimStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.convnd_local;
    if (error) {
      ++stats.convnd_error;
    }
  } catch (...) {
  }
}

// ── 描述符快照（与 SA-0107 cudnn_desc_helpers.cc 同款形态）───────────────────────

struct ConvSnapshot {
  int nb_dims = -1;  // 空间维数（官方写回的实际值）
  int pad[kMaxConvSpatialDims] = {};
  int stride[kMaxConvSpatialDims] = {};
  int dil[kMaxConvSpatialDims] = {};
  int groups = 1;
};

struct TensorSnapshot {
  int data_type = -1;
  int nb_dims = -1;
  int dims[kMaxTensorDims] = {};
};

struct FilterSnapshot {
  int data_type = -1;
  int nb_dims = -1;
  int dims[kMaxTensorDims] = {};
};

// 读卷积描述符（经官方 getter；两段式：req=1 探实际维数 → req=al 全量读。
// 依据：getter 的 req ≤ 6 恒成功且写回实际维数，req 7/8 → 3000，探针实证）。
bool ReadConvSnapshot(GetConvolutionNdDescriptorFn getter,
                      GetConvolutionGroupCountFn group_getter,
                      const cudnnConvolutionDescriptor_t desc,
                      ConvSnapshot* out) {
  if (getter == nullptr || group_getter == nullptr || desc == nullptr) {
    return false;
  }
  cudnnConvolutionMode_t mode = CUDNN_CROSS_CORRELATION;
  cudnnDataType_t compute_type = CUDNN_DATA_FLOAT;
  int pad[kMaxConvSpatialDims] = {};
  int stride[kMaxConvSpatialDims] = {};
  int dil[kMaxConvSpatialDims] = {};
  int array_length = -1;
  cudnnStatus_t rc = getter(desc, 1, &array_length, pad, stride, dil, &mode,
                            &compute_type);
  if (rc != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  if (array_length < 1 || array_length > kMaxConvSpatialDims) {
    return false;  // 防御：空间维 > 6 时官方 getter 自身拒绝（req 上界实证）。
  }
  rc = getter(desc, array_length, &array_length, pad, stride, dil, &mode,
              &compute_type);
  if (rc != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  int groups = 1;
  rc = group_getter(desc, &groups);
  if (rc != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->nb_dims = array_length;
  for (int i = 0; i < kMaxConvSpatialDims; ++i) {
    out->pad[i] = pad[i];
    out->stride[i] = stride[i];
    out->dil[i] = dil[i];
  }
  out->groups = groups;
  return true;
}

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

// 读滤波器描述符（经官方 getter；req=8 对 2D..8D 滤波器实证 rc=0）。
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

// groups 一致性（官方实测：groups 必须整除输入 C，且滤波器 C == 输入 C / groups；
// c_mismatch / c_mismatch2 / groups_bad / ndg3bad 实证 → 2000）。
bool GroupsConsistent(const TensorSnapshot& input, const FilterSnapshot& filter,
                      int groups) {
  if (groups < 1 || input.dims[1] <= 0) {
    return false;
  }
  if (input.dims[1] % groups != 0) {
    return false;
  }
  return filter.dims[1] == input.dims[1] / groups;
}

// 卷积输出公式（公开文档公式；多组配置探针实证，见文件头）：
//   out = (in + 2*pad - dilation*(k-1) - 1) / stride + 1
// 返回 false = 几何非法（防御性接受域：维度/滤波核 > 0、pad >= 0、
// stride/dilation > 0、分子 >= 0、结果 > 0 —— 分子 < 0 直接拒绝，
// 规避 C++ 截断除法与向下取整的分歧；该格官方一律报错，实证一致）。
bool ConvOutputDim(int in_dim, int filter_dim, int padding, int stride,
                   int dilation, int* out) {
  if (in_dim <= 0 || filter_dim <= 0 || padding < 0 || stride <= 0 ||
      dilation <= 0) {
    return false;
  }
  const int numerator = in_dim + 2 * padding - dilation * (filter_dim - 1) - 1;
  if (numerator < 0) {
    return false;
  }
  const int value = numerator / stride + 1;
  if (value <= 0) {
    return false;
  }
  *out = value;
  return true;
}

}  // namespace

// 计算 2D 卷积的输出维度（hybrid：官方 getter 读三个描述符 + 我们的公式）。
// 错误契约（官方实测，两种纪律）：
//   结构错误（NULL / 维数不符 / C 不匹配 / groups 不整除）→ 2000 + 四个出参写 0；
//   几何错误（输出维 ≤ 0）→ 2000 + n/c 写实际值、h/w 写「有效则计算值否则 0」。
// NULL 出参指针：官方段错误（不观测）→ 防御回 2000 不写（报告标注）。
extern "C" cudnnStatus_t cudnnGetConvolution2dForwardOutputDim(const cudnnConvolutionDescriptor_t convDesc, const cudnnTensorDescriptor_t inputTensorDesc, const cudnnFilterDescriptor_t filterDesc, int *n, int *c, int *h, int *w) {
  // ① 出参指针：任一 NULL → 防御 2000（官方对此路径段错误，无对照）。
  if (n == nullptr || c == nullptr || h == nullptr || w == nullptr) {
    NoteConv2d(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetConvolution2dForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ② 描述符 NULL → 官方实测 2000 + 出参写 0 → 复刻。
  if (convDesc == nullptr || inputTensorDesc == nullptr ||
      filterDesc == nullptr) {
    *n = 0;
    *c = 0;
    *h = 0;
    *w = 0;
    NoteConv2d(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetConvolution2dForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ③ 读描述符状态（经官方 getter；读不到不猜）。
  ConvSnapshot conv;
  TensorSnapshot input;
  FilterSnapshot filter;
  if (!ReadConvSnapshot(ResolveGetConvolutionNdDescriptor(),
                        ResolveGetConvolutionGroupCount(), convDesc, &conv) ||
      !ReadTensorSnapshot(ResolveGetTensorNdDescriptor(), inputTensorDesc,
                          &input) ||
      !ReadFilterSnapshot(ResolveGetFilterNdDescriptor(), filterDesc,
                          &filter)) {
    *n = 0;
    *c = 0;
    *h = 0;
    *w = 0;
    NoteConv2d(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetConvolution2dForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ④ 维数契约（官方实测）：卷积 2D、张量 4D、滤波器 4D。
  if (conv.nb_dims != 2 || input.nb_dims != 4 || filter.nb_dims != 4) {
    *n = 0;
    *c = 0;
    *h = 0;
    *w = 0;
    NoteConv2d(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetConvolution2dForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ⑤ groups 一致性（官方实测：不整除 / C 不匹配 → 2000 + 写 0）。
  if (!GroupsConsistent(input, filter, conv.groups)) {
    *n = 0;
    *c = 0;
    *h = 0;
    *w = 0;
    NoteConv2d(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetConvolution2dForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ⑥ 公式 + 几何错误纪律（官方实测）：n/c 写实际值；h/w 有效则写计算值、
  //    无效写 0；h 无效时 w 也写 0（partial_hbad / partial_wbad / degenerate 实证）。
  int out_h = 0;
  int out_w = 0;
  const bool h_ok = ConvOutputDim(input.dims[2], filter.dims[2], conv.pad[0],
                                  conv.stride[0], conv.dil[0], &out_h);
  const bool w_ok =
      h_ok && ConvOutputDim(input.dims[3], filter.dims[3], conv.pad[1],
                            conv.stride[1], conv.dil[1], &out_w);
  *n = input.dims[0];
  *c = filter.dims[0];
  *h = h_ok ? out_h : 0;
  *w = w_ok ? out_w : 0;
  if (!h_ok || !w_ok) {
    NoteConv2d(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetConvolution2dForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  opencuda::forward::RecordCall("cudnn", "cudnnGetConvolution2dForwardOutputDim",
                                /*forwarded=*/false);
  NoteConv2d(/*error=*/false);
  return CUDNN_STATUS_SUCCESS;
}

// 计算 Nd 卷积的输出维度（hybrid，同上）。
// 维数约束（官方实测）：张量实际维数 == 卷积空间维数 + 2（严格）；
//   滤波器维数 == 卷积空间维数 + 2（防御性执行）；
//   nb ∈ [0, min(8, 张量实际维数)]；nb 只决定写几个条目。
// 错误契约（官方实测，与 2d 版不同）：
//   结构错误 → 2000 + 出参**完全不动**（含 NULL 出参数组 —— 官方不崩）；
//   几何错误 → 2000 + out[0]/out[1] 已写（N/K），空间维按序写、遇第一个无效即停。
extern "C" cudnnStatus_t cudnnGetConvolutionNdForwardOutputDim(const cudnnConvolutionDescriptor_t convDesc, const cudnnTensorDescriptor_t inputTensorDesc, const cudnnFilterDescriptor_t filterDesc, int nbDims, int tensorOutputDimA[]) {
  // ① 出参数组 NULL → 官方实测 2000 不崩不动 → 复刻。
  if (tensorOutputDimA == nullptr) {
    NoteConvNd(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetConvolutionNdForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ② 描述符 NULL → 官方实测 2000 + 出参不动 → 复刻。
  if (convDesc == nullptr || inputTensorDesc == nullptr ||
      filterDesc == nullptr) {
    NoteConvNd(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetConvolutionNdForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ③ nb 下界（官方实测 nb=-1 → 2000 不动；上界见 ⑥）。
  if (nbDims < 0) {
    NoteConvNd(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetConvolutionNdForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ④ 读描述符状态（经官方 getter；读不到不猜 → 不动纪律）。
  ConvSnapshot conv;
  TensorSnapshot input;
  FilterSnapshot filter;
  if (!ReadConvSnapshot(ResolveGetConvolutionNdDescriptor(),
                        ResolveGetConvolutionGroupCount(), convDesc, &conv) ||
      !ReadTensorSnapshot(ResolveGetTensorNdDescriptor(), inputTensorDesc,
                          &input) ||
      !ReadFilterSnapshot(ResolveGetFilterNdDescriptor(), filterDesc,
                          &filter)) {
    NoteConvNd(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetConvolutionNdForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ⑤ 维数契约（官方实测）：张量 == 卷积 + 2（严格）；滤波器 == 卷积 + 2（防御）；
  //    groups 一致性（ndg3bad / ndcmismatch 实证 → 2000 不动）。
  if (input.nb_dims != conv.nb_dims + 2 ||
      filter.nb_dims != conv.nb_dims + 2 ||
      !GroupsConsistent(input, filter, conv.groups)) {
    NoteConvNd(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetConvolutionNdForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ⑥ nb 上界（官方实测：nb=7 > 6D 张量 → 2000；nb=9 → 2000；nb=8 + 8D → rc=0）。
  if (nbDims > kMaxTensorDims || nbDims > input.nb_dims) {
    NoteConvNd(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetConvolutionNdForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ⑦ 写 N/K（官方实测：结构检查通过后**总是**先写这两个，几何失败也保留）。
  tensorOutputDimA[0] = input.dims[0];
  tensorOutputDimA[1] = filter.dims[0];
  // ⑧ 空间维按序写，遇第一个无效即停（ndgeom / ndpartial 实证）。
  //    nb ≤ 2 → 无空间维可写（nb=0/1/2 只写 N/K 且 rc=0，实证）。
  for (int d = 0; d < nbDims - 2; ++d) {
    if (!ConvOutputDim(input.dims[2 + d], filter.dims[2 + d], conv.pad[d],
                       conv.stride[d], conv.dil[d], &tensorOutputDimA[2 + d])) {
      NoteConvNd(/*error=*/true);
      opencuda::forward::RecordCall("cudnn", "cudnnGetConvolutionNdForwardOutputDim",
                                    /*forwarded=*/false);
      return CUDNN_STATUS_BAD_PARAM;
    }
  }
  opencuda::forward::RecordCall("cudnn", "cudnnGetConvolutionNdForwardOutputDim",
                                /*forwarded=*/false);
  NoteConvNd(/*error=*/false);
  return CUDNN_STATUS_SUCCESS;
}

// ── 对外观测钩子（cudnn 产物 hook_patterns = opencuda_cudnn_*，已覆盖）──────────

extern "C" unsigned long long opencuda_cudnn_convoutdim_conv2d_local_count(void) {
  ConvOutDimStats& stats = ConvOutDimStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.conv2d_local;
}

extern "C" unsigned long long opencuda_cudnn_convoutdim_conv2d_error_count(void) {
  ConvOutDimStats& stats = ConvOutDimStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.conv2d_error;
}

extern "C" unsigned long long opencuda_cudnn_convoutdim_convnd_local_count(void) {
  ConvOutDimStats& stats = ConvOutDimStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.convnd_local;
}

extern "C" unsigned long long opencuda_cudnn_convoutdim_convnd_error_count(void) {
  ConvOutDimStats& stats = ConvOutDimStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.convnd_error;
}

// 清空全部计数（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cudnn_convoutdim_admit_reset_stats(void) {
  ConvOutDimStats& stats = ConvOutDimStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  stats.conv2d_local = 0;
  stats.conv2d_error = 0;
  stats.convnd_local = 0;
  stats.convnd_error = 0;
}