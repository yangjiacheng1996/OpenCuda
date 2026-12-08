// OpenCuda · cuDNN · 描述符派生 hybrid 三枚（SA-0107 · 类 (i) 可本地化子集批）
//
// 任务：T-class1-localizable-subset · SA-0107
//
// ── 本文件负责的符号（3 个）────────────────────────────────────────────────────
//
//   cudnnGetPooling2dForwardOutputDim —— hybrid（官方 getter 读描述符 + 我们的公式）
//   cudnnGetPoolingNdForwardOutputDim —— hybrid（同上）
//   cudnnDeriveBNTensorDescriptor     —— hybrid（官方 getter + 模式语义 + 官方 setter 写）
//
// ── 判定依据（triage §3.2「Pooling desc 剩余」「BN desc 派生」行；任务书 §一）──────
//
//   三个符号都是「描述符的纯函数」：输入 = 描述符状态（官方不透明对象），
//   输出 = 维度/描述符内容。状态读取**经官方 getter**（ResolveAs 解析改名副本；
//   不解引用官方结构体 —— §7.2 红线），计算逻辑是**我们的**（公开文档公式 +
//   模式语义）→ hybrid，任务书 §一 判定规则第 1 条的教科书案例。
//   DeriveBN 的写路径：derivedBnDesc 是调用方持有的官方张量描述符 → 写它**只能**
//   经官方 setter（cudnnSetTensorNdDescriptor，ResolveAs）—— 直接写内存 = 触碰
//   不透明布局（红线）；自造对象 = SA-0104「永不接管」红线。官方 setter 保持
//   「对象归官方、唯一真相源」—— 与 SA-0102 PoolingForward 读路径同一纪律。
//
// ── 语义 grounding（官方行为探针 ~/sa0107/probe_sa0107.out，cudnn 9.24.0 实测）──
//
//   **公式**（三组配置实证）：out[d] = (in[d] + 2*pad[d] - window[d]) / stride[d] + 1
//     MAX 2x2 s2 p0, 16x3x224x224 → 16,3,112,112 ✓
//     AVG_INC 2x2 s2 p1 → 16,3,113,113 ✓（(224+2-2)/2+1）
//     MAXDET 3x3 s2 p0 → 16,3,111,111 ✓（(224-3)/2+1）
//     3D：pool 3x3x3 s2 p0, 8x3x16x16x16 → 8,3,7,7,7 ✓
//
//   **OutDim2d 错误契约**（实测）：
//     NULL poolingDesc / NULL inputTensorDesc / 张量非 4D / 池化描述符非 2D
//       → rc=2000（CUDNN_STATUS_BAD_PARAM）且**四个出参全部写 0**（哨兵 -7 → 0）。
//     NULL 出参指针 → 官方**直接解引用 → 段错误**（探针实证，exit 139）。
//       §9.2.1 第 3 条：官方会段错误的路径不进差分/单测；我们的实现做防御
//       （回 2000、不写 —— 无官方可观测对照，报告标注）。
//
//   **OutDimNd 错误契约**（实测）：
//     约束 nbDims - 2 == 池化描述符 nbDims（实证：(4,2d)✓ (5,3d)✓；
//     (5,2d)✗ (4,3d)✗ (2,3d)✗ (3,3d)✗ (6,3d)✗ → 全 2000）。
//     nbDims ∈ {0,-1} → 2000。NULL poolingDesc → 2000 且**出参不动**（哨兵保持
//     —— 与 OutDim2d 的「写 0」不同，逐函数复刻，不混）。
//     nbDims > 张量实际维数 → 2000（(6, 5D 张量) 实证）。
//
//   **DeriveBN 契约**（实测，xDesc = 16x3x224x224 FLOAT）：
//     mode=0 PER_ACTIVATION  → dims=[1,C,H,W]   strides=连续（150528,50176,224,1）
//     mode=1 SPATIAL         → dims=[1,C,1,1]   strides=连续（3,1,1,1）
//     mode=2 SPATIAL_PERSISTENT → 同 SPATIAL
//     dtype 跟随 xDesc（DOUBLE xDesc → 派生 dtype=DOUBLE 实证）。
//     5D xDesc 亦可行（nbDims 保持 5；SPATIAL → [1,3,1,1,1] 实证）→ 非 4D-only。
//     mode=3 / -1 → rc=2000 且 derivedBnDesc **不被改动**（保持前一次状态）。
//     NULL derivedBnDesc → 2000。NULL xDesc → 官方**段错误**（探针实证）→
//     防御 2000 不动（无官方可观测对照，报告标注）。
//
//   **防御性接受域**（未观测格 → 一律 2000 + 对应出参纪律，报告标注「无官方
//   对照」）：维度/窗口/步长 <= 0、padding < 0、计算结果 <= 0、nbDims 超
//   [3, CUDNN_DIM_MAX-2]、DeriveBN 的 xDesc 维数 < 2 —— 官方行为未观测，
//   我们取 BAD_PARAM（该函数族的公开错误码），不伪造成功（§5.3 红线）。
//
// ── 打点 ───────────────────────────────────────────────────────────────────────
//
//   本地路径（成功与错误都算我们作答）→ RecordCall("cudnn", <符号>, false)；
//   per-symbol local / error 计数（opencuda_cudnn_deschelpers_* 钩子）。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）────────────────────────────────────
//
// tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
// src/libcudart/** 下的强定义，据此跳过为这些符号生成弱桩：
//   * 真正的定义**必须能被「行首完整定义形态」的正则认出**（定义写在一行里）；
//   * 块注释里独占一行的完整签名会被误判 → 本文件只用 // 行注释，
//     且不在注释里写出完整形态的签名。
//   ⚠️ 词边界：cudnnGetPooling2dForwardOutputDim 与 cudnnGetPoolingNdForwardOutputDim
//   是两个独立符号（SA-0090 坑 #4 同款）。

#include <cudnn.h>

#include <mutex>

#include "forward/forward_dispatch.h"

namespace {

// ── 官方公开 getter / setter（**只经官方调用**，不解引用官方不透明结构体）────────
//
// 这些声明带 CUDNN_DEPRECATED（公开头标 deprecated）—— decltype(&::sym) 取
// 指针类型不触发 -Wdeprecated-declarations（SA-0102 cudnn_pooling_ops.cc 同款，
// 本环境零警告实证）；经函数指针调用同样不触发。
using GetPoolingNdDescriptorFn = decltype(&::cudnnGetPoolingNdDescriptor);
using GetTensorNdDescriptorFn = decltype(&::cudnnGetTensorNdDescriptor);
using SetTensorNdDescriptorFn = decltype(&::cudnnSetTensorNdDescriptor);

GetPoolingNdDescriptorFn ResolveGetPoolingNdDescriptor() {
  return opencuda::forward::ResolveAs<GetPoolingNdDescriptorFn>(
      "cudnnGetPoolingNdDescriptor", "cudnn");
}

GetTensorNdDescriptorFn ResolveGetTensorNdDescriptor() {
  return opencuda::forward::ResolveAs<GetTensorNdDescriptorFn>(
      "cudnnGetTensorNdDescriptor", "cudnn");
}

SetTensorNdDescriptorFn ResolveSetTensorNdDescriptor() {
  return opencuda::forward::ResolveAs<SetTensorNdDescriptorFn>(
      "cudnnSetTensorNdDescriptor", "cudnn");
}

// 张量描述符读取上限（CUDNN_DIM_MAX = 8，公开头 cudnn_graph.h:505）。
constexpr int kMaxTensorDims = 8;
// 池化描述符空间维数读取上限（与 SA-0102 pooling 内核同上限；官方写回实际
// nbDims 可能更大 → 数组只收前 5 个，超出由调用方拒绝）。
constexpr int kMaxPoolSpatialDims = 5;

// ── 观测计数（纯观测，零行为影响）──────────────────────────────────────────────
struct DescHelperStats {
  std::mutex mutex;
  unsigned long long outdim2d_local = 0;
  unsigned long long outdim2d_error = 0;
  unsigned long long outdimnd_local = 0;
  unsigned long long outdimnd_error = 0;
  unsigned long long derivebn_local = 0;
  unsigned long long derivebn_error = 0;
};

DescHelperStats& DescHelperStatsRef() {
  static DescHelperStats* stats = new DescHelperStats();
  return *stats;
}

void NoteOutDim2d(bool error) {
  try {
    DescHelperStats& stats = DescHelperStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.outdim2d_local;
    if (error) {
      ++stats.outdim2d_error;
    }
  } catch (...) {
  }
}

void NoteOutDimNd(bool error) {
  try {
    DescHelperStats& stats = DescHelperStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.outdimnd_local;
    if (error) {
      ++stats.outdimnd_error;
    }
  } catch (...) {
  }
}

void NoteDeriveBn(bool error) {
  try {
    DescHelperStats& stats = DescHelperStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.derivebn_local;
    if (error) {
      ++stats.derivebn_error;
    }
  } catch (...) {
  }
}

// ── 描述符快照（与 SA-0102 cudnn_pooling_ops.cc 同款形态）───────────────────────

struct PoolSnapshot {
  int nb_dims = -1;  // 空间维数（官方写回的实际值）
  int window[kMaxPoolSpatialDims] = {};
  int padding[kMaxPoolSpatialDims] = {};
  int stride[kMaxPoolSpatialDims] = {};
};

struct TensorSnapshot {
  int data_type = -1;
  int nb_dims = -1;
  int dims[kMaxTensorDims] = {};
};

// 读池化描述符（经官方 getter；读不到不猜）。
bool ReadPoolSnapshot(GetPoolingNdDescriptorFn getter,
                      const cudnnPoolingDescriptor_t desc, PoolSnapshot* out) {
  if (getter == nullptr || desc == nullptr) {
    return false;
  }
  cudnnPoolingMode_t mode = CUDNN_POOLING_MAX;
  cudnnNanPropagation_t nan_opt = CUDNN_NOT_PROPAGATE_NAN;
  int nb = -1;
  int window[kMaxPoolSpatialDims] = {};
  int padding[kMaxPoolSpatialDims] = {};
  int stride[kMaxPoolSpatialDims] = {};
  const cudnnStatus_t rc = getter(
      desc, kMaxPoolSpatialDims, &mode, &nan_opt, &nb, window, padding, stride);
  if (rc != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->nb_dims = nb;
  for (int i = 0; i < kMaxPoolSpatialDims; ++i) {
    out->window[i] = window[i];
    out->padding[i] = padding[i];
    out->stride[i] = stride[i];
  }
  return true;
}

// 读张量描述符（经官方 getter；nbDimsRequested 为请求维数，官方写回实际值）。
bool ReadTensorSnapshot(GetTensorNdDescriptorFn getter,
                        const cudnnTensorDescriptor_t desc, int nb_dims_requested,
                        TensorSnapshot* out) {
  if (getter == nullptr || desc == nullptr || nb_dims_requested <= 0 ||
      nb_dims_requested > kMaxTensorDims) {
    return false;
  }
  cudnnDataType_t type = CUDNN_DATA_FLOAT;
  int nb = -1;
  int dims[kMaxTensorDims] = {};
  int strides[kMaxTensorDims] = {};
  const cudnnStatus_t rc = getter(desc, nb_dims_requested, &type, &nb, dims,
                                  strides);
  if (rc != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->data_type = static_cast<int>(type);
  out->nb_dims = nb;
  for (int i = 0; i < nb_dims_requested && i < kMaxTensorDims; ++i) {
    out->dims[i] = dims[i];
  }
  return true;
}

// 池化输出公式（公开文档公式；三组配置探针实证，见文件头）：
//   out[d] = (in[d] + 2*pad[d] - window[d]) / stride[d] + 1
// 返回 false = 几何非法（防御性接受域：窗口/步长 > 0、pad >= 0、结果 > 0）。
bool PoolOutputDim(int in_dim, int window, int padding, int stride, int* out) {
  if (window <= 0 || stride <= 0 || padding < 0 || in_dim <= 0) {
    return false;
  }
  const int value = (in_dim + 2 * padding - window) / stride + 1;
  if (value <= 0) {
    return false;
  }
  *out = value;
  return true;
}

}  // namespace

// 计算 2D 池化的输出维度（hybrid：官方 getter 读描述符 + 我们的公式）。
// 错误契约（官方实测）：描述符 NULL / 张量非 4D / 池化描述符非 2D / 几何非法
//   → CUDNN_STATUS_BAD_PARAM(2000) 且四个出参全部写 0。
// NULL 出参指针：官方段错误（不观测）→ 防御回 2000 不写（报告标注）。
extern "C" cudnnStatus_t cudnnGetPooling2dForwardOutputDim(const cudnnPoolingDescriptor_t poolingDesc, const cudnnTensorDescriptor_t inputTensorDesc, int *n, int *c, int *h, int *w) {
  // ① 出参指针：任一 NULL → 防御 2000（官方对此路径段错误，无对照）。
  if (n == nullptr || c == nullptr || h == nullptr || w == nullptr) {
    NoteOutDim2d(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetPooling2dForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ② 描述符 NULL → 官方实测 2000 + 出参写 0 → 复刻。
  if (poolingDesc == nullptr || inputTensorDesc == nullptr) {
    *n = 0;
    *c = 0;
    *h = 0;
    *w = 0;
    NoteOutDim2d(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetPooling2dForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ③ 读描述符状态（经官方 getter；读不到不猜）。
  GetPoolingNdDescriptorFn pool_getter = ResolveGetPoolingNdDescriptor();
  GetTensorNdDescriptorFn tensor_getter = ResolveGetTensorNdDescriptor();
  PoolSnapshot pool;
  TensorSnapshot tensor;
  if (!ReadPoolSnapshot(pool_getter, poolingDesc, &pool) ||
      !ReadTensorSnapshot(tensor_getter, inputTensorDesc, kMaxTensorDims,
                          &tensor)) {
    *n = 0;
    *c = 0;
    *h = 0;
    *w = 0;
    NoteOutDim2d(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetPooling2dForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ④ 维数契约（官方实测）：池化描述符必须 2D、张量必须 4D。
  if (pool.nb_dims != 2 || tensor.nb_dims != 4) {
    *n = 0;
    *c = 0;
    *h = 0;
    *w = 0;
    NoteOutDim2d(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetPooling2dForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ⑤ 公式（防御性接受域见文件头；几何非法 → 2000 + 写 0）。
  int out_h = 0;
  int out_w = 0;
  if (!PoolOutputDim(tensor.dims[2], pool.window[0], pool.padding[0],
                     pool.stride[0], &out_h) ||
      !PoolOutputDim(tensor.dims[3], pool.window[1], pool.padding[1],
                     pool.stride[1], &out_w) ||
      tensor.dims[0] <= 0 || tensor.dims[1] <= 0) {
    *n = 0;
    *c = 0;
    *h = 0;
    *w = 0;
    NoteOutDim2d(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetPooling2dForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  *n = tensor.dims[0];
  *c = tensor.dims[1];
  *h = out_h;
  *w = out_w;
  opencuda::forward::RecordCall("cudnn", "cudnnGetPooling2dForwardOutputDim",
                                /*forwarded=*/false);
  NoteOutDim2d(/*error=*/false);
  return CUDNN_STATUS_SUCCESS;
}

// 计算 Nd 池化的输出维度（hybrid，同上）。
// 约束（官方实测）：nbDims - 2 == 池化描述符 nbDims；nbDims ∈ [3, 7]
//   （空间维上限 5 = 内核展开上限的防御延伸）；张量实际维数 == nbDims。
// 错误契约：2000 且**出参不动**（官方实测 NULL poolingDesc 哨兵保持；
// 与 OutDim2d 的「写 0」不同 —— 逐函数复刻）。
extern "C" cudnnStatus_t cudnnGetPoolingNdForwardOutputDim(const cudnnPoolingDescriptor_t poolingDesc, const cudnnTensorDescriptor_t inputTensorDesc, int nbDims, int outputTensorDimA[]) {
  // ① 出参数组 NULL → 防御 2000 不写（官方未观测；与 NULL 描述符同纪律）。
  if (outputTensorDimA == nullptr) {
    NoteOutDimNd(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetPoolingNdForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ② 描述符 NULL → 官方实测 2000 + 出参不动 → 复刻。
  if (poolingDesc == nullptr || inputTensorDesc == nullptr) {
    NoteOutDimNd(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetPoolingNdForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ③ nbDims 接受域（防御上限：空间维 ≤ kMaxPoolSpatialDims → nbDims ≤ 7）。
  if (nbDims < 3 || nbDims > kMaxPoolSpatialDims + 2) {
    NoteOutDimNd(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetPoolingNdForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ④ 读描述符状态（经官方 getter）。
  GetPoolingNdDescriptorFn pool_getter = ResolveGetPoolingNdDescriptor();
  GetTensorNdDescriptorFn tensor_getter = ResolveGetTensorNdDescriptor();
  PoolSnapshot pool;
  TensorSnapshot tensor;
  if (!ReadPoolSnapshot(pool_getter, poolingDesc, &pool) ||
      !ReadTensorSnapshot(tensor_getter, inputTensorDesc, nbDims, &tensor)) {
    NoteOutDimNd(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetPoolingNdForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ⑤ 维数契约（官方实测）：池化空间维数 == nbDims - 2；张量实际维数 == nbDims。
  if (pool.nb_dims != nbDims - 2 || tensor.nb_dims != nbDims) {
    NoteOutDimNd(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetPoolingNdForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ⑥ 公式（只写 nbDims 个条目 —— 与官方一致，不多写）。
  if (tensor.dims[0] <= 0 || tensor.dims[1] <= 0) {
    NoteOutDimNd(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnGetPoolingNdForwardOutputDim",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  outputTensorDimA[0] = tensor.dims[0];
  outputTensorDimA[1] = tensor.dims[1];
  for (int d = 0; d < nbDims - 2; ++d) {
    if (!PoolOutputDim(tensor.dims[2 + d], pool.window[d], pool.padding[d],
                       pool.stride[d], &outputTensorDimA[2 + d])) {
      NoteOutDimNd(/*error=*/true);
      opencuda::forward::RecordCall("cudnn", "cudnnGetPoolingNdForwardOutputDim",
                                    /*forwarded=*/false);
      return CUDNN_STATUS_BAD_PARAM;
    }
  }
  opencuda::forward::RecordCall("cudnn", "cudnnGetPoolingNdForwardOutputDim",
                                /*forwarded=*/false);
  NoteOutDimNd(/*error=*/false);
  return CUDNN_STATUS_SUCCESS;
}

// 派生 BatchNorm 参数张量描述符（hybrid：官方 getter 读 xDesc + 模式语义 +
// 官方 setter 写 derivedBnDesc —— 写路径只能经官方，见文件头）。
// 模式语义（公开头 cudnn_ops.h:1677-1689 + 探针实证）：
//   PER_ACTIVATION(0) → dims = [1, C, H, W, ...]（N→1，其余保持）
//   SPATIAL(1) / SPATIAL_PERSISTENT(2) → dims = [1, C, 1, 1, ...]（空间→1）
//   dtype 跟随 xDesc；nbDims 保持；strides = 派生形状的连续布局（探针实证）。
// 错误契约（官方实测）：mode 非法 / NULL derivedBnDesc → 2000 且**不改动**
// derivedBnDesc。NULL xDesc → 官方段错误（不观测）→ 防御 2000 不动。
extern "C" cudnnStatus_t cudnnDeriveBNTensorDescriptor(cudnnTensorDescriptor_t derivedBnDesc, const cudnnTensorDescriptor_t xDesc, cudnnBatchNormMode_t mode) {
  // ① derivedBnDesc NULL → 官方实测 2000（不动任何状态）→ 复刻。
  //    xDesc NULL → 官方段错误（探针实证）→ 防御 2000 不动（报告标注）。
  if (derivedBnDesc == nullptr || xDesc == nullptr) {
    NoteDeriveBn(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnDeriveBNTensorDescriptor",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ② mode 接受域（公开枚举 0/1/2；官方实测 3/-1 → 2000 不改动）。
  if (mode != CUDNN_BATCHNORM_PER_ACTIVATION &&
      mode != CUDNN_BATCHNORM_SPATIAL &&
      mode != CUDNN_BATCHNORM_SPATIAL_PERSISTENT) {
    NoteDeriveBn(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnDeriveBNTensorDescriptor",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ③ 读 xDesc（经官方 getter；读不到不猜）。
  GetTensorNdDescriptorFn tensor_getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot x;
  if (!ReadTensorSnapshot(tensor_getter, xDesc, kMaxTensorDims, &x)) {
    NoteDeriveBn(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnDeriveBNTensorDescriptor",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ④ 维数接受域（防御：至少 N+C 两维；上限 CUDNN_DIM_MAX）。
  //    观测：4D / 5D 可行（探针实证）；1D / 0D 未观测 → 拒绝（不猜）。
  if (x.nb_dims < 2 || x.nb_dims > kMaxTensorDims) {
    NoteDeriveBn(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnDeriveBNTensorDescriptor",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_BAD_PARAM;
  }
  // ⑤ 派生维度（我们的逻辑；公开模式语义 + 探针实证）。
  int dims[kMaxTensorDims] = {};
  dims[0] = 1;  // N → 1
  for (int d = 1; d < x.nb_dims; ++d) {
    if (x.dims[d] <= 0) {
      NoteDeriveBn(/*error=*/true);
      opencuda::forward::RecordCall("cudnn", "cudnnDeriveBNTensorDescriptor",
                                    /*forwarded=*/false);
      return CUDNN_STATUS_BAD_PARAM;
    }
    if (mode == CUDNN_BATCHNORM_PER_ACTIVATION) {
      dims[d] = x.dims[d];  // 保持（仅 N 折叠）
    } else {
      dims[d] = (d == 1) ? x.dims[d] : 1;  // C 保持，空间 → 1
    }
  }
  // ⑥ 连续 strides（派生形状的连续布局；探针实证与官方写回逐值一致）。
  int strides[kMaxTensorDims] = {};
  strides[x.nb_dims - 1] = 1;
  for (int d = x.nb_dims - 2; d >= 0; --d) {
    strides[d] = strides[d + 1] * dims[d + 1];
  }
  // ⑦ 写 derivedBnDesc —— **经官方 setter**（对象归官方，唯一真相源）。
  //    setter 失败（理论上不应发生：官方对象合法）→ 透传官方 rc，不伪造。
  SetTensorNdDescriptorFn setter = ResolveSetTensorNdDescriptor();
  if (setter == nullptr) {
    NoteDeriveBn(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnDeriveBNTensorDescriptor",
                                  /*forwarded=*/false);
    return CUDNN_STATUS_INTERNAL_ERROR;
  }
  const cudnnStatus_t rc = setter(
      derivedBnDesc, static_cast<cudnnDataType_t>(x.data_type), x.nb_dims, dims,
      strides);
  if (rc != CUDNN_STATUS_SUCCESS) {
    NoteDeriveBn(/*error=*/true);
    opencuda::forward::RecordCall("cudnn", "cudnnDeriveBNTensorDescriptor",
                                  /*forwarded=*/false);
    return rc;
  }
  opencuda::forward::RecordCall("cudnn", "cudnnDeriveBNTensorDescriptor",
                                /*forwarded=*/false);
  NoteDeriveBn(/*error=*/false);
  return CUDNN_STATUS_SUCCESS;
}

// ── 对外观测钩子（cudnn 产物 hook_patterns = opencuda_cudnn_*，已覆盖）──────────

extern "C" unsigned long long opencuda_cudnn_deschelpers_outdim2d_local_count(void) {
  DescHelperStats& stats = DescHelperStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.outdim2d_local;
}

extern "C" unsigned long long opencuda_cudnn_deschelpers_outdim2d_error_count(void) {
  DescHelperStats& stats = DescHelperStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.outdim2d_error;
}

extern "C" unsigned long long opencuda_cudnn_deschelpers_outdimnd_local_count(void) {
  DescHelperStats& stats = DescHelperStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.outdimnd_local;
}

extern "C" unsigned long long opencuda_cudnn_deschelpers_outdimnd_error_count(void) {
  DescHelperStats& stats = DescHelperStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.outdimnd_error;
}

extern "C" unsigned long long opencuda_cudnn_deschelpers_derivebn_local_count(void) {
  DescHelperStats& stats = DescHelperStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.derivebn_local;
}

extern "C" unsigned long long opencuda_cudnn_deschelpers_derivebn_error_count(void) {
  DescHelperStats& stats = DescHelperStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.derivebn_error;
}

// 清空全部计数（单测/差分每个用例开始前调用）。
extern "C" void opencuda_cudnn_deschelpers_admit_reset_stats(void) {
  DescHelperStats& stats = DescHelperStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  stats.outdim2d_local = 0;
  stats.outdim2d_error = 0;
  stats.outdimnd_local = 0;
  stats.outdimnd_error = 0;
  stats.derivebn_local = 0;
  stats.derivebn_error = 0;
}