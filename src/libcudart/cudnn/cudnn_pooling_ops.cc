// OpenCuda · cuDNN · pooling 家族：PoolingForward（准入 → 自研 Nd 内核）
//
// 任务：T-cudnn-observed-ops · SA-0102（cudnn 观测面算子批 W→T 爬坡第一批）
//
// ── 本文件负责的符号（1 个；实测调用图 observed）────────────────────────────────
//
//   cudnnPoolingForward                observed 1 次（float32）
//
// ⚠️ 描述符三件套（cudnnCreate/DestroyPoolingDescriptor / cudnnSetPoolingNdDescriptor，
// 各 observed 1 次）**不在本文件** —— 2026-12-08 PM 决策（SA-0102 §9 = 选项 2，
// doctrine d_d「壳不爬」）：三件套维持 W（生成器弱桩），不做纯转发强壳。
// 处置记录见 docs/reports/surface/SA-0102.md §9 增补节与下方三件套定义原位置的注释。
//
// ── 为什么三件套维持 W（红线 D；SA-0090 §2.1 论证 + SA-0104「永不接管」）──────────
//
//   pooling 描述符是官方不透明对象（cudnnPoolingDescriptor_t =
//   struct cudnnPoolingStruct*，布局不可见）。Create/Destroy 是对象生命周期 →
//   对象必须归官方分配/释放；Set 写的状态（mode/nanOpt/window/pad/stride）住在
//   **官方对象**里 —— 不到达官方 = 静默行为分歧。SA-0090 对张量描述符三件套的
//   实测（Set 后官方 Get 读回一致、跨对象隔离成立）同样适用于本族。
//   → 诚实终态 = W + DoD#5 台账理由（状态一致性必须到达官方；壳 T = 零功能增益
//   且模糊台账 —— PM 2026-12-08 决策）。
//   → PoolingForward 读描述符状态**问官方 getter**（cudnnGetPoolingNdDescriptor，
//     ResolveAs 解析到改名副本）—— 状态的唯一真相源是官方（与三件套是 T 还是 W 无关）。
//
// ── PoolingForward 的准入面（证据锚点：SA-0102 官方行为探针）────────────────────
//
//   官方文档公式：y = alpha * pool(x) + beta * y（alpha/beta 是 **const float***
//   —— 探针实证；blend 参考差 3.8e-6）。准入只放 alpha==1.0f && beta==0.0f
//   （观测形状就是这么发的；SA-0097 同款纪律），其余转发。
//
//   四种 mode 全部自研（内核 pooling_nd_kernel.cu，探针逐一对过）：
//     * MAX(0) / MAX_DETERMINISTIC(3)：窗口最大值（精确；探针 cmp=0.0）；
//       两者数值语义相同（探针实测逐值一致）；padding 不参与；
//       NaN：NOT_PROPAGATE 忽略 / PROPAGATE 传播（探针实证）；
//     * AVG_COUNT_INCLUDE_PADDING(1)：Σ(在界内)/Π(window)（≤ 9e-8）；
//     * AVG_COUNT_EXCLUDE_PADDING(2)：Σ(在界内)/count(在界内)（≤ 9e-8）。
//
//   维度取舍（任务书 §二 允许「实现观测维 + 报告写明限制」）：
//     空间维数 nd ∈ [1, 5] 自研（观测 = 2D；3D 探针实证可行且逐位一致）；
//     nd > 5 → 转发（内核定长展开上限，reason=shape）。
//
//   dtype：只放 FLOAT（pooling 观测 dtype = float32；coverage.csv）。
//   形状：x/y 连续 NCH...D；yDesc 必须等于池化输出公式算出的形状（不符 → 转发，
//   官方自己报错）。
//
//   错误路径（探针实测）：NULL handle / poolingDesc / x → 2000（不崩溃）→
//   这些路径**可以**进测试（产物 vs 官方 rc 相等）。
//
// ── 句柄方案（红线 D；与 SA-0090 一致）─────────────────────────────────────────
//
//   cudnnCreate 仍转发官方 → handle 是官方不透明形态。本文件不解引用它：
//   流问官方 cudnnGetStream（三态判据，cudnn_conv_stream.h）。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）─────────────────────────────────
//
// tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
// src/libcudart/** 下的强定义，据此跳过为这些符号生成弱桩：
//   * 真正的定义**必须能被「行首完整定义形态」的正则认出**（定义写在一行里）；
//   * 块注释里独占一行的完整签名会被误判 → 本文件只用 // 行注释，
//     且不在注释里写出完整形态的签名。
//   ⚠️ 词边界：cudnnSetPoolingNdDescriptor 与 cudnnSetPooling2dDescriptor 是
//   两个独立符号（后者不在本批，保留弱桩）—— grep 核对时用词边界（SA-0090 坑 #4）。

#include <cudnn.h>

#include <cstdint>
#include <mutex>
#include <string>

#include "forward/forward_dispatch.h"
#include "kernels/im2col_launcher.h"  // 只用其中的 SynchronizeStream（兜底同步）
#include "kernels/pooling_nd_launcher.h"
#include "libcudart/cudnn/cudnn_conv_stream.h"
#include "libcudart/cudnn/cudnn_observed_ops_admit_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 官方公开 getter（**只读**，不解引用官方不透明结构体 —— §7.2 红线）──────────
using GetStreamFn = decltype(&::cudnnGetStream);
using GetPoolingNdDescriptorFn = decltype(&::cudnnGetPoolingNdDescriptor);
using GetTensorNdDescriptorFn = decltype(&::cudnnGetTensorNdDescriptor);

GetStreamFn ResolveGetStream() {
  return opencuda::forward::ResolveAs<GetStreamFn>("cudnnGetStream", "cudnn");
}

GetPoolingNdDescriptorFn ResolveGetPoolingNdDescriptor() {
  return opencuda::forward::ResolveAs<GetPoolingNdDescriptorFn>(
      "cudnnGetPoolingNdDescriptor", "cudnn");
}

GetTensorNdDescriptorFn ResolveGetTensorNdDescriptor() {
  return opencuda::forward::ResolveAs<GetTensorNdDescriptorFn>(
      "cudnnGetTensorNdDescriptor", "cudnn");
}

// ── 准入计数（SA-0092/0095/0097 同款形态；纯观测，零行为变化）──────────────────
struct PoolingFwdAdmitStats {
  std::mutex mutex;
  unsigned long long reject[opencuda::cudnn::kPoolFwdRejectReasonCount] = {};
  unsigned long long local = 0;
  unsigned long long done = 0;
  unsigned long long forwarded = 0;
  unsigned long long fail = 0;
  std::string summary;
};

PoolingFwdAdmitStats& PoolingFwdAdmitStatsRef() {
  static PoolingFwdAdmitStats* stats = new PoolingFwdAdmitStats();
  return *stats;
}

void RebuildPoolingFwdSummaryLocked(PoolingFwdAdmitStats* stats) {
  std::string out;
  for (int reason = 0; reason < opencuda::cudnn::kPoolFwdRejectReasonCount;
       ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += opencuda::cudnn::PoolingFwdRejectReasonName(reason);
    out += '=';
    out += std::to_string(stats->reject[reason]);
  }
  out += ";local=";
  out += std::to_string(stats->local);
  out += ";done=";
  out += std::to_string(stats->done);
  out += ";forwarded=";
  out += std::to_string(stats->forwarded);
  out += ";fail=";
  out += std::to_string(stats->fail);
  stats->summary = std::move(out);
}

void NotePoolingFwdReject(int reason) {
  if (reason < 0 || reason >= opencuda::cudnn::kPoolFwdRejectReasonCount) {
    return;
  }
  try {
    PoolingFwdAdmitStats& stats = PoolingFwdAdmitStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildPoolingFwdSummaryLocked(&stats);
  } catch (...) {
  }
}

void NotePoolingFwdAdmitLocal() {
  try {
    PoolingFwdAdmitStats& stats = PoolingFwdAdmitStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    RebuildPoolingFwdSummaryLocked(&stats);
  } catch (...) {
  }
}

void NotePoolingFwdDone() {
  try {
    PoolingFwdAdmitStats& stats = PoolingFwdAdmitStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.done;
    RebuildPoolingFwdSummaryLocked(&stats);
  } catch (...) {
  }
}

void NotePoolingFwdForwarded() {
  try {
    PoolingFwdAdmitStats& stats = PoolingFwdAdmitStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.forwarded;
    RebuildPoolingFwdSummaryLocked(&stats);
  } catch (...) {
  }
}

void NotePoolingFwdFail() {
  try {
    PoolingFwdAdmitStats& stats = PoolingFwdAdmitStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.fail;
    RebuildPoolingFwdSummaryLocked(&stats);
  } catch (...) {
  }
}

// ── 描述符快照 ────────────────────────────────────────────────────────────────

struct PoolSnapshot {
  int mode = -1;
  int nan_opt = -1;
  int nb_dims = -1;  // 空间维数（官方返回的实际值，可能 > 5 → 拒绝）
  int window[opencuda::kernels::kPoolMaxSpatialDims] = {};
  int padding[opencuda::kernels::kPoolMaxSpatialDims] = {};
  int stride[opencuda::kernels::kPoolMaxSpatialDims] = {};
};

struct TensorSnapshot {
  int data_type = -1;
  int nb_dims = -1;
  int dims[2 + opencuda::kernels::kPoolMaxSpatialDims] = {};
  int strides[2 + opencuda::kernels::kPoolMaxSpatialDims] = {};
};

// 读 pooling 描述符。nbDimsRequested = kPoolMaxSpatialDims（5）：
// 官方把实际 nbDims 写回 *nb_dims（可能 > 5），数组只收前 5 个 → 不越界；
// nb_dims > 5 由调用方拒绝（转发）。
bool ReadPoolSnapshot(GetPoolingNdDescriptorFn getter,
                      const cudnnPoolingDescriptor_t desc, PoolSnapshot* out) {
  if (getter == nullptr || desc == nullptr) {
    return false;
  }
  cudnnPoolingMode_t mode = CUDNN_POOLING_MAX;
  cudnnNanPropagation_t nan_opt = CUDNN_NOT_PROPAGATE_NAN;
  int nb = -1;
  int window[opencuda::kernels::kPoolMaxSpatialDims] = {};
  int padding[opencuda::kernels::kPoolMaxSpatialDims] = {};
  int stride[opencuda::kernels::kPoolMaxSpatialDims] = {};
  const cudnnStatus_t rc = getter(
      desc, opencuda::kernels::kPoolMaxSpatialDims, &mode, &nan_opt, &nb,
      window, padding, stride);
  if (rc != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->mode = static_cast<int>(mode);
  out->nan_opt = static_cast<int>(nan_opt);
  out->nb_dims = nb;
  for (int i = 0; i < opencuda::kernels::kPoolMaxSpatialDims; ++i) {
    out->window[i] = window[i];
    out->padding[i] = padding[i];
    out->stride[i] = stride[i];
  }
  return true;
}

// 读张量描述符（最多 7 维 = 5 空间 + N + C；实际维度更多 → 官方写回实际
// nb_dims，数组只收前 7 个 → 不越界；nb_dims > 7 由调用方拒绝）。
bool ReadTensorSnapshot(GetTensorNdDescriptorFn getter,
                        const cudnnTensorDescriptor_t desc, TensorSnapshot* out) {
  if (getter == nullptr || desc == nullptr) {
    return false;
  }
  constexpr int kMaxDims = 2 + opencuda::kernels::kPoolMaxSpatialDims;
  cudnnDataType_t type = CUDNN_DATA_FLOAT;
  int nb = -1;
  int dims[kMaxDims] = {};
  int strides[kMaxDims] = {};
  const cudnnStatus_t rc = getter(desc, kMaxDims, &type, &nb, dims, strides);
  if (rc != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->data_type = static_cast<int>(type);
  out->nb_dims = nb;
  for (int i = 0; i < kMaxDims; ++i) {
    out->dims[i] = dims[i];
    out->strides[i] = strides[i];
  }
  return true;
}

// 连续布局核对（nd_total 维）：从最后一维起逐维累乘，strides[d] 必须等于
// Π_{e>d} dims[e]（最后一维 = 1）。
bool IsContiguous(const TensorSnapshot& s, int nd_total) {
  int acc = 1;
  for (int d = nd_total - 1; d >= 0; --d) {
    if (s.strides[d] != acc) {
      return false;
    }
    acc *= s.dims[d];
  }
  return true;
}

// ── 准入判断 + 组装本地问题（首个拒绝即计数 —— 短路语义与判定一致）──────────────
bool TryBuildLocalPoolingForward(
    cudnnHandle_t handle, const cudnnPoolingDescriptor_t pooling_desc,
    const void* alpha, const cudnnTensorDescriptor_t x_desc, const void* x,
    const void* beta, const cudnnTensorDescriptor_t y_desc, void* y,
    opencuda::kernels::PoolingNdProblem* problem) {
  using opencuda::cudnn::kPoolFwdRejectNullHandle;
  using opencuda::cudnn::kPoolFwdRejectNullPointer;
  using opencuda::cudnn::kPoolFwdRejectAlphaBeta;
  using opencuda::cudnn::kPoolFwdRejectDescGetter;
  using opencuda::cudnn::kPoolFwdRejectMode;
  using opencuda::cudnn::kPoolFwdRejectNanOpt;
  using opencuda::cudnn::kPoolFwdRejectDataType;
  using opencuda::cudnn::kPoolFwdRejectShape;
  using opencuda::cudnn::kPoolFwdRejectDimTooLarge;
  constexpr int kMaxSpatial = opencuda::kernels::kPoolMaxSpatialDims;

  // ① handle 非空：NULL handle 官方回 2000（实测，不崩溃）→ 交给官方。
  if (handle == nullptr) {
    NotePoolingFwdReject(kPoolFwdRejectNullHandle);
    return false;
  }
  // ② 指针非空：NULL poolingDesc/x/y 官方回 2000（实测）→ 交给官方。
  if (pooling_desc == nullptr || x_desc == nullptr || y_desc == nullptr ||
      x == nullptr || y == nullptr || alpha == nullptr || beta == nullptr) {
    NotePoolingFwdReject(kPoolFwdRejectNullPointer);
    return false;
  }
  // ③ alpha==1.0 && beta==0.0（**float*** —— 探针实证；非 1/0 → 转发）。
  const float alpha_val = *static_cast<const float*>(alpha);
  const float beta_val = *static_cast<const float*>(beta);
  if (alpha_val != 1.0f || beta_val != 0.0f) {
    NotePoolingFwdReject(kPoolFwdRejectAlphaBeta);
    return false;
  }
  // ④ 描述符状态：问官方 getter（读不到不猜）。
  PoolSnapshot pool;
  if (!ReadPoolSnapshot(ResolveGetPoolingNdDescriptor(), pooling_desc, &pool)) {
    NotePoolingFwdReject(kPoolFwdRejectDescGetter);
    return false;
  }
  // ⑤ mode / nan_opt 在准入档内。
  if (pool.mode != CUDNN_POOLING_MAX && pool.mode != CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING &&
      pool.mode != CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING &&
      pool.mode != CUDNN_POOLING_MAX_DETERMINISTIC) {
    NotePoolingFwdReject(kPoolFwdRejectMode);
    return false;
  }
  if (pool.nan_opt != CUDNN_NOT_PROPAGATE_NAN && pool.nan_opt != CUDNN_PROPAGATE_NAN) {
    NotePoolingFwdReject(kPoolFwdRejectNanOpt);
    return false;
  }
  // ⑥ 空间维数 ∈ [1, 5]（内核定长展开上限；观测 = 2D，3D 已探针验证）。
  const int nd = pool.nb_dims;
  if (nd < 1 || nd > kMaxSpatial) {
    NotePoolingFwdReject(kPoolFwdRejectShape);
    return false;
  }
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot xs;
  TensorSnapshot ys;
  if (!ReadTensorSnapshot(getter, x_desc, &xs) ||
      !ReadTensorSnapshot(getter, y_desc, &ys)) {
    NotePoolingFwdReject(kPoolFwdRejectDescGetter);
    return false;
  }
  // ⑦ dtype：x/y 全 FLOAT（pooling 观测 dtype = float32）。
  if (xs.data_type != CUDNN_DATA_FLOAT || ys.data_type != CUDNN_DATA_FLOAT) {
    NotePoolingFwdReject(kPoolFwdRejectDataType);
    return false;
  }
  // ⑧ 形状：张量维度 = nd + 2；连续；各维 > 0；window/stride > 0、pad >= 0。
  const int nd_total = nd + 2;
  if (xs.nb_dims != nd_total || ys.nb_dims != nd_total) {
    NotePoolingFwdReject(kPoolFwdRejectShape);
    return false;
  }
  if (xs.dims[0] <= 0 || xs.dims[1] <= 0 || !IsContiguous(xs, nd_total) ||
      !IsContiguous(ys, nd_total)) {
    NotePoolingFwdReject(kPoolFwdRejectShape);
    return false;
  }
  for (int d = 0; d < nd; ++d) {
    if (xs.dims[2 + d] <= 0 || pool.window[d] <= 0 || pool.stride[d] <= 0 ||
        pool.padding[d] < 0) {
      NotePoolingFwdReject(kPoolFwdRejectShape);
      return false;
    }
  }
  // ⑨ yDesc 必须等于池化输出公式算出的形状（不符 → 转发，官方自己报错）。
  long long total = static_cast<long long>(xs.dims[0]) * xs.dims[1];
  for (int d = 0; d < nd; ++d) {
    const long long out_dim =
        (static_cast<long long>(xs.dims[2 + d]) + 2 * pool.padding[d] -
         pool.window[d]) / pool.stride[d] + 1;
    if (out_dim <= 0 || ys.dims[2 + d] != out_dim) {
      NotePoolingFwdReject(kPoolFwdRejectShape);
      return false;
    }
    total *= out_dim;
  }
  // ⑩ 尺寸上限（内核参数是 int32/long long；grid_x 是 unsigned int）。
  constexpr int64_t kMaxDimension = 2147483647;
  if (total > kMaxDimension) {
    NotePoolingFwdReject(kPoolFwdRejectDimTooLarge);
    return false;
  }

  // ── 组装 ───────────────────────────────────────────────────────────────────
  problem->x = static_cast<const float*>(x);
  problem->y = static_cast<float*>(y);
  problem->n_count = xs.dims[0];
  problem->c_count = xs.dims[1];
  problem->nd = nd;
  for (int d = 0; d < nd_total; ++d) {
    problem->x_dims[d] = xs.dims[d];
  }
  for (int d = 0; d < nd; ++d) {
    problem->window[d] = pool.window[d];
    problem->padding[d] = pool.padding[d];
    problem->stride[d] = pool.stride[d];
  }
  problem->mode = pool.mode;
  problem->nan_opt = pool.nan_opt;
  return true;
}

}  // namespace

// ── 描述符三件套（Create/Destroy/SetPoolingDescriptor）：**不在本文件** ──────────
//
// 2026-12-08 PM 决策（SA-0102 §9 决策点 = 选项 2，doctrine d_d「壳不爬」严格执行）：
// 三件套维持 **W（生成器弱桩）**，不做纯转发强壳。理由（PM 决策原文摘要）：
//   1. doctrine 不因批次已开工而弯曲（为已建批次开口子 = doctrine erosion）；
//   2. 壳 = 零功能增益（行为与 W 桩逐字节相同）；诚实的 T 账本不含壳；
//   3. SA-0104 已把 cudnn 句柄/描述符所有权钉死为「永不接管」→ 三件套的诚实终态 =
//      W + DoD#5 台账理由（官方不透明对象 + 状态一致性必须到达官方）；
//   4. 壳 T 反而模糊这个台账。
// 技术事实不变（本文件 PoolingForward 的读路径依赖它们）：描述符状态住在官方
// 不透明对象（cudnnPoolingDescriptor_t = struct cudnnPoolingStruct*），Create/Destroy
// 是对象生命周期、Set 写的状态必须到达官方 —— W 桩转发官方，语义完全一致；
// PoolingForward 经官方 getter（cudnnGetPoolingNdDescriptor）读状态，唯一真相源不变。

// 执行一次 Nd pooling 前向（准入 → 自研内核；其余转发放行）。
//
// 分派顺序与 cudnn_bn_inference.cc 同款：准入（首个拒绝即计数）→ 问官方要流
// （三态判据）→ 启动自研内核 → 成功本地打点；失败/无上下文 → 归因 + 转发。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudnnStatus_t cudnnPoolingForward(cudnnHandle_t handle, const cudnnPoolingDescriptor_t poolingDesc, const void *alpha, const cudnnTensorDescriptor_t xDesc, const void *x, const void *beta, const cudnnTensorDescriptor_t yDesc, void *y) {
  opencuda::kernels::PoolingNdProblem problem;
  if (TryBuildLocalPoolingForward(handle, poolingDesc, alpha, xDesc, x, beta,
                                  yDesc, y, &problem)) {
    NotePoolingFwdAdmitLocal();
    // ── 流（三态判据；判据本身在 cudnn_conv_stream.h，纯函数、可单测）──────
    void* stream = nullptr;
    bool need_sync = false;
    cudaStream_t official_stream = nullptr;
    GetStreamFn get_stream = ResolveGetStream();
    const bool getter_ok =
        (get_stream != nullptr) &&
        (get_stream(handle, &official_stream) == CUDNN_STATUS_SUCCESS);
    const opencuda::cudnn::StreamChoice choice =
        opencuda::cudnn::DecideStream(getter_ok,
                                      reinterpret_cast<void*>(official_stream));
    stream = choice.stream;
    need_sync = choice.need_sync;

    const int rc = opencuda::kernels::LaunchPoolingNd(problem, stream);
    if (rc == 0) {
      if (need_sync) {
        const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
        if (sync_rc != 0) {
          // 同步失败：内核已入队但结果可读性没保证 → 记 fail 并转发
          // （官方重算一遍 —— 同输入同输出，幂等）。
          NotePoolingFwdFail();
          NotePoolingFwdForwarded();
          return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnPoolingForward, handle,
                                          poolingDesc, alpha, xDesc, x, beta,
                                          yDesc, y);
        }
      }
      // 本地路径要手动打点（转发层即探针，§6.2）。
      opencuda::forward::RecordCall("cudnn", "cudnnPoolingForward",
                                    /*forwarded=*/false);
      NotePoolingFwdDone();
      return CUDNN_STATUS_SUCCESS;
    }
    if (rc != opencuda::kernels::kPoolingNdNoContext) {
      NotePoolingFwdFail();
    } else {
      NotePoolingFwdReject(opencuda::cudnn::kPoolFwdRejectLaunchNoContext);
    }
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  NotePoolingFwdForwarded();
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnPoolingForward, handle,
                                  poolingDesc, alpha, xDesc, x, beta, yDesc, y);
}

// ── 对外观测钩子（SA-0092/0095/0097 同款；opencuda_cudnn_* → 承载清单的
//    hook_patterns 已覆盖；零行为变化）──────────────────────────────────────────

extern "C" unsigned long long opencuda_cudnn_pool_forward_local_count(void) {
  PoolingFwdAdmitStats& stats = PoolingFwdAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.done;
}

extern "C" unsigned long long opencuda_cudnn_pool_forward_forward_count(void) {
  PoolingFwdAdmitStats& stats = PoolingFwdAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.forwarded;
}

extern "C" unsigned long long opencuda_cudnn_pool_forward_fail_count(void) {
  PoolingFwdAdmitStats& stats = PoolingFwdAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.fail;
}

extern "C" unsigned long long opencuda_cudnn_pool_forward_admit_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cudnn::kPoolFwdRejectReasonCount) {
    return 0;
  }
  PoolingFwdAdmitStats& stats = PoolingFwdAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}

extern "C" unsigned long long opencuda_cudnn_pool_forward_admit_local_count(void) {
  PoolingFwdAdmitStats& stats = PoolingFwdAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}

extern "C" const char* opencuda_cudnn_pool_forward_admit_reject_summary(void) {
  PoolingFwdAdmitStats& stats = PoolingFwdAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}

extern "C" void opencuda_cudnn_pool_forward_admit_reset_stats(void) {
  PoolingFwdAdmitStats& stats = PoolingFwdAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cudnn::kPoolFwdRejectReasonCount;
       ++reason) {
    stats.reject[reason] = 0;
  }
  stats.local = 0;
  stats.done = 0;
  stats.forwarded = 0;
  stats.fail = 0;
  stats.summary.clear();
}