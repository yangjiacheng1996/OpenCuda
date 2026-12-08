// OpenCuda · cuDNN · 「自己算 BatchNormalization 推理」的强定义
//
// 任务：T-cudnn-observed-ops · SA-0102（cudnn 观测面算子批 W→T 爬坡第一批）
//
// ── 本文件负责的符号 ──────────────────────────────────────────────────────────
//
//   cudnnBatchNormalizationForwardInference   observed 53 次（= ResNet-50 全部
//                                             53 层 BN；coverage.csv P1）
//
// 这是本批**最大单点缺口**：ResNet-50 推理的每一个 BN 层都走它。
//
// ── 设计：准入 → 自研 elementwise 内核；其余一律转发 ────────────────────────────
//
//   与 SA-0095/0097（cublas 准入批）同一纪律：
//   1. **准入面**（TryBuildLocalBnInference）只放行「官方行为已实测 + 自研内核
//      已数值验证」的组合；每个拒绝点记一个 reason 计数（首个拒绝即计数）；
//   2. 准入通过 → 问官方要流（cudnn_conv_stream.h 的三态判据，**不解引用**
//      官方的不透明 handle —— §7.2 红线）→ 启动自研内核（fp32 elementwise）；
//   3. 其余一切（含准入通过但启动器报「无上下文」）→ **转发放行**，官方自己
//      面对（错误码原样透传，§5.3「不要伪造成功」）。
//
// ── 语义 grounding（官方公开头 cudnn_ops_v9.h + SA-0102 行为探针实测）──────────
//
//   文档公式：y[i] = bnScale[k]*(x[i]-estimatedMean[k])/sqrt(epsilon+
//   estimatedVariance[k]) + bnBias[k]，k 按 mode 索引：
//     * SPATIAL(1)      ：stats [1,C,1,1] → k = c；
//     * PER_ACTIVATION(0)：stats [1,C,H,W] → k = c*H*W + h*W + w（对 N 广播）。
//
//   探针实测（~/sa0102/probe/，SA-0102 交付说明 §3 有全表）：
//     * alpha/beta 是 **const float***（不是 double —— double 缓冲的低 32 位
//       被官方读成 0 → 输出全零，实证）；完整语义
//       y = alpha*(norm + bias) + beta*y_old（blend_v2 参考差 5.1e-6 实证）；
//     * 准入只放 alpha==1.0f && beta==0.0f（观测形状 PyTorch 就是这么发的；
//       非 1/0 → 转发，SA-0097 同款纪律）；
//     * **只支持 FLOAT**：全 HALF 描述符 → 2000；half-x + float-stats → 2000
//       （官方 legacy API 自己拒绝 → 转发，行为一致；fp16 BN 在 cuDNN 9 走
//       graph API，不在本批观测面）；
//     * SPATIAL_PERSISTENT(2)：值与 SPATIAL 相同（探针实证）但官方注记
//       「值域限制」且非观测面 → 转发；
//     * 错误路径：NULL handle / xDesc / statsDesc → **段错误**（官方行为；
//       我们转发 → 行为一致；该路径严禁进任何测试，§9.2.1 第 3 条）；
//       NULL x / y / alpha → 2000（不崩溃）。
//
// ── 句柄方案（红线 D；与 SA-0090 一致）─────────────────────────────────────────
//
//   cudnnCreate 仍转发官方 → handle 是**官方不透明形态**。本文件不解引用它：
//   * 流：问官方公开 getter cudnnGetStream（ResolveAs 解析到改名副本，
//     三态判据见 cudnn_conv_stream.h —— 与 S 线 conv 自算同一套）；
//   * 描述符状态：问官方公开 getter cudnnGetTensorNdDescriptor（状态住在
//     官方对象里，SA-0090 §2.1 的实测论证同样适用）。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）─────────────────────────────────
//
// tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
// src/libcudart/** 下的强定义，据此跳过为这些符号生成弱桩：
//   * 真正的定义**必须能被「行首完整定义形态」的正则认出**（定义写在一行里）；
//   * 块注释里独占一行的完整签名会被误判 → 本文件只用 // 行注释，
//     且不在注释里写出完整形态的签名。

#include <cudnn.h>

#include <cstdint>
#include <mutex>
#include <string>

#include "forward/forward_dispatch.h"
#include "kernels/bn_inference_launcher.h"
#include "kernels/im2col_launcher.h"  // 只用其中的 SynchronizeStream（兜底同步）
#include "libcudart/cudnn/cudnn_conv_stream.h"
#include "libcudart/cudnn/cudnn_observed_ops_admit_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

// ── 官方公开 getter（**只读**，不解引用官方不透明结构体 —— §7.2 红线）──────────
//
// ⚠️ 走转发层解析（ResolveAs → 改名副本的绝对路径 dlopen），而不是直接调
//    我们自己的弱桩 —— 后者会多记一次调用计数，污染 coverage（SA-0029 同款）。
using GetStreamFn = decltype(&::cudnnGetStream);
using GetTensorNdDescriptorFn = decltype(&::cudnnGetTensorNdDescriptor);

GetStreamFn ResolveGetStream() {
  return opencuda::forward::ResolveAs<GetStreamFn>("cudnnGetStream", "cudnn");
}

GetTensorNdDescriptorFn ResolveGetTensorNdDescriptor() {
  return opencuda::forward::ResolveAs<GetTensorNdDescriptorFn>(
      "cudnnGetTensorNdDescriptor", "cudnn");
}

// ── 准入计数（SA-0092/0095/0097 同款形态；纯观测，零行为变化）──────────────────
//
// 堆上单例 + 互斥量（避免静态析构顺序问题；多线程框架下不撕裂计数）。
// 摘要字符串每次计数后重建。
struct BnInferAdmitStats {
  std::mutex mutex;
  unsigned long long reject[opencuda::cudnn::kBNInferRejectReasonCount] = {};
  unsigned long long local = 0;   // 准入通过、进入本地启动路径的次数
  unsigned long long done = 0;    // 本地路径**成功完成**的次数（RecordCall false）
  unsigned long long forwarded = 0;  // 转发放行的次数（准入拒绝或启动失败）
  unsigned long long fail = 0;    // 本地启动/同步失败（随后仍转发）的次数
  std::string summary;            // 「name=count;...;local=N」一行摘要（缓存）
};

BnInferAdmitStats& BnInferAdmitStatsRef() {
  static BnInferAdmitStats* stats = new BnInferAdmitStats();
  return *stats;
}

void RebuildBnInferSummaryLocked(BnInferAdmitStats* stats) {
  std::string out;
  for (int reason = 0; reason < opencuda::cudnn::kBNInferRejectReasonCount;
       ++reason) {
    if (reason > 0) {
      out += ';';
    }
    out += opencuda::cudnn::BnInferRejectReasonName(reason);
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

// 记一次准入拒绝（reason 越界则丢弃 —— 防御，正常路径不会越界）。
// 任何异常都不许影响 cudnnBatchNormalizationForwardInference 的行为。
void NoteBnInferReject(int reason) {
  if (reason < 0 || reason >= opencuda::cudnn::kBNInferRejectReasonCount) {
    return;
  }
  try {
    BnInferAdmitStats& stats = BnInferAdmitStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.reject[reason];
    RebuildBnInferSummaryLocked(&stats);
  } catch (...) {
  }
}

void NoteBnInferAdmitLocal() {
  try {
    BnInferAdmitStats& stats = BnInferAdmitStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.local;
    RebuildBnInferSummaryLocked(&stats);
  } catch (...) {
  }
}

void NoteBnInferDone() {
  try {
    BnInferAdmitStats& stats = BnInferAdmitStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.done;
    RebuildBnInferSummaryLocked(&stats);
  } catch (...) {
  }
}

void NoteBnInferForwarded() {
  try {
    BnInferAdmitStats& stats = BnInferAdmitStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.forwarded;
    RebuildBnInferSummaryLocked(&stats);
  } catch (...) {
  }
}

void NoteBnInferFail() {
  try {
    BnInferAdmitStats& stats = BnInferAdmitStatsRef();
    std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.fail;
    RebuildBnInferSummaryLocked(&stats);
  } catch (...) {
  }
}

// ── 描述符快照（从官方 getter 读出的状态；读不到就不猜）────────────────────────

struct TensorSnapshot {
  int data_type = -1;
  int nb_dims = -1;
  int dims[4] = {0, 0, 0, 0};
  int strides[4] = {0, 0, 0, 0};
};

// 用官方 getter 读一个张量描述符。成功 → true（快照填入）。
// ⚠️ 只请求 4 维：legacy BN 推理的观测形状全是 4D；描述符维度更多 →
//    官方 getter 会告诉我们实际 nbDims（> 4）→ 形状判据拒绝 → 转发。
bool ReadTensorSnapshot(GetTensorNdDescriptorFn getter,
                        const cudnnTensorDescriptor_t desc, TensorSnapshot* out) {
  if (getter == nullptr || desc == nullptr) {
    return false;
  }
  cudnnDataType_t type = CUDNN_DATA_FLOAT;
  int nb = -1;
  int dims[4] = {0, 0, 0, 0};
  int strides[4] = {0, 0, 0, 0};
  const cudnnStatus_t rc =
      getter(desc, 4, &type, &nb, dims, strides);
  if (rc != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->data_type = static_cast<int>(type);
  out->nb_dims = nb;
  for (int i = 0; i < 4; ++i) {
    out->dims[i] = dims[i];
    out->strides[i] = strides[i];
  }
  return true;
}

// 连续 NCHW 步长核对：strides == [C*H*W, H*W, W, 1]。
bool IsContiguousNchw(const TensorSnapshot& s) {
  return s.strides[0] == s.dims[1] * s.dims[2] * s.dims[3] &&
         s.strides[1] == s.dims[2] * s.dims[3] &&
         s.strides[2] == s.dims[3] && s.strides[3] == 1;
}

// ── 准入判断 + 组装本地问题（首个拒绝即计数 —— 短路语义与判定一致）──────────────
bool TryBuildLocalBnInference(
    cudnnHandle_t handle, cudnnBatchNormMode_t mode, const void* alpha,
    const void* beta, const cudnnTensorDescriptor_t x_desc, const void* x,
    const cudnnTensorDescriptor_t y_desc, void* y,
    const cudnnTensorDescriptor_t stats_desc, const void* bn_scale,
    const void* bn_bias, const void* estimated_mean,
    const void* estimated_variance, double epsilon,
    opencuda::kernels::BnInferenceProblem* problem) {
  using opencuda::cudnn::kBNInferRejectMode;
  using opencuda::cudnn::kBNInferRejectAlphaBeta;
  using opencuda::cudnn::kBNInferRejectDescGetter;
  using opencuda::cudnn::kBNInferRejectDataType;
  using opencuda::cudnn::kBNInferRejectShape;
  using opencuda::cudnn::kBNInferRejectEpsilon;
  using opencuda::cudnn::kBNInferRejectDimTooLarge;
  using opencuda::cudnn::kBNInferRejectNullHandle;
  using opencuda::cudnn::kBNInferRejectNullPointer;

  // ① handle 非空：NULL handle 官方**段错误**（实测）→ 交给官方（我们转发后
  //    行为一致）。绝不自己解引用。
  if (handle == nullptr) {
    NoteBnInferReject(kBNInferRejectNullHandle);
    return false;
  }
  // ② mode ∈ {SPATIAL(1), PER_ACTIVATION(0)}：SPATIAL_PERSISTENT(2) 值同
  //    SPATIAL 但官方注记「值域限制」且非观测面 → 转发。
  if (mode != CUDNN_BATCHNORM_SPATIAL &&
      mode != CUDNN_BATCHNORM_PER_ACTIVATION) {
    NoteBnInferReject(kBNInferRejectMode);
    return false;
  }
  // ③ 指针非空：NULL x/y/alpha 官方回 2000（实测）；NULL handle 之外的
  //    NULL 一律交给官方（官方自己面对；段错误路径也在此列 —— 行为一致）。
  if (alpha == nullptr || beta == nullptr || x_desc == nullptr || y_desc == nullptr ||
      stats_desc == nullptr || x == nullptr || y == nullptr ||
      bn_scale == nullptr || bn_bias == nullptr || estimated_mean == nullptr ||
      estimated_variance == nullptr) {
    NoteBnInferReject(kBNInferRejectNullPointer);
    return false;
  }
  // ④ alpha==1.0 && beta==0.0（**float*** —— 探针实证：double 缓冲的低 32 位
  //    被官方读成 0。非 1/0 → 转发，SA-0097 同款纪律）。
  const float alpha_val = *static_cast<const float*>(alpha);
  const float beta_val = *static_cast<const float*>(beta);
  if (alpha_val != 1.0f || beta_val != 0.0f) {
    NoteBnInferReject(kBNInferRejectAlphaBeta);
    return false;
  }
  // ⑤ 描述符状态：问官方 getter（状态住在官方不透明对象 —— 读不到不猜）。
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot xs;
  TensorSnapshot ys;
  TensorSnapshot ss;
  if (!ReadTensorSnapshot(getter, x_desc, &xs) ||
      !ReadTensorSnapshot(getter, y_desc, &ys) ||
      !ReadTensorSnapshot(getter, stats_desc, &ss)) {
    NoteBnInferReject(kBNInferRejectDescGetter);
    return false;
  }
  // ⑥ dtype：x/y/stats 全 FLOAT（官方 legacy API 拒绝 HALF —— 实测 2000；
  //    我们转发，行为一致）。
  if (xs.data_type != CUDNN_DATA_FLOAT || ys.data_type != CUDNN_DATA_FLOAT ||
      ss.data_type != CUDNN_DATA_FLOAT) {
    NoteBnInferReject(kBNInferRejectDataType);
    return false;
  }
  // ⑦ 形状：x/y 都是 4D 连续 NCHW 且同形；stats 按 mode 核对形状。
  const bool per_activation = (mode == CUDNN_BATCHNORM_PER_ACTIVATION);
  if (xs.nb_dims != 4 || ys.nb_dims != 4 || ss.nb_dims != 4 ||
      xs.dims[0] <= 0 || xs.dims[1] <= 0 || xs.dims[2] <= 0 || xs.dims[3] <= 0 ||
      !IsContiguousNchw(xs) || !IsContiguousNchw(ys)) {
    NoteBnInferReject(kBNInferRejectShape);
    return false;
  }
  if (ys.dims[0] != xs.dims[0] || ys.dims[1] != xs.dims[1] ||
      ys.dims[2] != xs.dims[2] || ys.dims[3] != xs.dims[3] ||
      ys.strides[0] != xs.strides[0] || ys.strides[1] != xs.strides[1] ||
      ys.strides[2] != xs.strides[2] || ys.strides[3] != xs.strides[3]) {
    NoteBnInferReject(kBNInferRejectShape);
    return false;
  }
  if (per_activation) {
    // stats [1,C,H,W] 连续（对 N 广播）。
    if (ss.dims[0] != 1 || ss.dims[1] != xs.dims[1] || ss.dims[2] != xs.dims[2] ||
        ss.dims[3] != xs.dims[3] || ss.strides[0] != xs.dims[1] * xs.dims[2] *
                                                       xs.dims[3] ||
        ss.strides[1] != xs.dims[2] * xs.dims[3] || ss.strides[2] != xs.dims[3] ||
        ss.strides[3] != 1) {
      NoteBnInferReject(kBNInferRejectShape);
      return false;
    }
  } else {
    // stats [1,C,1,1] 连续。
    if (ss.dims[0] != 1 || ss.dims[1] != xs.dims[1] || ss.dims[2] != 1 ||
        ss.dims[3] != 1 || ss.strides[0] != xs.dims[1] || ss.strides[1] != 1 ||
        ss.strides[2] != 1 || ss.strides[3] != 1) {
      NoteBnInferReject(kBNInferRejectShape);
      return false;
    }
  }
  // ⑧ epsilon ≥ 0（官方下界 CUDNN_BN_MIN_EPSILON = 0.0，公开头）。
  if (epsilon < 0.0) {
    NoteBnInferReject(kBNInferRejectEpsilon);
    return false;
  }
  // ⑨ 尺寸上限：单维与总元素数都在 int32 内（内核参数是 int32/long long；
  //    grid_x 是 unsigned int —— 总元素数超界就不启动）。
  constexpr int64_t kMaxDimension = 2147483647;
  if (static_cast<int64_t>(xs.dims[0]) > kMaxDimension ||
      static_cast<int64_t>(xs.dims[1]) > kMaxDimension ||
      static_cast<int64_t>(xs.dims[2]) > kMaxDimension ||
      static_cast<int64_t>(xs.dims[3]) > kMaxDimension) {
    NoteBnInferReject(kBNInferRejectDimTooLarge);
    return false;
  }
  const int64_t total = static_cast<int64_t>(xs.dims[0]) * xs.dims[1] *
                        xs.dims[2] * xs.dims[3];
  if (total > kMaxDimension) {
    NoteBnInferReject(kBNInferRejectDimTooLarge);
    return false;
  }

  // ── 组装 ───────────────────────────────────────────────────────────────────
  problem->x = static_cast<const float*>(x);
  problem->y = static_cast<float*>(y);
  problem->scale = static_cast<const float*>(bn_scale);
  problem->bias = static_cast<const float*>(bn_bias);
  problem->mean = static_cast<const float*>(estimated_mean);
  problem->var = static_cast<const float*>(estimated_variance);
  problem->n_count = xs.dims[0];
  problem->c_count = xs.dims[1];
  problem->h_size = xs.dims[2];
  problem->w_size = xs.dims[3];
  problem->per_activation = per_activation ? 1 : 0;
  problem->epsilon = static_cast<float>(epsilon);
  return true;
}

}  // namespace

// 执行一次 BN 推理（准入 → 自研 elementwise；其余转发放行）。
//
// 分派顺序：
//   1. 准入判断（handle/mode/指针/alpha·beta/描述符 getter/dtype/形状/epsilon/
//      尺寸）→ 不满足就转发（每个拒绝点记对应 reason 计数）；
//   2. 满足 → 问官方要流（三态判据）→ 启动自研内核；
//   3. 启动成功 → 本地打点（RecordCall false）+ SUCCESS；
//      启动失败/无上下文 → 记归因 + **仍转发**（官方自己面对，错误码透传）。
//
// ⚠️ 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudnnStatus_t cudnnBatchNormalizationForwardInference(cudnnHandle_t handle, cudnnBatchNormMode_t mode, const void *alpha, const void *beta, const cudnnTensorDescriptor_t xDesc, const void *x, const cudnnTensorDescriptor_t yDesc, void *y, const cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc, const void *bnScale, const void *bnBias, const void *estimatedMean, const void *estimatedVariance, double epsilon) {
  opencuda::kernels::BnInferenceProblem problem;
  if (TryBuildLocalBnInference(handle, mode, alpha, beta, xDesc, x, yDesc, y,
                               bnScaleBiasMeanVarDesc, bnScale, bnBias,
                               estimatedMean, estimatedVariance, epsilon,
                               &problem)) {
    NoteBnInferAdmitLocal();
    // ── 流（三态判据；判据本身在 cudnn_conv_stream.h，纯函数、可单测）──────
    //
    //   * SUCCESS + 非空流 → 用该流，**不**同步（handle 绑定了具体流）
    //   * SUCCESS + nullptr → 用默认流，**不**同步（handle 绑的是 legacy 默认流）
    //   * 解析不到 / 出错   → 用默认流 + **返回前同步**（真兜底）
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

    const int rc = opencuda::kernels::LaunchBnInference(problem, stream);
    if (rc == 0) {
      // ── 兜底路径必须同步（只有「拿不到官方流」那种才同步；正常路径不同步
      //    —— 官方也是异步的，同步会打断流水线，SA-0029 同款）───────────────
      if (need_sync) {
        const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
        if (sync_rc != 0) {
          // 同步失败：内核已入队但结果可读性没保证 → 记 fail 并转发
          // （官方重算一遍 —— 同输入同输出，幂等）。
          NoteBnInferFail();
          NoteBnInferForwarded();
          return OPENCUDA_FORWARD_LIBRARY(
              "cudnn", cudnnBatchNormalizationForwardInference, handle, mode,
              alpha, beta, xDesc, x, yDesc, y, bnScaleBiasMeanVarDesc, bnScale,
              bnBias, estimatedMean, estimatedVariance, epsilon);
        }
      }
      // 本地路径要手动打点（转发层即探针，§6.2）。
      opencuda::forward::RecordCall("cudnn",
                                    "cudnnBatchNormalizationForwardInference",
                                    /*forwarded=*/false);
      NoteBnInferDone();
      return CUDNN_STATUS_SUCCESS;
    }
    if (rc != opencuda::kernels::kBNInferNoContext) {
      // 驱动错误绝不吞掉：记 fail 后**转发**（官方自己面对，错误码透传）。
      NoteBnInferFail();
    } else {
      // 没有当前上下文 → 记归因（不是准入拒绝，但同为静默分支）。
      NoteBnInferReject(opencuda::cudnn::kBNInferRejectLaunchNoContext);
    }
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  NoteBnInferForwarded();
  return OPENCUDA_FORWARD_LIBRARY(
      "cudnn", cudnnBatchNormalizationForwardInference, handle, mode, alpha,
      beta, xDesc, x, yDesc, y, bnScaleBiasMeanVarDesc, bnScale, bnBias,
      estimatedMean, estimatedVariance, epsilon);
}

// ── 对外观测钩子（SA-0092/0095/0097 同款；opencuda_cudnn_* → 承载清单的
//    hook_patterns 已覆盖；零行为变化：只读计数，绝不影响准入判定、转发行为
//    与返回值）──────────────────────────────────────────────────────────────────

// 本地路径成功完成的累计次数（= RecordCall false 的次数）。
extern "C" unsigned long long opencuda_cudnn_bn_infer_local_count(void) {
  BnInferAdmitStats& stats = BnInferAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.done;
}

// 转发放行的累计次数（准入拒绝 / 启动失败 / 无上下文 —— 都落到官方）。
extern "C" unsigned long long opencuda_cudnn_bn_infer_forward_count(void) {
  BnInferAdmitStats& stats = BnInferAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.forwarded;
}

// 本地启动/同步失败的累计次数（随后仍转发；归因用）。
extern "C" unsigned long long opencuda_cudnn_bn_infer_fail_count(void) {
  BnInferAdmitStats& stats = BnInferAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.fail;
}

// 某个准入拒绝原因的累计次数。reason 取 cudnn_observed_ops_admit_stats.h 的
// 枚举值；越界（负数或 >= kBNInferRejectReasonCount）返回 0。
extern "C" unsigned long long opencuda_cudnn_bn_infer_admit_reject_count(int reason) {
  if (reason < 0 || reason >= opencuda::cudnn::kBNInferRejectReasonCount) {
    return 0;
  }
  BnInferAdmitStats& stats = BnInferAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.reject[reason];
}

// 准入通过（进入本地启动路径）的累计次数 —— 拒绝计数的分母。
extern "C" unsigned long long opencuda_cudnn_bn_infer_admit_local_count(void) {
  BnInferAdmitStats& stats = BnInferAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.local;
}

// 一行摘要（「name=count;...;local=N;done=N;forwarded=N;fail=N」）。
// 返回内部缓冲的指针：调用方不得保存，也不得跨线程使用（下一次计数会覆盖它）。
extern "C" const char* opencuda_cudnn_bn_infer_admit_reject_summary(void) {
  BnInferAdmitStats& stats = BnInferAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  return stats.summary.c_str();
}

// 清空全部计数与摘要（单测/差分每个用例开始前调用，保证互不干扰）。
extern "C" void opencuda_cudnn_bn_infer_admit_reset_stats(void) {
  BnInferAdmitStats& stats = BnInferAdmitStatsRef();
  std::lock_guard<std::mutex> lock(stats.mutex);
  for (int reason = 0; reason < opencuda::cudnn::kBNInferRejectReasonCount;
       ++reason) {
    stats.reject[reason] = 0;
  }
  stats.local = 0;
  stats.done = 0;
  stats.forwarded = 0;
  stats.fail = 0;
  stats.summary.clear();
}