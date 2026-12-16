// OpenCuda · cuDNN · 「自己算 Softmax 前向/反向」的强定义（SA-0139 批 B1）
//
// 任务：T-cudnn-v1-b1-smallops · SA-0139
//
// ── 本文件负责的符号（2 个）────────────────────────────────────────────────────
//
//   cudnnSoftmaxForward  —— 准入到自研 grouped-softmax 内核（FLOAT/DOUBLE）
//   cudnnSoftmaxBackward —— 准入到自研 grouped-softmax-grad 内核（FLOAT/DOUBLE）
//
// ── 设计：准入 → 自研内核；其余一律转发（与 SA-0102 bn_inference 同一纪律）───
//
//   1. **准入面**（TryBuildLocalSoftmaxForward/Backward）只放行「官方行为已探针
//      钉死 + 自研内核已数值验证」的组合；每个拒绝点记一个 reason 计数；
//   2. 准入通过 → 问官方要流（cudnn_conv_stream.h 三态判据）→ 启动自研内核；
//   3. 其余一切（含准入通过但启动器报「无上下文」）→ **转发放行**，官方自己
//      面对（错误码原样透传，§5.3「不要伪造成功」）。
//
//   ⚠️ 前向/反向**各一个准入函数**（签名与官方逐字对应）：前向 1 输入（x）+
//   1 输出（y）；反向 2 输入（y/dy）+ 1 输出（dx）—— 输入集不同，统一签名会
//   把 const void*（反向的 y/dy）塞进 void*（前向的 y）槽位 → 转换错误。
//
// ── 语义 grounding（官方公开头 cudnn_ops.h + SA-0139 值级探针实测，
//    证据链 ~/sa0139/probe_out/softmax_*.out + docs/reports/surface/SA-0139.md）─
//
//   **无 SoftmaxDescriptor**（任务书三形态之一）：softmax 用
//   cudnnSoftmaxAlgorithm_t / cudnnSoftmaxMode_t **枚举参数** + 张量描述符。
//
//   前向 y = α·softmax(x) + β·y_old（准入 α=1,β=0 → y = softmax(x)）：
//     FAST(0)    ：朴素 exp/Σexp（**不减 max** —— 大值溢出→NaN，探针实证）；
//     ACCURATE(1)：减 max；LOG(2)：(x−max) − log(Σexp(x−max))；
//     mode INSTANCE(0)：每 n 一组（C·H·W）；CHANNEL(1)：每 (n,空间位) 一组（C）；
//     dim0=N、dim1=C（任意 rank 3..5；rank-2 官方拒 → 不准入）；
//     dtype 只准入 FLOAT/DOUBLE（HALF/BF16 累加序在 half 精度下钉不死 → 转发；
//     INT8 官方 rc=0 但值垃圾/饱和 → 转发）；
//     非连续步长官方 2000 → 不准入；x/y 必须同形；in-place（x==y）未钉死 → 转发。
//
//   反向 dx = α·grad + β·dx_old（准入 α=1,β=0 → dx = grad）：
//     FAST/ACCURATE（y=概率 p）：grad = p·(dy − Σp·dy)；
//     LOG（y=log 概率）：grad = dy − exp(y)·Σdy；
//     （candA/candB 双解释对照探针钉死；FAST bwd ≡ ACCURATE bwd。）
//
//   容差：FLOAT vs double 参考 max_abs ~3e-10（4096 组）/ 5.5e-10（bwd）——
//   累加序差异在库级档（rtol=1e-5/atol=1e-5）内；不追求 bitwise（§7.3）。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）─────────────────────────────────
//
// tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
// src/libcudart/** 下的强定义：定义必须写在一行里；块注释里独占一行的完整签名
// 会被误判 → 本文件只用 // 行注释，且不在注释里写出完整形态的签名。

#include <cudnn.h>

#include <string>

#include "forward/forward_dispatch.h"
#include "kernels/b1_smallops_launcher.h"
#include "kernels/im2col_launcher.h"  // 只用其中的 SynchronizeStream（兜底同步）
#include "libcudart/cudnn/cudnn_b1_admit_stats.h"
#include "libcudart/cudnn/cudnn_b1_common.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

using namespace opencuda::cudnn::b1;

// 前向/反向共用：从快照算 N/C/HW/num_groups（dim0=N、dim1=C、其余维之积=HW）。
bool FillSoftmaxGeometry(const TensorSnapshot& xs, int mode,
                         opencuda::kernels::B1SoftmaxProblem* problem) {
  const int N = xs.dims[0];
  const int C = xs.dims[1];
  long long HW = 1;
  for (int d = 2; d < xs.nb_dims; ++d) {
    HW *= xs.dims[d];
  }
  const long long num_groups = (mode == 0) ? N : (long long)N * HW;
  if (N <= 0 || C <= 0 || HW <= 0 || num_groups <= 0) {
    return false;
  }
  problem->N = N;
  problem->C = C;
  problem->HW = HW;
  problem->num_groups = static_cast<int>(num_groups);
  return true;
}

// 共用枚举/ dtype / rank / 连续 / αβ 门（不含形状/别名 —— 逐方向不同）。
// 通过返回 true；拒绝已记计数并返回 false。
bool CommonSoftmaxGates(cudnnHandle_t handle, int algo, int mode,
                        const void* alpha, const void* beta,
                        const TensorSnapshot& xs, const TensorSnapshot& ys,
                        int sym) {
  auto reject = [sym](int reason) {
    B1NoteReject(sym, reason);
    return false;
  };
  // 枚举接受域（algo ∈ {0,1,2}；mode ∈ {0,1}；非法官方 2000 → 转发）。
  if (algo < 0 || algo > 2 || mode < 0 || mode > 1) {
    return reject(kRejectEnumValue);
  }
  // dtype：只准入 FLOAT/DOUBLE（累加面）。
  if (!IsAdmittedAccumDtype(xs.data_type) ||
      !IsAdmittedAccumDtype(ys.data_type)) {
    return reject(kRejectDataType);
  }
  // rank ∈ {3,4,5}。
  if (xs.nb_dims < 3 || xs.nb_dims > 5) {
    return reject(kRejectRank);
  }
  // 连续步长。
  if (!IsContiguous(xs) || !IsContiguous(ys)) {
    return reject(kRejectNonContiguous);
  }
  // α=1 ∧ β=0（逐 dtype 规则读 —— 与官方读同一位模式）。
  double alpha_val = 0, beta_val = 0;
  if (!ReadScalarAsDouble(alpha, xs.data_type, &alpha_val) ||
      !ReadScalarAsDouble(beta, xs.data_type, &beta_val)) {
    return reject(kRejectAlphaBeta);
  }
  if (alpha_val != 1.0 || beta_val != 0.0) {
    return reject(kRejectAlphaBeta);
  }
  return true;
}

// ── 前向准入 ─────────────────────────────────────────────────────────────────
bool TryBuildLocalSoftmaxForward(
    cudnnHandle_t handle, int algo, int mode, const void* alpha,
    const cudnnTensorDescriptor_t x_desc, const void* x, const void* beta,
    const cudnnTensorDescriptor_t y_desc, void* y,
    opencuda::kernels::B1SoftmaxProblem* problem) {
  const int sym = kSymSoftmaxForward;
  auto reject = [sym](int reason) {
    B1NoteReject(sym, reason);
    return false;
  };
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  if (alpha == nullptr || beta == nullptr || x_desc == nullptr ||
      y_desc == nullptr || x == nullptr || y == nullptr) {
    return reject(kRejectNullPointer);
  }
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot xs, ys;
  if (!ReadTensorSnapshot(getter, x_desc, &xs) ||
      !ReadTensorSnapshot(getter, y_desc, &ys)) {
    return reject(kRejectDescGetter);
  }
  if (!SameShape(xs, ys)) {
    return reject(kRejectShape);
  }
  if (!CommonSoftmaxGates(handle, algo, mode, alpha, beta, xs, ys, sym)) {
    return false;
  }
  if (x == y) {  // in-place 未钉死 → 转发。
    return reject(kRejectAliasing);
  }
  if (!FillSoftmaxGeometry(xs, mode, problem)) {
    return reject(kRejectShape);
  }
  problem->dtype = xs.data_type;
  problem->mode = mode;
  problem->algo = algo;
  problem->x = x;
  problem->out = y;
  return true;
}

// ── 反向准入 ─────────────────────────────────────────────────────────────────
bool TryBuildLocalSoftmaxBackward(
    cudnnHandle_t handle, int algo, int mode, const void* alpha,
    const cudnnTensorDescriptor_t y_desc, const void* y,
    const cudnnTensorDescriptor_t dy_desc, const void* dy, const void* beta,
    const cudnnTensorDescriptor_t dx_desc, void* dx,
    opencuda::kernels::B1SoftmaxProblem* problem) {
  const int sym = kSymSoftmaxBackward;
  auto reject = [sym](int reason) {
    B1NoteReject(sym, reason);
    return false;
  };
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  if (alpha == nullptr || beta == nullptr || y_desc == nullptr ||
      dy_desc == nullptr || dx_desc == nullptr || y == nullptr ||
      dy == nullptr || dx == nullptr) {
    return reject(kRejectNullPointer);
  }
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot ys, dys, dxs;
  if (!ReadTensorSnapshot(getter, y_desc, &ys) ||
      !ReadTensorSnapshot(getter, dy_desc, &dys) ||
      !ReadTensorSnapshot(getter, dx_desc, &dxs)) {
    return reject(kRejectDescGetter);
  }
  // y/dy/dx 同形。
  if (!SameShape(ys, dys) || !SameShape(ys, dxs)) {
    return reject(kRejectShape);
  }
  if (!CommonSoftmaxGates(handle, algo, mode, alpha, beta, ys, dys, sym)) {
    return false;
  }
  if (dx == y || dx == dy) {  // in-place 未钉死 → 转发。
    return reject(kRejectAliasing);
  }
  if (!FillSoftmaxGeometry(ys, mode, problem)) {
    return reject(kRejectShape);
  }
  problem->dtype = ys.data_type;
  problem->mode = mode;
  problem->algo = algo;
  problem->y = y;
  problem->dy = dy;
  problem->out = dx;
  return true;
}

// 启动 + 流处置 + 打点（前向/反向共用）。
// 返回 true = 本地成功完成（调用方直接返回 SUCCESS）；
// 返回 false = 必须转发（已记归因计数；调用方负责 NoteForwarded + 转发）。
bool LaunchAndReport(opencuda::kernels::B1SoftmaxProblem& problem,
                     bool backward, cudnnHandle_t handle,
                     const char* symbol_name, int sym) {
  const auto choice = ResolveStreamChoice(handle);
  const int rc = backward
                     ? opencuda::kernels::LaunchB1SoftmaxBackward(problem,
                                                                  choice.stream)
                     : opencuda::kernels::LaunchB1SoftmaxForward(problem,
                                                                 choice.stream);
  if (rc == opencuda::kernels::kSB1NoContext) {
    // 无上下文不是「失败」，是静默分支 —— 记归因后转发（与 bn_inference 同款）。
    B1NoteReject(sym, kRejectLaunchNoContext);
    return false;
  }
  if (rc != 0) {
    // 驱动错误绝不吞掉：记 fail 后转发（官方自己面对，错误码透传）。
    B1NoteFail(sym);
    return false;
  }
  if (choice.need_sync) {
    const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
    if (sync_rc != 0) {
      // 同步失败：内核已入队但结果可读性没保证 → 记 fail 并转发（官方重算，幂等）。
      B1NoteFail(sym);
      return false;
    }
  }
  opencuda::forward::RecordCall("cudnn", symbol_name, /*forwarded=*/false);
  B1NoteLocal(sym);
  return true;
}

}  // namespace

// ── cudnnSoftmaxForward ───────────────────────────────────────────────────────
// 签名写在一行里（gen_forwarders.py 的自动扫描要认出它是「已实现的强定义」）。
extern "C" cudnnStatus_t cudnnSoftmaxForward(cudnnHandle_t handle, cudnnSoftmaxAlgorithm_t algo, cudnnSoftmaxMode_t mode, const void *alpha, const cudnnTensorDescriptor_t xDesc, const void *x, const void *beta, const cudnnTensorDescriptor_t yDesc, void *y) {
  opencuda::kernels::B1SoftmaxProblem problem;
  if (TryBuildLocalSoftmaxForward(handle, static_cast<int>(algo),
                                  static_cast<int>(mode), alpha, xDesc, x,
                                  beta, yDesc, y, &problem) &&
      LaunchAndReport(problem, /*backward=*/false, handle,
                      "cudnnSoftmaxForward", kSymSoftmaxForward)) {
    return CUDNN_STATUS_SUCCESS;
  }
  // 转发放行（参数与返回值原样透传，§5.3「不要伪造成功」）。
  B1NoteForwarded(kSymSoftmaxForward);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnSoftmaxForward, handle, algo,
                                  mode, alpha, xDesc, x, beta, yDesc, y);
}

// ── cudnnSoftmaxBackward ──────────────────────────────────────────────────────
extern "C" cudnnStatus_t cudnnSoftmaxBackward(cudnnHandle_t handle, cudnnSoftmaxAlgorithm_t algo, cudnnSoftmaxMode_t mode, const void *alpha, const cudnnTensorDescriptor_t yDesc, const void *y, const cudnnTensorDescriptor_t dyDesc, const void *dy, const void *beta, const cudnnTensorDescriptor_t dxDesc, void *dx) {
  opencuda::kernels::B1SoftmaxProblem problem;
  if (TryBuildLocalSoftmaxBackward(handle, static_cast<int>(algo),
                                   static_cast<int>(mode), alpha, yDesc, y,
                                   dyDesc, dy, beta, dxDesc, dx, &problem) &&
      LaunchAndReport(problem, /*backward=*/true, handle,
                      "cudnnSoftmaxBackward", kSymSoftmaxBackward)) {
    return CUDNN_STATUS_SUCCESS;
  }
  B1NoteForwarded(kSymSoftmaxBackward);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnSoftmaxBackward, handle, algo,
                                  mode, alpha, yDesc, y, dyDesc, dy, beta,
                                  dxDesc, dx);
}
