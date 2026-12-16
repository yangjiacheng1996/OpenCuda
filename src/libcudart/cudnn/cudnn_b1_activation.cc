// OpenCuda · cuDNN · 「自己算 Activation 前向/反向」的强定义（SA-0139 批 B1）
//
// 任务：T-cudnn-v1-b1-smallops · SA-0139
//
// ── 本文件负责的符号（2 个）────────────────────────────────────────────────────
//
//   cudnnActivationForward  —— 准入到自研 elementwise 激活内核
//   cudnnActivationBackward —— 准入到自研 elementwise 激活导数内核
//
// ── desc 状态读取（hybrid 正常面；任务书三形态之二）────────────────────────────
//
//   activation 用 **ActivationDescriptor**（policy：官方持有状态）。本文件
//   **经官方 getter 读** mode / reluNanOpt / coef / swish_beta
//   （ResolveAs → 改名副本；不解引用不透明结构、不接管 Create/Destroy 生命周期）
//   —— SA-0138 ResolveAs 模式 = hybrid 正常面（非 EP）。读不到不猜 → 转发。
//
//   ⚠️ 前向/反向**各一个准入函数**（签名与官方逐字对应）：前向的 y 是输出
//   （void*），反向的 y 是输入（const void*，且反向内核只用 x/dy 不用 y 的值）
//   —— 统一签名会把 const void* 塞进 void* 槽位 → 转换错误。
//
// ── 语义 grounding（官方公开头 cudnn_ops.h + SA-0139 值级探针实测，
//    证据链 ~/sa0139/probe_out/activation.out + docs/reports/surface/SA-0139.md）─
//
//   y = α·f(x) + β·y_old（准入 α=1,β=0 → y = f(x)）；mode 承载于 desc：
//     SIGMOID(0) 1/(1+e^-x) · RELU(1) max(0,x) · TANH(2) · CLIPPED_RELU(3)
//       min(max(0,x),coef) · ELU(4) x≥0?x:coef(e^x−1) · SWISH(6) x·σ(βx)；
//     **IDENTITY(5) 官方 fwd/bwd 一律 2000（拒绝）→ 不准入**（Set 可建 mode=5
//     的 desc，但调用被拒 → 我们转发，行为一致）；
//     coef = Set 的第 4 参（CLIPPED 上界 / ELU 的 alpha）；swish_beta 独立
//     setter（默认 1.0）；nanOpt 仅作用 RELU/CLIPPED（NOT_PROPAGATE→nan 映射 0）；
//     backward dx = α·dy·f'(x) + β·dx：RELU/CLIPPED x=0 导数=0；CLIPPED x=coef
//     导数=1（上界含）；ELU x=0 导数=1（x≥0 支）—— 全探针钉死；
//     dtype 准入 FLOAT/DOUBLE/HALF/BFLOAT16（RELU/ADD 已逐位实证「float 计算后
//     舍入」= 官方；transcendental 走同一 float 计算假设 → 差分复核，见报告）；
//     INT8 官方 rc=0 但 transcendental 语义未钉死 → 转发；INT32 官方 3000 → 转发；
//     rank 3..5（rank-2 官方拒）；非连续官方 2000 → 不准入；x/y 同形；
//     in-place（x==y / dx 别名输入）未钉死 → 转发。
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

// 读 activation desc（经官方 getter；mode/nanopt/coef/swish_beta）。
struct ActDescState {
  int mode = -1;
  int nanopt = -1;
  double coef = 0.0;
  double swish_beta = 1.0;
};

bool ReadActDesc(const cudnnActivationDescriptor_t desc, ActDescState* out) {
  if (desc == nullptr) {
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
  // swish_beta 独立 getter（解析不到 → 默认 1.0；官方默认亦 1.0，探针实证）。
  out->swish_beta = 1.0;
  GetActivationDescriptorSwishBetaFn bg =
      ResolveGetActivationDescriptorSwishBeta();
  if (bg != nullptr) {
    double beta = 1.0;
    if (bg(desc, &beta) == CUDNN_STATUS_SUCCESS) {
      out->swish_beta = beta;
    }
  }
  return true;
}

// 共用门：act desc 读取 + mode 接受域 + dtype/rank/连续/αβ（基于主快照 xs）。
// 通过返回 true 且 *state 填好；拒绝已记计数并返回 false。
bool CommonActGates(const cudnnActivationDescriptor_t act_desc,
                    const void* alpha, const void* beta,
                    const TensorSnapshot& xs, const TensorSnapshot& ys,
                    ActDescState* state, int sym) {
  auto reject = [sym](int reason) {
    B1NoteReject(sym, reason);
    return false;
  };
  // 读 act desc（读不到不猜）。未 Set → mode=0（SIGMOID，coef 不用）→ 安全。
  if (!ReadActDesc(act_desc, state)) {
    return reject(kRejectDescGetter);
  }
  // mode 接受域：IDENTITY(5) 官方拒绝 → 转发；其余 0..4,6 准入。
  if (state->mode == 5 || state->mode < 0 || state->mode > 6) {
    return reject(kRejectEnumValue);
  }
  // dtype：FLOAT/DOUBLE/HALF/BFLOAT16。
  if (!IsAdmittedFloatDtype(xs.data_type) ||
      !IsAdmittedFloatDtype(ys.data_type)) {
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
  // α=1 ∧ β=0。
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
bool TryBuildLocalActivationForward(
    cudnnHandle_t handle, const cudnnActivationDescriptor_t act_desc,
    const void* alpha, const cudnnTensorDescriptor_t x_desc, const void* x,
    const void* beta, const cudnnTensorDescriptor_t y_desc, void* y,
    opencuda::kernels::B1ActFwdProblem* fwd) {
  const int sym = kSymActivationForward;
  auto reject = [sym](int reason) {
    B1NoteReject(sym, reason);
    return false;
  };
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // act_desc NULL 官方 2000（**不**段错误，与 optensor/reducetensor 不同）。
  if (act_desc == nullptr || alpha == nullptr || beta == nullptr ||
      x_desc == nullptr || y_desc == nullptr || x == nullptr || y == nullptr) {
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
  ActDescState state;
  if (!CommonActGates(act_desc, alpha, beta, xs, ys, &state, sym)) {
    return false;
  }
  if (x == y) {  // in-place 未钉死 → 转发。
    return reject(kRejectAliasing);
  }
  long long total = 0;
  if (!TensorTotal(xs, &total) || total <= 0) {
    return reject(kRejectShape);
  }
  fwd->x = x;
  fwd->y = y;
  fwd->dtype = xs.data_type;
  fwd->mode = state.mode;
  fwd->nanopt = state.nanopt;
  fwd->coef = state.coef;
  fwd->sbeta = state.swish_beta;
  fwd->total = total;
  return true;
}

// ── 反向准入 ─────────────────────────────────────────────────────────────────
bool TryBuildLocalActivationBackward(
    cudnnHandle_t handle, const cudnnActivationDescriptor_t act_desc,
    const void* alpha, const cudnnTensorDescriptor_t y_desc, const void* y,
    const cudnnTensorDescriptor_t dy_desc, const void* dy,
    const cudnnTensorDescriptor_t x_desc, const void* x, const void* beta,
    const cudnnTensorDescriptor_t dx_desc, void* dx,
    opencuda::kernels::B1ActBwdProblem* bwd) {
  const int sym = kSymActivationBackward;
  auto reject = [sym](int reason) {
    B1NoteReject(sym, reason);
    return false;
  };
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  if (act_desc == nullptr || alpha == nullptr || beta == nullptr ||
      y_desc == nullptr || dy_desc == nullptr || x_desc == nullptr ||
      dx_desc == nullptr || y == nullptr || dy == nullptr || x == nullptr ||
      dx == nullptr) {
    return reject(kRejectNullPointer);
  }
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot ys, dys, xs, dxs;
  if (!ReadTensorSnapshot(getter, y_desc, &ys) ||
      !ReadTensorSnapshot(getter, dy_desc, &dys) ||
      !ReadTensorSnapshot(getter, x_desc, &xs) ||
      !ReadTensorSnapshot(getter, dx_desc, &dxs)) {
    return reject(kRejectDescGetter);
  }
  // y/dy/x/dx 四 desc 同形（官方对畸形输入可能报错 → 全同形才自算）。
  if (!SameShape(ys, dys) || !SameShape(ys, xs) || !SameShape(ys, dxs)) {
    return reject(kRejectShape);
  }
  ActDescState state;
  // 主快照用 xs（反向内核以 x 算导数；四者同形同 dtype，任一可作 dtype/rank 判据）。
  if (!CommonActGates(act_desc, alpha, beta, xs, ys, &state, sym)) {
    return false;
  }
  if (dx == y || dx == dy || dx == x) {  // in-place 未钉死 → 转发。
    return reject(kRejectAliasing);
  }
  long long total = 0;
  if (!TensorTotal(xs, &total) || total <= 0) {
    return reject(kRejectShape);
  }
  bwd->dy = dy;
  bwd->x = x;
  bwd->dx = dx;
  bwd->dtype = xs.data_type;
  bwd->mode = state.mode;
  bwd->coef = state.coef;
  bwd->sbeta = state.swish_beta;
  bwd->total = total;
  return true;
}

bool LaunchAndReportAct(bool backward, cudnnHandle_t handle,
                        const opencuda::kernels::B1ActFwdProblem* fwd,
                        const opencuda::kernels::B1ActBwdProblem* bwd,
                        const char* symbol_name, int sym) {
  const auto choice = ResolveStreamChoice(handle);
  const int rc = backward
                     ? opencuda::kernels::LaunchB1ActivationBackward(*bwd,
                                                                     choice.stream)
                     : opencuda::kernels::LaunchB1ActivationForward(*fwd,
                                                                    choice.stream);
  if (rc == opencuda::kernels::kSB1NoContext) {
    B1NoteReject(sym, kRejectLaunchNoContext);
    return false;
  }
  if (rc != 0) {
    B1NoteFail(sym);
    return false;
  }
  if (choice.need_sync) {
    const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
    if (sync_rc != 0) {
      B1NoteFail(sym);
      return false;
    }
  }
  opencuda::forward::RecordCall("cudnn", symbol_name, /*forwarded=*/false);
  B1NoteLocal(sym);
  return true;
}

}  // namespace

// ── cudnnActivationForward ────────────────────────────────────────────────────
extern "C" cudnnStatus_t cudnnActivationForward(cudnnHandle_t handle, cudnnActivationDescriptor_t activationDesc, const void *alpha, const cudnnTensorDescriptor_t xDesc, const void *x, const void *beta, const cudnnTensorDescriptor_t yDesc, void *y) {
  opencuda::kernels::B1ActFwdProblem fwd;
  if (TryBuildLocalActivationForward(handle, activationDesc, alpha, xDesc, x,
                                     beta, yDesc, y, &fwd) &&
      LaunchAndReportAct(/*backward=*/false, handle, &fwd, nullptr,
                         "cudnnActivationForward", kSymActivationForward)) {
    return CUDNN_STATUS_SUCCESS;
  }
  B1NoteForwarded(kSymActivationForward);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnActivationForward, handle,
                                  activationDesc, alpha, xDesc, x, beta, yDesc,
                                  y);
}

// ── cudnnActivationBackward ───────────────────────────────────────────────────
extern "C" cudnnStatus_t cudnnActivationBackward(cudnnHandle_t handle, cudnnActivationDescriptor_t activationDesc, const void *alpha, const cudnnTensorDescriptor_t yDesc, const void *y, const cudnnTensorDescriptor_t dyDesc, const void *dy, const cudnnTensorDescriptor_t xDesc, const void *x, const void *beta, const cudnnTensorDescriptor_t dxDesc, void *dx) {
  opencuda::kernels::B1ActBwdProblem bwd;
  if (TryBuildLocalActivationBackward(handle, activationDesc, alpha, yDesc, y,
                                      dyDesc, dy, xDesc, x, beta, dxDesc, dx,
                                      &bwd) &&
      LaunchAndReportAct(/*backward=*/true, handle, nullptr, &bwd,
                         "cudnnActivationBackward", kSymActivationBackward)) {
    return CUDNN_STATUS_SUCCESS;
  }
  B1NoteForwarded(kSymActivationBackward);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnActivationBackward, handle,
                                  activationDesc, alpha, yDesc, y, dyDesc, dy,
                                  xDesc, x, beta, dxDesc, dx);
}
