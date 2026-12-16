// OpenCuda · cuDNN · 「自己算 TransformTensor / TransformTensorEx」的强定义
//（SA-0140 批 B2）
//
// 任务：T-cudnn-v1-b2-transform · SA-0140
//
// ── 本文件负责的符号（2 个）────────────────────────────────────────────────────
//
//   cudnnTransformTensor   —— 准入到自研 elementwise 内核（y = α·x + β·y）
//   cudnnTransformTensorEx —— 准入到 elementwise（destFormat=NCHW）或
//                             NCHW→NHWC 布局转换内核（destFormat=NHWC, rank-4）
//
// ── desc 状态读取（hybrid 正常面；任务书三形态之二）────────────────────────────
//
//   TensorTransformDescriptor 是 policy（官方持有状态）—— 本文件**经官方
//   getter** cudnnGetTensorTransformDescriptor 读 destFormat / pad / fold /
//   direction（ResolveAs → 改名副本；不解引用不透明结构、不接管 Create/Destroy
//   生命周期）—— SA-0138 ResolveAs 模式 = hybrid 正常面（非 EP）。读不到不猜
//   → 转发。tensor desc 同样经 cudnnGetTensorNdDescriptor 读。
//
// ── 语义 grounding（官方公开头 cudnn_ops.h + SA-0140 值级探针实测，证据链
//    ~/sa0140/probe_out/*.out + docs/reports/surface/SA-0140.md）──────────────
//
//   cudnnTransformTensor：y = α·x + β·y（头文件语义）；FLOAT/DOUBLE/HALF/
//   BFLOAT16 逐位/紧容差实证（HALF/BF16 = float 计算后舍出 = 官方）；
//   α/β 类型规则：DOUBLE 张量 → double*，其余 → float*（复核 B1 规则：
//   FLOAT 张量给 double 缓冲 → 官方读低 32 位；DOUBLE 张量 α=double(1/3) →
//   double 规则实证）；NaN/Inf 原样传播（HALF 探针）。
//   接受域：x/y 同形且**都连续**（elementwise 内核按线性下标=内存偏移寻址；
//   同 strides 非连续官方正确（探针 tss）但逻辑下标 ≠ 内存偏移 → 不准入转发；
//   **步长不同**时官方行为分裂：NHWC→NCHW 正确但 y 侧 strided 写 0
//   （gap8 实证异常）→ 不准入，转发）；rank 2..8（rank-1 官方 Set 即拒）；
//   INT8 官方 rc=0 但舍入 = round-half-even 且饱和未钉死 → 转发；UINT8/INT32
//   → 官方 3000；x==y in-place 官方可用但**不准入**（转发）；混合 dtype
//   （FLOAT→DOUBLE 官方 rc=0 但 α 类型规则未钉死）→ 转发。
//   NULL 七参全 2000（无段错误 —— 与 im2col 不同，逐函数探针）。
//
//   cudnnTransformTensorEx：dest = α·transform(src) + β·dest；transDesc 承载
//   fold/pad/destFormat。**getter 归一化**：fold 只保留前 2 维（位置 2,3 恒 0
//   —— 第 3 轮探针）；**Ex 对 dest 几何 == src 几何的输入忽略 fold**（空间
//   fold {1,1,2,1}/{1,1,1,2}、N-fold {2,1,1,1}、C-fold {1,2,1,1}、全 0 ——
//   第 4 轮探针全 identity，mismatch=0）。准入 = 恒等面：pad 全 0 + fold 回读
//   全 ∈ {0,1} + destFormat ∈ {NCHW（rank 2..8）, NHWC（仅 rank 4）} + src
//   连续 + dest 几何 = src 几何且步长 = destFormat 打包。**fold>1 / pad≠0 /
//   dest≠src 几何 → 转发**（官方行为复杂：fold_c2 的 dest [2,18,4,2] 非恒等
//   映射未完全钉死；getter 读不全空间 fold —— 钉不死就转发，任务书 EP 出口）。
//   identity 面实证：dtype FLOAT/DOUBLE/HALF/BF16、rank 2..8、direction
//   FOLD/UNFOLD、α=2/β=0.5、未 Set transDesc（fold 全 0 → identity）、
//   NCHW（拷贝）/NHWC（布局转换，fold1_nhwc 解码实证）。
//   NULL 六参全 2000（无段错误）。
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
using opencuda::kernels::B2TransformElemProblem;
using opencuda::kernels::B2TransformNhwcProblem;

// ── TensorTransformDescriptor 的官方 getter（hybrid 读取面）──────────────────

using GetTensorTransformDescriptorFn =
    decltype(&::cudnnGetTensorTransformDescriptor);

inline GetTensorTransformDescriptorFn ResolveGetTensorTransformDescriptor() {
  return opencuda::forward::ResolveAs<GetTensorTransformDescriptorFn>(
      "cudnnGetTensorTransformDescriptor", "cudnn");
}

struct TransDescState {
  int dest_format = -1;
  int direction = -1;
  int32_t pad_before[8] = {};
  int32_t pad_after[8] = {};
  uint32_t fold[8] = {};
};

bool ReadTransDesc(const cudnnTensorTransformDescriptor_t desc,
                   int rank, TransDescState* out) {
  GetTensorTransformDescriptorFn getter = ResolveGetTensorTransformDescriptor();
  if (getter == nullptr || desc == nullptr) {
    return false;
  }
  cudnnTensorFormat_t format = CUDNN_TENSOR_NCHW;
  int32_t pad_before[8] = {};
  int32_t pad_after[8] = {};
  uint32_t fold[8] = {};
  cudnnFoldingDirection_t direction = CUDNN_TRANSFORM_FOLD;
  if (getter(desc, 8, &format, pad_before, pad_after, fold,
             &direction) != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->dest_format = static_cast<int>(format);
  out->direction = static_cast<int>(direction);
  for (int i = 0; i < 8; ++i) {
    out->pad_before[i] = pad_before[i];
    out->pad_after[i] = pad_after[i];
    out->fold[i] = fold[i];
  }
  (void)rank;
  return true;
}

// ── 共用：标量读取 + dtype/rank 准入片段 ──────────────────────────────────────
// 返回 true 且 *total 填好；拒绝已记计数。
// ⚠️ x 必须**连续**：elementwise 内核按「线性下标 = 内存偏移」寻址 ——
// 非连续（哪怕探针 tss 实证官方对同 strides 非连续正确）的逻辑下标 ≠ 内存
// 偏移 → 不准入 → 转发（行为与官方一致）。
// ys_contiguous：transform 要求 y 也连续（同形 + 连续 ⇒ 同步长）；Ex 的 dest
// 可以是 NHWC 打包（非连续，步长已单独核对）→ 传 false。
bool CommonTransformGates(const TensorSnapshot& xs, const TensorSnapshot& ys,
                          bool ys_contiguous, const void* alpha,
                          const void* beta, long long* total, int sym,
                          double* alpha_val, double* beta_val) {
  auto reject = [sym](int reason) {
    B2NoteReject(sym, reason);
    return false;
  };
  // rank 2..8（rank-1 官方 Set 即拒；防御）。
  if (xs.nb_dims < 2 || xs.nb_dims > 8) {
    return reject(kRejectRank);
  }
  if (!SameShape(xs, ys)) {
    return reject(kRejectShape);
  }
  if (!IsContiguous(xs) || (ys_contiguous && !IsContiguous(ys))) {
    return reject(kRejectNonContiguous);
  }
  // dtype：x/y 同 dtype ∈ 浮点四件套。
  if (!IsAdmittedFloatDtype(xs.data_type) ||
      xs.data_type != ys.data_type) {
    return reject(kRejectDataType);
  }
  if (!TensorTotal(xs, total) || *total <= 0) {
    return reject(kRejectShape);
  }
  // α/β 按 dtype 规则读（DOUBLE → double*，其余 → float*）。
  if (!ReadScalarAsDouble(alpha, xs.data_type, alpha_val) ||
      !ReadScalarAsDouble(beta, xs.data_type, beta_val)) {
    return reject(kRejectAlphaBeta);
  }
  return true;
}

// 填 B2TransformElemProblem 的 α/β 双份（内核按 dtype 选用）。
void FillScalars(B2TransformElemProblem* problem, double alpha, double beta) {
  problem->alpha_f = static_cast<float>(alpha);
  problem->alpha_d = alpha;
  problem->beta_f = static_cast<float>(beta);
  problem->beta_d = beta;
}

bool LaunchElemAndReport(const B2TransformElemProblem* problem, int sym,
                         const char* record_name, cudnnHandle_t handle) {
  const auto choice = ResolveStreamChoice(handle);
  const int rc = opencuda::kernels::LaunchB2TransformElem(*problem,
                                                          choice.stream);
  if (rc == opencuda::kernels::kB2NoContext) {
    B2NoteReject(sym, kRejectLaunchNoContext);
    return false;
  }
  if (rc != 0) {
    B2NoteFail(sym);
    return false;
  }
  if (choice.need_sync) {
    const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
    if (sync_rc != 0) {
      B2NoteFail(sym);
      return false;
    }
  }
  opencuda::forward::RecordCall("cudnn", record_name, /*forwarded=*/false);
  B2NoteLocal(sym);
  return true;
}

// ── cudnnTransformTensor 准入 ────────────────────────────────────────────────
bool TryBuildLocalTransform(cudnnHandle_t handle, const void* alpha,
                            const cudnnTensorDescriptor_t x_desc, const void* x,
                            const void* beta,
                            const cudnnTensorDescriptor_t y_desc, void* y,
                            B2TransformElemProblem* problem) {
  const int sym = kSymTransformTensor;
  auto reject = [sym](int reason) {
    B2NoteReject(sym, reason);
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
  long long total = 0;
  double alpha_val = 0.0, beta_val = 0.0;
  // x/y 都连续（同形 + 连续 ⇒ 同步长）。
  if (!CommonTransformGates(xs, ys, /*ys_contiguous=*/true, alpha, beta,
                            &total, sym, &alpha_val, &beta_val)) {
    return false;
  }
  if (x == y) {  // in-place 未钉死 → 转发。
    return reject(kRejectAliasing);
  }
  problem->x = x;
  problem->y = y;
  problem->dtype = xs.data_type;
  problem->total = total;
  FillScalars(problem, alpha_val, beta_val);
  return true;
}

// ── cudnnTransformTensorEx 准入 ──────────────────────────────────────────────
//
// 两种产物：elem（destFormat=NCHW）或 nhwc（destFormat=NHWC, rank-4）。
// 调用方按 *is_nhwc 选择结构。
struct ExLocalPlan {
  bool is_nhwc = false;
  B2TransformElemProblem elem;
  B2TransformNhwcProblem nhwc;
};

bool TryBuildLocalTransformEx(
    cudnnHandle_t handle, const cudnnTensorTransformDescriptor_t trans_desc,
    const void* alpha, const cudnnTensorDescriptor_t src_desc,
    const void* src, const void* beta, const cudnnTensorDescriptor_t dest_desc,
    void* dest, ExLocalPlan* plan) {
  const int sym = kSymTransformTensorEx;
  auto reject = [sym](int reason) {
    B2NoteReject(sym, reason);
    return false;
  };
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  if (trans_desc == nullptr || alpha == nullptr || beta == nullptr ||
      src_desc == nullptr || dest_desc == nullptr || src == nullptr ||
      dest == nullptr) {
    return reject(kRejectNullPointer);
  }
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot xs, ys;
  if (!ReadTensorSnapshot(getter, src_desc, &xs) ||
      !ReadTensorSnapshot(getter, dest_desc, &ys)) {
    return reject(kRejectDescGetter);
  }
  // transDesc 读取（hybrid）+ 恒等面判据。
  TransDescState state;
  if (!ReadTransDesc(trans_desc, xs.nb_dims, &state)) {
    return reject(kRejectDescGetter);
  }
  if (xs.nb_dims < 2 || xs.nb_dims > 8) {
    return reject(kRejectRank);
  }
  const int rank = xs.nb_dims;
  for (int d = 0; d < rank; ++d) {
    if (state.pad_before[d] != 0 || state.pad_after[d] != 0) {
      return reject(kRejectTransDesc);  // pad ≠ 0 → 转发。
    }
    if (state.fold[d] != 0 && state.fold[d] != 1) {
      return reject(kRejectTransDesc);  // fold > 1 → 转发。
    }
  }
  // destFormat 准入集。
  const bool nchw =
      state.dest_format == static_cast<int>(CUDNN_TENSOR_NCHW);
  const bool nhwc =
      state.dest_format == static_cast<int>(CUDNN_TENSOR_NHWC);
  if (!nchw && !nhwc) {
    return reject(kRejectEnumValue);
  }
  if (nhwc && rank != 4) {
    return reject(kRejectRank);  // NHWC 打包只钉死 rank-4。
  }
  // src 连续（NCHW 打包）。
  if (!IsContiguous(xs)) {
    return reject(kRejectNonContiguous);
  }
  // dest 几何 = src 几何 + 步长 = destFormat 打包。
  if (!SameShape(xs, ys)) {
    return reject(kRejectShape);
  }
  if (nhwc) {
    // rank-4 dims [N,C,H,W]：NHWC 打包步长 = {C·H·W, 1, W·C, C}
    //（探针 fold1_nhwc 的 dest strides [60,1,15,3] 实证）。
    const long long c = xs.dims[1];
    const long long h = xs.dims[2];
    const long long w = xs.dims[3];
    const long long expect[4] = {c * h * w, 1, w * c, c};
    for (int d = 0; d < 4; ++d) {
      if (static_cast<long long>(ys.strides[d]) != expect[d]) {
        return reject(kRejectShape);
      }
    }
  } else if (!IsContiguous(ys)) {
    // NCHW = 连续行主序。
    return reject(kRejectShape);
  }
  long long total = 0;
  double alpha_val = 0.0, beta_val = 0.0;
  // 注意：Ex 的 src 连续 + dest 步长 = destFormat 打包已单独核对 ——
  // dest 可以是 NHWC 打包（非连续），故 ys_contiguous=false。
  if (!CommonTransformGates(xs, ys, /*ys_contiguous=*/false, alpha, beta,
                            &total, sym, &alpha_val, &beta_val)) {
    return false;
  }
  if (src == dest) {  // in-place 未钉死 → 转发。
    return reject(kRejectAliasing);
  }
  plan->is_nhwc = nhwc;
  if (nhwc) {
    plan->nhwc.x = src;
    plan->nhwc.y = dest;
    plan->nhwc.dtype = xs.data_type;
    plan->nhwc.n_count = xs.dims[0];
    plan->nhwc.c_count = xs.dims[1];
    plan->nhwc.h_size = xs.dims[2];
    plan->nhwc.w_size = xs.dims[3];
    plan->nhwc.total = total;
    plan->nhwc.alpha_f = static_cast<float>(alpha_val);
    plan->nhwc.alpha_d = alpha_val;
    plan->nhwc.beta_f = static_cast<float>(beta_val);
    plan->nhwc.beta_d = beta_val;
  } else {
    plan->elem.x = src;
    plan->elem.y = dest;
    plan->elem.dtype = xs.data_type;
    plan->elem.total = total;
    FillScalars(&plan->elem, alpha_val, beta_val);
  }
  return true;
}

bool LaunchAndReportEx(cudnnHandle_t handle, const ExLocalPlan* plan) {
  const auto choice = ResolveStreamChoice(handle);
  const int rc = plan->is_nhwc
                     ? opencuda::kernels::LaunchB2TransformNhwc(plan->nhwc,
                                                                choice.stream)
                     : opencuda::kernels::LaunchB2TransformElem(plan->elem,
                                                                choice.stream);
  if (rc == opencuda::kernels::kB2NoContext) {
    B2NoteReject(kSymTransformTensorEx, kRejectLaunchNoContext);
    return false;
  }
  if (rc != 0) {
    B2NoteFail(kSymTransformTensorEx);
    return false;
  }
  if (choice.need_sync) {
    const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
    if (sync_rc != 0) {
      B2NoteFail(kSymTransformTensorEx);
      return false;
    }
  }
  opencuda::forward::RecordCall("cudnn", "cudnnTransformTensorEx",
                                /*forwarded=*/false);
  B2NoteLocal(kSymTransformTensorEx);
  return true;
}

}  // namespace

// ── cudnnTransformTensor ─────────────────────────────────────────────────────
extern "C" cudnnStatus_t cudnnTransformTensor(cudnnHandle_t handle, const void *alpha, const cudnnTensorDescriptor_t xDesc, const void *x, const void *beta, const cudnnTensorDescriptor_t yDesc, void *y) {
  B2TransformElemProblem problem;
  if (TryBuildLocalTransform(handle, alpha, xDesc, x, beta, yDesc, y,
                             &problem) &&
      LaunchElemAndReport(&problem, kSymTransformTensor,
                          "cudnnTransformTensor", handle)) {
    return CUDNN_STATUS_SUCCESS;
  }
  B2NoteForwarded(kSymTransformTensor);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnTransformTensor, handle, alpha,
                                  xDesc, x, beta, yDesc, y);
}

// ── cudnnTransformTensorEx ───────────────────────────────────────────────────
extern "C" cudnnStatus_t cudnnTransformTensorEx(cudnnHandle_t handle, const cudnnTensorTransformDescriptor_t transDesc, const void *alpha, const cudnnTensorDescriptor_t srcDesc, const void *srcData, const void *beta, const cudnnTensorDescriptor_t destDesc, void *destData) {
  ExLocalPlan plan;
  if (TryBuildLocalTransformEx(handle, transDesc, alpha, srcDesc, srcData,
                               beta, destDesc, destData, &plan) &&
      LaunchAndReportEx(handle, &plan)) {
    return CUDNN_STATUS_SUCCESS;
  }
  B2NoteForwarded(kSymTransformTensorEx);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnTransformTensorEx, handle,
                                  transDesc, alpha, srcDesc, srcData, beta,
                                  destDesc, destData);
}