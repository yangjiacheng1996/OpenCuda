// OpenCuda · cuDNN · 「自己算 OpTensor」的强定义（SA-0139 批 B1）
//
// 任务：T-cudnn-v1-b1-smallops · SA-0139
//
// ── 本文件负责的符号（1 个）────────────────────────────────────────────────────
//
//   cudnnOpTensor —— 准入到自研 elementwise 多 op 内核
//
// ── desc 状态读取（hybrid 正常面；任务书三形态之二）────────────────────────────
//
//   opTensor 用 **OpTensorDescriptor**（policy：官方持有状态）。本文件
//   **经官方 getter 读** op / compType / nanOpt（ResolveAs → 改名副本；不解
//   引用不透明结构、不接管 Create/Destroy）—— SA-0138 ResolveAs 模式。
//
// ── 语义 grounding（官方公开头 cudnn_ops.h + SA-0139 值级探针实测，
//    证据链 ~/sa0139/probe_out/optensor.out + docs/reports/surface/SA-0139.md）──
//
//   C = op(α1·A, α2·B) + β·C（准入 α1=α2=1, β=0 → C = op(A,B)）：
//     ADD(0) A+B · MUL(1) A·B · MIN(2) · MAX(3) · SQRT(4) sqrt(A)（B 忽略但
//     **须非空** —— NULL B/alpha2 官方 2000）· **NOT(5) = 1 − A**（探针钉死
//     —— 不是逻辑非！8 值图案实证）；
//     MIN/MAX nanOpt：NOT_PROPAGATE 单 nan 取另一操作数、双 nan→nan；
//     PROPAGATE 任一 nan→nan；ADD/SQRT/NOT 的 nan 自然传播（nanOpt 不改）；
//     **无广播**：A/B/C 必须同形同 rank（A=[1,3,1,1] vs C=[2,3,4,4] → 2000）；
//     dtype×compType 接受域（探针）：(FLOAT,FLOAT) (DOUBLE,DOUBLE)
//     (HALF,FLOAT) (BFLOAT16,FLOAT) → rc=0；(FLOAT,DOUBLE) (DOUBLE,FLOAT)
//     (HALF,HALF) → 3000；INT8+FLOAT rc=0 但 transcendental 未钉死 → 转发；
//     INT32 → 3000；A/B/C 混合 dtype → 2000；
//     rank 4..5（rank-3 官方 2000！）；非连续官方 2000 → 不准入；
//     in-place（C==A/B）未钉死 → 转发；
//     ⚠️ NULL desc 官方**段错误**（探针 exit 139）→ 我们不解引用、转发
//     （官方段错误，行为一致；该路径严禁进任何测试，§9.2.1 第 3 条）。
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

// (dtype, compType) 接受域（探针钉死）：仅这四组官方 rc=0。
bool OpCompTypeAdmitted(int dtype, int comp_type) {
  return (dtype == 0 && comp_type == 0)   // FLOAT / FLOAT
         || (dtype == 1 && comp_type == 1)  // DOUBLE / DOUBLE
         || (dtype == 2 && comp_type == 0)  // HALF / FLOAT
         || (dtype == 9 && comp_type == 0);  // BFLOAT16 / FLOAT
}

bool TryBuildLocalOpTensor(
    cudnnHandle_t handle, const cudnnOpTensorDescriptor_t op_desc,
    const void* alpha1, const cudnnTensorDescriptor_t a_desc, const void* A,
    const void* alpha2, const cudnnTensorDescriptor_t b_desc, const void* B,
    const void* beta, const cudnnTensorDescriptor_t c_desc, void* C,
    opencuda::kernels::B1OpTensorProblem* problem) {
  const int sym = kSymOpTensor;
  auto reject = [sym](int reason) {
    B1NoteReject(sym, reason);
    return false;
  };

  // ① handle 非空。
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② op_desc 非空（NULL 官方**段错误** → 不解引用、转发；行为一致）。
  if (op_desc == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③ 指针非空（含 B/bDesc/alpha2 —— 一元 op 也须非空，官方 2000）。
  if (alpha1 == nullptr || alpha2 == nullptr || beta == nullptr ||
      a_desc == nullptr || A == nullptr || b_desc == nullptr || B == nullptr ||
      c_desc == nullptr || C == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ④ 读 op desc（经官方 getter；读不到不猜）。未 Set 的 desc → op 垃圾值 →
  //    下面枚举检查拒 → 转发（官方 3000，一致）。
  GetOpTensorDescriptorFn getter = ResolveGetOpTensorDescriptor();
  if (getter == nullptr) {
    return reject(kRejectDescGetter);
  }
  cudnnOpTensorOp_t op = CUDNN_OP_TENSOR_ADD;
  cudnnDataType_t comp_type = CUDNN_DATA_FLOAT;
  cudnnNanPropagation_t nan_opt = CUDNN_NOT_PROPAGATE_NAN;
  if (getter(op_desc, &op, &comp_type, &nan_opt) != CUDNN_STATUS_SUCCESS) {
    return reject(kRejectDescGetter);
  }
  // ⑤ op 接受域 0..5（非法/垃圾 → 转发，官方 3000/2000）。
  const int op_v = static_cast<int>(op);
  if (op_v < 0 || op_v > 5) {
    return reject(kRejectEnumValue);
  }
  // ⑥ 张量 desc 快照（A/B/C）。
  GetTensorNdDescriptorFn tgetter = ResolveGetTensorNdDescriptor();
  TensorSnapshot as, bs, cs;
  if (!ReadTensorSnapshot(tgetter, a_desc, &as) ||
      !ReadTensorSnapshot(tgetter, b_desc, &bs) ||
      !ReadTensorSnapshot(tgetter, c_desc, &cs)) {
    return reject(kRejectDescGetter);
  }
  // ⑦ A/B/C 同 dtype（混合官方 2000）。
  if (as.data_type != bs.data_type || as.data_type != cs.data_type) {
    return reject(kRejectDataType);
  }
  // ⑧ dtype × compType 接受域。
  if (!OpCompTypeAdmitted(as.data_type, static_cast<int>(comp_type))) {
    return reject(kRejectDataType);
  }
  // ⑨ rank ∈ {4,5}（rank-3 官方 2000）。
  if (as.nb_dims < 4 || as.nb_dims > 5) {
    return reject(kRejectRank);
  }
  // ⑩ 连续步长。
  if (!IsContiguous(as) || !IsContiguous(bs) || !IsContiguous(cs)) {
    return reject(kRejectNonContiguous);
  }
  // ⑪ A/B/C 同形（**无广播**）。
  if (!SameShape(as, bs) || !SameShape(as, cs)) {
    return reject(kRejectShape);
  }
  // ⑫ 别名：C 不得别名 A/B（in-place 未钉死 → 转发）。
  if (C == A || C == B) {
    return reject(kRejectAliasing);
  }
  // ⑬ α1=1 ∧ α2=1 ∧ β=0（通用 α/β → 转发；内核只实现单位缩放）。
  double a1 = 0, a2 = 0, bt = 0;
  if (!ReadScalarAsDouble(alpha1, as.data_type, &a1) ||
      !ReadScalarAsDouble(alpha2, as.data_type, &a2) ||
      !ReadScalarAsDouble(beta, as.data_type, &bt)) {
    return reject(kRejectAlphaBeta);
  }
  if (a1 != 1.0 || a2 != 1.0 || bt != 0.0) {
    return reject(kRejectAlphaBeta);
  }

  // ── 组装 ───────────────────────────────────────────────────────────────────
  long long total = 0;
  if (!TensorTotal(as, &total) || total <= 0) {
    return reject(kRejectShape);
  }
  problem->A = A;
  problem->B = B;
  problem->C = C;
  problem->dtype = as.data_type;
  problem->op = op_v;
  problem->nanopt = static_cast<int>(nan_opt);
  problem->total = total;
  return true;
}

bool LaunchAndReportOp(const opencuda::kernels::B1OpTensorProblem& problem,
                       cudnnHandle_t handle) {
  const auto choice = ResolveStreamChoice(handle);
  const int rc = opencuda::kernels::LaunchB1OpTensor(problem, choice.stream);
  if (rc == opencuda::kernels::kSB1NoContext) {
    B1NoteReject(kSymOpTensor, kRejectLaunchNoContext);
    return false;
  }
  if (rc != 0) {
    B1NoteFail(kSymOpTensor);
    return false;
  }
  if (choice.need_sync) {
    const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
    if (sync_rc != 0) {
      B1NoteFail(kSymOpTensor);
      return false;
    }
  }
  opencuda::forward::RecordCall("cudnn", "cudnnOpTensor", /*forwarded=*/false);
  B1NoteLocal(kSymOpTensor);
  return true;
}

}  // namespace

// ── cudnnOpTensor ─────────────────────────────────────────────────────────────
extern "C" cudnnStatus_t cudnnOpTensor(cudnnHandle_t handle, const cudnnOpTensorDescriptor_t opTensorDesc, const void *alpha1, const cudnnTensorDescriptor_t aDesc, const void *A, const void *alpha2, const cudnnTensorDescriptor_t bDesc, const void *B, const void *beta, const cudnnTensorDescriptor_t cDesc, void *C) {
  opencuda::kernels::B1OpTensorProblem problem;
  if (TryBuildLocalOpTensor(handle, opTensorDesc, alpha1, aDesc, A, alpha2,
                            bDesc, B, beta, cDesc, C, &problem) &&
      LaunchAndReportOp(problem, handle)) {
    return CUDNN_STATUS_SUCCESS;
  }
  B1NoteForwarded(kSymOpTensor);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnOpTensor, handle, opTensorDesc,
                                  alpha1, aDesc, A, alpha2, bDesc, B, beta,
                                  cDesc, C);
}
