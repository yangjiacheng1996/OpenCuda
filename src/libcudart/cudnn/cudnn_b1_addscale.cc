// OpenCuda · cuDNN · 「自己算 AddTensor / ScaleTensor」的强定义（SA-0139 批 B1）
//
// 任务：T-cudnn-v1-b1-smallops · SA-0139
//
// ── 本文件负责的符号（2 个）────────────────────────────────────────────────────
//
//   cudnnAddTensor  —— 准入到自研 broadcast-copy 内核（C = A广播；α=1,β=0）
//   cudnnScaleTensor —— 准入到自研 in-place scale 内核（y = α·y；任意 α）
//
// ── 任务书三形态之三：**无描述符**（直接签名 + alpha/beta 标量）────────────────
//
//   这两个 legacy 算子**没有操作描述符** —— 直接签名收张量描述符 + 数据指针 +
//   host 标量 alpha/beta（头文件实证）。alpha/beta 类型逐 dtype（探针钉死）：
//   DOUBLE 张量 → double*；FLOAT/HALF/BFLOAT16/INT8 张量 → float*。
//
// ── 语义 grounding（官方公开头 cudnn_ops.h + SA-0139 值级探针实测，
//    证据链 ~/sa0139/probe_out/addtensor.out + scaletensor.out +
//    alpha_dtype.out + gaps2.out + docs/reports/surface/SA-0139.md）────────────
//
//   AddTensor：C = α·A + β·C，A **广播**到 C（准入 α=1,β=0 → C = A广播）：
//     广播规则（探针钉死）：与 C **同 rank**；逐维 a==1（广播）或 a==c；
//     否则官方 2000（A=[2,3,1,1] vs C=[3,3,4,4] → 2000；rank 不匹配 → 2000）；
//     rank 4..5（rank-3 官方 2000！）；非连续官方 2000 → 不准入；
//     **α==0 → 官方跳过读 A**（A=NaN,α=0,β=1,C=5 → out=5 非 NaN，探针钉死）——
//     准入只放 α=1（跳过读语义与本内核「纯 copy」天然一致）；
//     dtype：FLOAT/DOUBLE/HALF/BFLOAT16（HALF/BF16 已逐位实证 float-alpha +
//     float 计算后舍入 = 官方）；INT8 官方 rc=0 但非 float 语义未穷举 → 转发；
//     INT32/UINT8 官方 3000 → 转发；in-place（C==A）广播下读/写竞态未钉死 → 转发。
//
//   ScaleTensor：y = α·y（in-place；准入**任意 α**）：
//     **α==0（含 -0.0）→ 官方写 0 不读 y**（y=[NaN,5],α=0 → out=[0,0]，探针
//     钉死 —— 与 addtensor α=0 跳过 A 同构）；否则 y = α·y；
//     HALF/BF16 通用 α 已逐位实证 = float 乘后舍入（α=0.5/3/-1 → 0/8 mismatch）；
//     FLOAT ≤1 ulp（α=3 → 2.98e-8）；DOUBLE 全程；
//     rank 4..5（rank-3 官方 **3000**、rank-2 → 2000）；非连续官方 2000 → 不准入；
//     dtype：FLOAT/DOUBLE/HALF/BFLOAT16；INT8 官方 rc=0 但饱和语义（out=127）
//     未钉死且内核不接 INT8 → 转发；INT32/UINT8 官方 3000 → 转发。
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

// ════════════════════════════════════════════════════════════════════════════
// AddTensor
// ════════════════════════════════════════════════════════════════════════════

bool TryBuildLocalAdd(cudnnHandle_t handle, const void* alpha,
                      const cudnnTensorDescriptor_t a_desc, const void* A,
                      const void* beta, const cudnnTensorDescriptor_t c_desc,
                      void* C, opencuda::kernels::B1AddProblem* problem) {
  const int sym = kSymAddTensor;
  auto reject = [sym](int reason) {
    B1NoteReject(sym, reason);
    return false;
  };

  // ① handle 非空。
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 指针非空（官方 NULL → 2000；转发一致）。
  if (alpha == nullptr || a_desc == nullptr || A == nullptr ||
      beta == nullptr || c_desc == nullptr || C == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③ 张量 desc 快照。
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot as, cs;
  if (!ReadTensorSnapshot(getter, a_desc, &as) ||
      !ReadTensorSnapshot(getter, c_desc, &cs)) {
    return reject(kRejectDescGetter);
  }
  // ④ A/C 同 dtype（官方混合 dtype 未观测；保守要求同 dtype）。
  if (as.data_type != cs.data_type) {
    return reject(kRejectDataType);
  }
  // ⑤ dtype：FLOAT/DOUBLE/HALF/BFLOAT16（INT8/INT32/UINT8 → 转发）。
  if (!IsAdmittedFloatDtype(as.data_type)) {
    return reject(kRejectDataType);
  }
  // ⑥ rank ∈ {4,5}（rank-3 官方 2000）。
  if (as.nb_dims < 4 || as.nb_dims > 5 || as.nb_dims != cs.nb_dims) {
    return reject(kRejectRank);
  }
  // ⑦ 连续步长。
  if (!IsContiguous(as) || !IsContiguous(cs)) {
    return reject(kRejectNonContiguous);
  }
  // ⑧ 别名：C 不得别名 A（广播下读/写竞态未钉死 → 转发）。
  if (C == A) {
    return reject(kRejectAliasing);
  }

  // ⑨ 广播规则 + 组装几何：同 rank；逐维 a==1（广播）或 a==c。
  opencuda::kernels::b1::B1AddGeom geom;
  geom.rank = as.nb_dims;
  for (int d = 0; d < as.nb_dims; ++d) {
    geom.a_dims[d] = as.dims[d];
    geom.c_dims[d] = cs.dims[d];
    long long stride = 1;
    for (int e = d + 1; e < as.nb_dims; ++e) stride *= as.dims[e];
    geom.a_strides[d] = static_cast<int>(stride);
    if (as.dims[d] != 1 && as.dims[d] != cs.dims[d]) {
      return reject(kRejectBroadcast);  // 逐维须 a==1 或 a==c。
    }
  }

  // ⑩ α=1 ∧ β=0（α=0 跳过读 A 的语义与纯 copy 一致；通用 α/β → 转发）。
  double alpha_val = 0, beta_val = 0;
  if (!ReadScalarAsDouble(alpha, as.data_type, &alpha_val) ||
      !ReadScalarAsDouble(beta, as.data_type, &beta_val)) {
    return reject(kRejectAlphaBeta);
  }
  if (alpha_val != 1.0 || beta_val != 0.0) {
    return reject(kRejectAlphaBeta);
  }

  // ⑪ 输出元素总数（Π c_dims）。
  long long total_out = 1;
  for (int d = 0; d < as.nb_dims; ++d) total_out *= cs.dims[d];
  if (total_out <= 0) {
    return reject(kRejectShape);
  }

  problem->A = A;
  problem->C = C;
  problem->dtype = as.data_type;
  problem->geom = geom;
  problem->total_out = total_out;
  return true;
}

// ════════════════════════════════════════════════════════════════════════════
// ScaleTensor
// ════════════════════════════════════════════════════════════════════════════

bool TryBuildLocalScale(cudnnHandle_t handle,
                        const cudnnTensorDescriptor_t y_desc, void* y,
                        const void* alpha,
                        opencuda::kernels::B1ScaleProblem* problem) {
  const int sym = kSymScaleTensor;
  auto reject = [sym](int reason) {
    B1NoteReject(sym, reason);
    return false;
  };

  // ① handle 非空。
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 指针非空（官方 NULL → 2000；转发一致）。
  if (y_desc == nullptr || y == nullptr || alpha == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③ 张量 desc 快照。
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot ys;
  if (!ReadTensorSnapshot(getter, y_desc, &ys)) {
    return reject(kRejectDescGetter);
  }
  // ④ dtype：FLOAT/DOUBLE/HALF/BFLOAT16（INT8 饱和语义未钉死且内核不接 → 转发）。
  if (!IsAdmittedFloatDtype(ys.data_type)) {
    return reject(kRejectDataType);
  }
  // ⑤ rank ∈ {4,5}（rank-3 官方 3000、rank-2 → 2000）。
  if (ys.nb_dims < 4 || ys.nb_dims > 5) {
    return reject(kRejectRank);
  }
  // ⑥ 连续步长。
  if (!IsContiguous(ys)) {
    return reject(kRejectNonContiguous);
  }
  // ⑦ α：任意值（逐 dtype 规则读；α==0 → 内核写 0 不读，与官方一致）。
  double alpha_val = 0;
  if (!ReadScalarAsDouble(alpha, ys.data_type, &alpha_val)) {
    return reject(kRejectAlphaBeta);
  }

  // ⑧ 元素总数。
  long long total = 0;
  if (!TensorTotal(ys, &total) || total <= 0) {
    return reject(kRejectShape);
  }

  problem->y = y;
  problem->dtype = ys.data_type;
  problem->alpha = alpha_val;
  problem->total = total;
  return true;
}

bool LaunchAndReportAdd(const opencuda::kernels::B1AddProblem& problem,
                        cudnnHandle_t handle) {
  const auto choice = ResolveStreamChoice(handle);
  const int rc = opencuda::kernels::LaunchB1AddTensor(problem, choice.stream);
  if (rc == opencuda::kernels::kSB1NoContext) {
    B1NoteReject(kSymAddTensor, kRejectLaunchNoContext);
    return false;
  }
  if (rc != 0) {
    B1NoteFail(kSymAddTensor);
    return false;
  }
  if (choice.need_sync &&
      opencuda::kernels::SynchronizeStream(nullptr) != 0) {
    B1NoteFail(kSymAddTensor);
    return false;
  }
  opencuda::forward::RecordCall("cudnn", "cudnnAddTensor", /*forwarded=*/false);
  B1NoteLocal(kSymAddTensor);
  return true;
}

bool LaunchAndReportScale(const opencuda::kernels::B1ScaleProblem& problem,
                          cudnnHandle_t handle) {
  const auto choice = ResolveStreamChoice(handle);
  const int rc =
      opencuda::kernels::LaunchB1ScaleTensor(problem, choice.stream);
  if (rc == opencuda::kernels::kSB1NoContext) {
    B1NoteReject(kSymScaleTensor, kRejectLaunchNoContext);
    return false;
  }
  if (rc != 0) {
    B1NoteFail(kSymScaleTensor);
    return false;
  }
  if (choice.need_sync &&
      opencuda::kernels::SynchronizeStream(nullptr) != 0) {
    B1NoteFail(kSymScaleTensor);
    return false;
  }
  opencuda::forward::RecordCall("cudnn", "cudnnScaleTensor",
                                /*forwarded=*/false);
  B1NoteLocal(kSymScaleTensor);
  return true;
}

}  // namespace

// ── cudnnAddTensor ────────────────────────────────────────────────────────────
extern "C" cudnnStatus_t cudnnAddTensor(cudnnHandle_t handle, const void *alpha, const cudnnTensorDescriptor_t aDesc, const void *A, const void *beta, const cudnnTensorDescriptor_t cDesc, void *C) {
  opencuda::kernels::B1AddProblem problem;
  if (TryBuildLocalAdd(handle, alpha, aDesc, A, beta, cDesc, C, &problem) &&
      LaunchAndReportAdd(problem, handle)) {
    return CUDNN_STATUS_SUCCESS;
  }
  B1NoteForwarded(kSymAddTensor);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnAddTensor, handle, alpha,
                                  aDesc, A, beta, cDesc, C);
}

// ── cudnnScaleTensor ──────────────────────────────────────────────────────────
extern "C" cudnnStatus_t cudnnScaleTensor(cudnnHandle_t handle, const cudnnTensorDescriptor_t yDesc, void *y, const void *alpha) {
  opencuda::kernels::B1ScaleProblem problem;
  if (TryBuildLocalScale(handle, yDesc, y, alpha, &problem) &&
      LaunchAndReportScale(problem, handle)) {
    return CUDNN_STATUS_SUCCESS;
  }
  B1NoteForwarded(kSymScaleTensor);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnScaleTensor, handle, yDesc, y,
                                  alpha);
}
