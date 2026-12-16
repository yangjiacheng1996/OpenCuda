// OpenCuda · cuDNN · 「自己算 conv legacy 前向」的强定义（SA-0141 批 C1）
//
// 任务：T-cudnn-v1-c1-convlegacy
//
// ── 本文件负责的符号（2 个）────────────────────────────────────────────────────
//
//   cudnnConvolutionForward              —— 准入到 own-conv（im2col + Kahan
//                                           GEMM，ExecuteOwnConv 复用）
//   cudnnConvolutionBiasActivationForward —— 准入到 own-conv + fused epilogue
//                                           （y = Act(y + α2·z + bias)）
//
// ── own-conv 复用判别（第 18 次预警的结论；值级证据见报告 §2）──────────────────
//
//   ExecuteOwnConv（cudnn_conv_exec.h）+ ConvPlan（cudnn_conv_plan.h）是
//   backend execute 的内部路径，但二者都是**纯结构体 + 公开函数**：ConvPlan
//   不引用任何官方不透明类型，ExecuteOwnConv 只要求「plan 由受支持子集生成」。
//   legacy 公开 API 的 desc/algo/workspace 显式参数 → 本文件经官方 getter 读
//   出几何后**自建 ConvPlan** → 复用 ExecuteOwnConv。**不改任何既有文件**。
//
//   值级互证（SA-0141 探针）：官方 legacy algo=0（IMPLICIT_GEMM）fp32 与 CPU
//   double 参照在 dyadic 图案下**逐位一致**、富尾数图案下 ~1.8e-7 相对（纯
//   fp32 舍入档）；algo 0/1/2 互证逐位一致 → 我们的 im2col+Kahan GEMM（近精确）
//   与官方 algo 0 的差在 fp32 舍入档 → models.cudnn_conv fp32 档（1e-5/1e-4）内。
//
// ── 准入面（全部探针钉死；证据链 ~/sa0141/probe_out/ + 报告）────────────────────
//
//   algo == IMPLICIT_GEMM(0)  ONLY —— 头文件文档「No extra workspace」+ 探针
//     wsq=0 + NULL/large/small workspace 全 rc=0。algo 1/2 与 0 逐位一致且
//     wsq=0（探针），但头文件宣称要 workspace（与观测矛盾）→ 钉不死 → 转发
//     （「宁可转发，不要差不多对」；扩展证据已留报告供 PM 裁决）。
//     algo 3（DIRECT）/ 8 / -1 官方 3000 → 转发即忠实。
//   mode == CROSS_CORRELATION(1) —— own-conv 的 im2col 公式是交叉相关；
//     CONVOLUTION(0) 要核翻转 → 转发（⚠️ 枚举直觉相反：CONVOLUTION=0）。
//   group == 1 —— 官方收 group=2（探针 rc=0），但 own-conv 按 group=1 写 → 转发。
//   mathType ∈ {DEFAULT(0), FMA(3)} —— 探针实证锁定组合上 0/1/3 结果逐位一致
//     （TF32 未激活）；TENSOR_OP_* 显式请求 tensor math → 保守转发。
//   computeType 与 dtype 配对（fp32/fp16/bf16 → FLOAT；fp64 → DOUBLE）。
//   dtype ∈ {FLOAT, HALF, BFLOAT16} 且 x/w/y 一致（own-conv 内核集；DOUBLE
//     张量 → 转发）。
//   rank-4（2D）NCHW 连续 ×3；y 维 = 官方公式推出值；dilation == 1（v1：
//     im2col 路径只在 dil=1 上有 SA-0029/0138 差分证据）；filter format NCHW。
//   beta == 0（部分失败回退污染纪律 —— MakeConvPlan 同款理由；探针实证官方
//     beta≠0 语义正确，我们转发即忠实）。
//   workspace：algo 0 不需要 → 调用方给多少都准入（我们用自己的 col 缓冲，
//     AcquireIm2ColBuffer —— **绝不**用框架的 workspace）。
//   NULL 参数：官方全 2000 无段错误（探针）→ 转发即忠实。
//
//   cudnnConvolutionBiasActivationForward（融合）：
//     y = Act(α1·conv(x,w) + α2·z + bias)。准入 = Forward 的 conv 面 +：
//     z/y 同形 rank-4 连续；bias rank-4 dims=[1,K,1,1] 连续（⚠️ 通道 = **K**
//     不是 C —— 探针第一版误用 C → 官方 3002 NOT_SUPPORTED_SHAPE，钉死）；
//     act mode ∈ {RELU(1), IDENTITY(5)} 且 nanopt == 0（探针：其余 mode 官方
//     3000；nanopt=1 未钉死 → 转发）；dtype **仅 FLOAT**（HALF/BF16 融合未
//     钉死 → 转发）；α1/α2 非空。
//     两段式：ExecuteOwnConv 写 y = α1·conv → epilogue 内核 y = Act(y+α2·z+bias)。
//     官方 fused 与分离路径（conv+add+add+conv-β+act）**逐位一致**（探针）→
//     两段式在容差内忠实。fused 无 beta → 官方全量覆写 y → 部分失败回退安全。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）─────────────────────────────────
//
// tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
// src/libcudart/** 下的强定义：定义必须写在一行里；块注释里独占一行的完整签名
// 会被误判 → 本文件只用 // 行注释，且不在注释里写出完整形态的签名。

#include <cudnn.h>

#include <string>

#include "forward/forward_dispatch.h"
#include "kernels/c1_conv_launcher.h"
#include "kernels/im2col_launcher.h"  // 只用其中的 SynchronizeStream（兜底同步）
#include "libcudart/cudnn/cudnn_b1_common.h"
#include "libcudart/cudnn/cudnn_c1_admit_stats.h"
#include "libcudart/cudnn/cudnn_c1_common.h"
#include "libcudart/cudnn/cudnn_conv_exec.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

using namespace opencuda::cudnn::b1;
using namespace opencuda::cudnn::c1;
using opencuda::cudnn::ConvPlan;  // ConvPlan 在父命名空间（cudnn_conv_plan.h）。

// ── fused 的执行参数（own-conv  plan + epilogue 所需）─────────────────────────
struct FusedExec {
  ConvPlan plan;
  const void* z = nullptr;
  const void* bias = nullptr;
  int act_mode = 0;
  float alpha2 = 0.0f;
  int pq_size = 0;
  int k_count = 0;
  long long total_elements = 0;
};

// ── 共享 conv 面判据（Forward 与 fused 共用；拒绝即记计数）────────────────────
// 读 x/w/conv/y 四个 desc + algo/mode/group/math/compute/dtype 判据。
// 通过 → true 且快照填好；不过 → false（reason 已计）。
bool ConvSideGates(cudnnHandle_t /*handle*/, cudnnConvolutionFwdAlgo_t algo,
                   const cudnnTensorDescriptor_t x_desc,
                   const cudnnFilterDescriptor_t w_desc,
                   const cudnnConvolutionDescriptor_t conv_desc,
                   const cudnnTensorDescriptor_t y_desc, int sym,
                   bool float_only, TensorSnapshot* xs, FilterSnapshot* ws,
                   ConvDescSnapshot* cd, TensorSnapshot* ys) {
  auto reject = [sym](int reason) {
    C1NoteReject(sym, reason);
    return false;
  };
  // ── algo（值参数，先查 —— 与 desc 读取无关）────────────────────────────────
  if (algo != CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM) {
    return reject(kRejectAlgo);
  }
  // ── desc 读取（hybrid：经官方 getter；读不到不猜 → 转发）───────────────────
  GetTensorNdDescriptorFn tensor_getter = ResolveGetTensorNdDescriptor();
  GetFilterNdFn filter_getter = ResolveGetFilterNd();
  if (!ReadTensorSnapshot(tensor_getter, x_desc, xs) ||
      !ReadTensorSnapshot(tensor_getter, y_desc, ys) ||
      !ReadFilterSnapshot(filter_getter, w_desc, ws) ||
      !ReadConvSnapshot(conv_desc, cd)) {
    return reject(kRejectDescGetter);
  }
  // ── mode（⚠️ CONVOLUTION=0 / CROSS_CORRELATION=1 —— 直觉相反，官方头钉死）──
  if (cd->mode != static_cast<int>(CUDNN_CROSS_CORRELATION)) {
    return reject(kRejectConvMode);
  }
  // ── group == 1 ─────────────────────────────────────────────────────────────
  if (cd->group != 1) {
    return reject(kRejectGroupCount);
  }
  // ── mathType ∈ {DEFAULT(0), FMA(3)}（TENSOR_OP_* 保守转发；探针实证锁定
  //      组合上 0/1/3 逐位一致 —— 见报告）─────────────────────────────────────
  if (cd->math_type != static_cast<int>(CUDNN_DEFAULT_MATH) &&
      cd->math_type != static_cast<int>(CUDNN_FMA_MATH)) {
    return reject(kRejectMathType);
  }
  // ── dtype 集（float_only：fused 仅 FLOAT；Forward 收 own-conv 三件套）──────
  if (float_only) {
    if (xs->data_type != 0 || ys->data_type != 0 || ws->data_type != 0) {
      return reject(kRejectDataType);
    }
  } else {
    const bool x_ok =
        xs->data_type == 0 || xs->data_type == 2 || xs->data_type == 9;
    if (!x_ok || xs->data_type != ys->data_type ||
        xs->data_type != ws->data_type) {
      return reject(kRejectDataType);
    }
  }
  // ── computeType 与 dtype 配对 ──────────────────────────────────────────────
  if (cd->compute_type != ExpectedComputeType(xs->data_type)) {
    return reject(kRejectComputeType);
  }
  return true;
}

// ── cudnnConvolutionForward 的准入 + 执行计划构建 ─────────────────────────────
bool TryBuildForward(cudnnHandle_t handle, const void* alpha,
                     const cudnnTensorDescriptor_t x_desc, const void* x,
                     const cudnnFilterDescriptor_t w_desc, const void* w,
                     const cudnnConvolutionDescriptor_t conv_desc,
                     cudnnConvolutionFwdAlgo_t algo, const void* beta,
                     const cudnnTensorDescriptor_t y_desc, void* y,
                     ConvPlan* plan) {
  const int sym = kSymConvForward;
  auto reject = [sym](int reason) {
    C1NoteReject(sym, reason);
    return false;
  };
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  if (alpha == nullptr || beta == nullptr || x_desc == nullptr ||
      w_desc == nullptr || conv_desc == nullptr || y_desc == nullptr ||
      x == nullptr || w == nullptr || y == nullptr) {
    // workSpace 可为 NULL（algo 0 不需要 —— 探针实证）。
    return reject(kRejectNullPointer);
  }
  TensorSnapshot xs, ys;
  FilterSnapshot ws;
  ConvDescSnapshot cd;
  if (!ConvSideGates(handle, algo, x_desc, w_desc, conv_desc, y_desc, sym,
                     /*float_only=*/false, &xs, &ws, &cd, &ys)) {
    return false;
  }
  // ── alpha/beta 读取（逐 dtype 规则：DOUBLE → double*，其余 → float*）──────
  double alpha_val = 0.0, beta_val = 0.0;
  if (!ReadScalarAsDouble(alpha, xs.data_type, &alpha_val) ||
      !ReadScalarAsDouble(beta, xs.data_type, &beta_val)) {
    return reject(kRejectAlphaBeta);
  }
  // ── 几何/形状/dilation/beta/溢出（BuildLegacyConvPlan 内逐条）──────────────
  int reason = kRejectNone;
  if (!BuildLegacyConvPlan(xs, ws, cd, ys, alpha_val, beta_val, x, w, y, plan,
                           &reason)) {
    C1NoteReject(sym, reason);
    return false;
  }
  return true;
}

// ── cudnnConvolutionBiasActivationForward 的准入 + 执行计划构建 ───────────────
bool TryBuildFused(cudnnHandle_t handle, const void* alpha1,
                   const cudnnTensorDescriptor_t x_desc, const void* x,
                   const cudnnFilterDescriptor_t w_desc, const void* w,
                   const cudnnConvolutionDescriptor_t conv_desc,
                   cudnnConvolutionFwdAlgo_t algo, const void* alpha2,
                   const cudnnTensorDescriptor_t z_desc, const void* z,
                   const cudnnTensorDescriptor_t bias_desc, const void* bias,
                   const cudnnActivationDescriptor_t act_desc,
                   const cudnnTensorDescriptor_t y_desc, void* y,
                   FusedExec* exec) {
  const int sym = kSymBiasActivationForward;
  auto reject = [sym](int reason) {
    C1NoteReject(sym, reason);
    return false;
  };
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  if (alpha1 == nullptr || alpha2 == nullptr || x_desc == nullptr ||
      w_desc == nullptr || conv_desc == nullptr || z_desc == nullptr ||
      bias_desc == nullptr || act_desc == nullptr || y_desc == nullptr ||
      x == nullptr || w == nullptr || z == nullptr || bias == nullptr ||
      y == nullptr) {
    // fused 无 workspace 参数？—— 有（workSpace/size），但 algo 0 不需要；
    // 探针实证 z/bias/act NULL → 2000（不可空）。
    return reject(kRejectNullPointer);
  }
  TensorSnapshot xs, ys, zs, bs;
  FilterSnapshot ws;
  ConvDescSnapshot cd;
  if (!ConvSideGates(handle, algo, x_desc, w_desc, conv_desc, y_desc, sym,
                     /*float_only=*/true, &xs, &ws, &cd, &ys)) {
    return false;
  }
  GetTensorNdDescriptorFn tensor_getter = ResolveGetTensorNdDescriptor();
  if (!ReadTensorSnapshot(tensor_getter, z_desc, &zs) ||
      !ReadTensorSnapshot(tensor_getter, bias_desc, &bs)) {
    return reject(kRejectDescGetter);
  }
  // ── act desc（hybrid 读取；mode ∈ {RELU, IDENTITY} + nanopt == 0）──────────
  ActSnapshot act;
  if (!ReadActSnapshot(act_desc, &act)) {
    return reject(kRejectDescGetter);
  }
  if ((act.mode != 1 && act.mode != 5) || act.nanopt != 0) {
    return reject(kRejectActMode);
  }
  // ── z 与 y 同形（rank-4 连续；dtype 已在 float_only 门内核过 FLOAT）────────
  if (zs.nb_dims != 4 || !IsContiguous(zs) || zs.data_type != 0) {
    return reject(kRejectShape);
  }
  for (int d = 0; d < 4; ++d) {
    if (zs.dims[d] != ys.dims[d]) {
      return reject(kRejectShape);
    }
  }
  // ── bias：rank-4 dims=[1,K,1,1] 连续（⚠️ K 不是 C —— 探针钉死）────────────
  if (bs.nb_dims != 4 || !IsContiguous(bs) || bs.data_type != 0) {
    return reject(kRejectShape);
  }
  if (bs.dims[0] != 1 || bs.dims[1] != ws.dims[0] || bs.dims[2] != 1 ||
      bs.dims[3] != 1) {
    return reject(kRejectShape);
  }
  // ── alpha 读取（FLOAT → float*）────────────────────────────────────────────
  double alpha1_val = 0.0, alpha2_val = 0.0;
  if (!ReadScalarAsDouble(alpha1, 0, &alpha1_val) ||
      !ReadScalarAsDouble(alpha2, 0, &alpha2_val)) {
    return reject(kRejectAlphaBeta);
  }
  // ── 几何/形状/dilation（beta 概念不存在于 fused；传 0）─────────────────────
  int reason = kRejectNone;
  if (!BuildLegacyConvPlan(xs, ws, cd, ys, alpha1_val, 0.0, x, w, y,
                           &exec->plan, &reason)) {
    C1NoteReject(sym, reason);
    return false;
  }
  // ── epilogue 参数（dims 乘出 —— 禁魔数，B2 教训）──────────────────────────
  long long pq = 0, total = 0, tmp = 0;
  if (!SafeProduct(exec->plan.p, exec->plan.q, &pq) ||
      !SafeProduct(exec->plan.batch, exec->plan.k, &tmp) ||
      !SafeProduct(tmp, pq, &total)) {
    return reject(kRejectShape);
  }
  if (pq > 2147483647LL || exec->plan.k > 2147483647LL ||
      total > 2147483647LL) {
    return reject(kRejectShape);  // 内核 int/grid 上限（超限 → 转发）
  }
  exec->z = z;
  exec->bias = bias;
  exec->act_mode = act.mode;
  exec->alpha2 = static_cast<float>(alpha2_val);
  exec->pq_size = static_cast<int>(pq);
  exec->k_count = static_cast<int>(exec->plan.k);
  exec->total_elements = total;
  return true;
}

// ── fused 第二段：epilogue 内核启动 + 计数 ────────────────────────────────────
bool LaunchFusedEpilogueAndReport(cudnnHandle_t handle, const FusedExec* exec) {
  const auto choice = ResolveStreamChoice(handle);
  opencuda::kernels::C1FusedEpilogueProblem problem;
  problem.y = exec->plan.y_ptr;
  problem.z = exec->z;
  problem.bias = exec->bias;
  problem.mode = exec->act_mode;
  problem.alpha2 = exec->alpha2;
  problem.pq_size = exec->pq_size;
  problem.k_count = exec->k_count;
  problem.total_elements = exec->total_elements;
  const int rc =
      opencuda::kernels::LaunchC1FusedEpilogue(problem, choice.stream);
  if (rc == opencuda::kernels::kC1NoContext) {
    C1NoteReject(kSymBiasActivationForward, kRejectLaunchNoContext);
    return false;
  }
  if (rc != 0) {
    C1NoteFail(kSymBiasActivationForward);
    return false;
  }
  if (choice.need_sync) {
    const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
    if (sync_rc != 0) {
      C1NoteFail(kSymBiasActivationForward);
      return false;
    }
  }
  opencuda::forward::RecordCall("cudnn",
                                "cudnnConvolutionBiasActivationForward",
                                /*forwarded=*/false);
  C1NoteLocal(kSymBiasActivationForward);
  return true;
}

}  // namespace

// ── cudnnConvolutionForward ───────────────────────────────────────────────────
extern "C" cudnnStatus_t cudnnConvolutionForward(cudnnHandle_t handle, const void *alpha, const cudnnTensorDescriptor_t xDesc, const void *x, const cudnnFilterDescriptor_t wDesc, const void *w, const cudnnConvolutionDescriptor_t convDesc, cudnnConvolutionFwdAlgo_t algo, void *workSpace, size_t workSpaceSizeInBytes, const void *beta, const cudnnTensorDescriptor_t yDesc, void *y) {
  ConvPlan plan;
  if (TryBuildForward(handle, alpha, xDesc, x, wDesc, w, convDesc, algo, beta,
                      yDesc, y, &plan)) {
    std::string why;
    if (ExecuteOwnConv(handle, plan, &why)) {
      opencuda::forward::RecordCall("cudnn", "cudnnConvolutionForward",
                                    /*forwarded=*/false);
      C1NoteLocal(kSymConvForward);
      return CUDNN_STATUS_SUCCESS;
    }
    // 执行失败 → 转发（beta=0 下官方全量覆写 y → 部分入队安全）。
    C1NoteReject(kSymConvForward, kRejectExecFail);
    C1NoteFail(kSymConvForward);
  }
  C1NoteForwarded(kSymConvForward);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnConvolutionForward, handle,
                                  alpha, xDesc, x, wDesc, w, convDesc, algo,
                                  workSpace, workSpaceSizeInBytes, beta, yDesc,
                                  y);
}

// ── cudnnConvolutionBiasActivationForward ─────────────────────────────────────
extern "C" cudnnStatus_t cudnnConvolutionBiasActivationForward(cudnnHandle_t handle, const void *alpha1, const cudnnTensorDescriptor_t xDesc, const void *x, const cudnnFilterDescriptor_t wDesc, const void *w, const cudnnConvolutionDescriptor_t convDesc, cudnnConvolutionFwdAlgo_t algo, void *workSpace, size_t workSpaceSizeInBytes, const void *alpha2, const cudnnTensorDescriptor_t zDesc, const void *z, const cudnnTensorDescriptor_t biasDesc, const void *bias, const cudnnActivationDescriptor_t activationDesc, const cudnnTensorDescriptor_t yDesc, void *y) {
  FusedExec exec;
  if (TryBuildFused(handle, alpha1, xDesc, x, wDesc, w, convDesc, algo,
                    alpha2, zDesc, z, biasDesc, bias, activationDesc, yDesc, y,
                    &exec)) {
    std::string why;
    const bool conv_ok = ExecuteOwnConv(handle, exec.plan, &why);
    if (conv_ok) {
      if (LaunchFusedEpilogueAndReport(handle, &exec)) {
        return CUDNN_STATUS_SUCCESS;
      }
      // epilogue 段失败：Launch 内已记 fail（归因清晰）—— 不重复计数。
    } else {
      // conv 段失败 → 转发（fused 无 beta → 官方全量覆写 y → 部分入队安全）。
      C1NoteReject(kSymBiasActivationForward, kRejectExecFail);
      C1NoteFail(kSymBiasActivationForward);
    }
  }
  C1NoteForwarded(kSymBiasActivationForward);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnConvolutionBiasActivationForward,
                                  handle, alpha1, xDesc, x, wDesc, w, convDesc,
                                  algo, workSpace, workSpaceSizeInBytes, alpha2,
                                  zDesc, z, biasDesc, bias, activationDesc,
                                  yDesc, y);
}
