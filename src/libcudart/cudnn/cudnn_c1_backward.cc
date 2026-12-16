// OpenCuda · cuDNN · 「自己算 conv legacy 反向」的强定义（SA-0141 批 C1）
//
// 任务：T-cudnn-v1-c1-convlegacy
//
// ── 本文件负责的符号（3 个）────────────────────────────────────────────────────
//
//   cudnnConvolutionBackwardBias   —— db[c] = α·Σ_{n,t} dy[n,c,t] + β·db[c]
//                                     （新归约内核 c1_biasgrad_kernel）
//   cudnnConvolutionBackwardData   —— dgrad（gather 形式；新内核 c1_dgrad_kernel）
//   cudnnConvolutionBackwardFilter —— wgrad（外积累加；新内核 c1_wgrad_kernel）
//
// ── 语义 grounding（官方公开头 cudnn_cnn.h 文档公式 + SA-0141 值级探针实测，
//     证据链 ~/sa0141/probe_out/ + docs/reports/surface/SA-0141.md）────────────
//
//   BackwardBias：官方 FLOAT/DOUBLE 与 CPU double 参照**逐位一致**（dyadic，
//     α=2/β=0.5 同样逐位）；BF16 官方 3000；HALF 官方 rc=0 但累加精度未钉死
//     （dyadic 图案无法判别 fp16/fp32 累加）→ 准入只收 FLOAT/DOUBLE；
//     5D dy（3D conv）官方 2000 → 只收 rank-4；db desc 只认 [1,C,1,1]
//     （[C]/[1,C]/[C,1] 官方 2000 或 Set 即拒）。确定性：官方逐运行 byte_diff=0。
//
//   BackwardData（dgrad）：dx[n,c,h,w] = α·Σ_{k,r,s} dy[n,k,p,q]·w[k,c,r,s]
//     （p=(h+pad−r·dil)/sh 整除且 ∈ 界）。官方 ALGO_0/1 fp32 与 CPU double
//     参照**逐位一致**（G1/G2/G3 全几何含 stride/dilation）；HALF/BF16 =
//     fp32 累加 + RN 档；ALGO_2/3（FFT 系）有 ~1e-5 级舍入差 → 不准入；
//     workspace：ALGO_0/1 wsq=0（头文件 ALGO_0「atomic adds」的非确定性在
//     探针上逐运行 byte_diff=0；我们的确定性结果与官方任一运行的差在
//     末位档 → 容差内）。
//
//   BackwardFilter（wgrad）：dw[k,c,r,s] = α·Σ_{n,p,q} x[...]·dy[n,k,p,q]。
//     官方 ALGO_0/1/3 fp32 与 CPU double 参照**逐位一致**（G1/G2/G3）；
//     ALGO_2/5（FFT/WINOGRAD_NONFUSED）有舍入差 → 不准入；ALGO_4/6 官方 3000。
//     wgrad 输出布局 = KCRS（与 filter desc 一致，探针逐位钉死 —— 无转置惊喜）。
//
//   三符号共用：mode == CROSS_CORRELATION(1)；group == 1；mathType ∈
//   {DEFAULT(0), FMA(3)}；computeType 与 dtype 配对；**beta == 0**（部分失败
//   回退污染纪律 —— MakeConvPlan 同款理由；探针实证官方 beta≠0 语义正确，
//   我们转发即忠实）；rank-4 NCHW 连续；NULL 参数官方全 2000 无段错误
//   （唯一怪癖：bfilter 的 NULL wDesc 官方 rc=0 —— 转发即忠实）。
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
#include "opencuda/opencuda_forward_template.h"

namespace {

using namespace opencuda::cudnn::b1;
using namespace opencuda::cudnn::c1;

// ── 反向共用：mode/group/math/compute 判据（conv desc 快照已读好）─────────────
bool BackwardConvGates(const ConvDescSnapshot& cd, int dtype, int sym) {
  auto reject = [sym](int reason) {
    C1NoteReject(sym, reason);
    return false;
  };
  if (cd.mode != static_cast<int>(CUDNN_CROSS_CORRELATION)) {
    return reject(kRejectConvMode);
  }
  if (cd.group != 1) {
    return reject(kRejectGroupCount);
  }
  if (cd.math_type != static_cast<int>(CUDNN_DEFAULT_MATH) &&
      cd.math_type != static_cast<int>(CUDNN_FMA_MATH)) {
    return reject(kRejectMathType);
  }
  if (cd.compute_type != ExpectedComputeType(dtype)) {
    return reject(kRejectComputeType);
  }
  return true;
}

// 启动后的计数 + 兜底同步（三符号共用；need_sync 才同步）。
bool ReportLocalAndSync(cudnnHandle_t handle, int sym, const char* record_name) {
  const auto choice = ResolveStreamChoice(handle);
  if (choice.need_sync) {
    const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
    if (sync_rc != 0) {
      C1NoteFail(sym);
      return false;
    }
  }
  opencuda::forward::RecordCall("cudnn", record_name, /*forwarded=*/false);
  C1NoteLocal(sym);
  return true;
}

// 启动失败（无上下文 / CUresult）的归因。
bool ReportLaunchFailure(int sym, int rc) {
  if (rc == opencuda::kernels::kC1NoContext) {
    C1NoteReject(sym, kRejectLaunchNoContext);
  } else {
    C1NoteFail(sym);
  }
  return false;
}

}  // namespace

// ── cudnnConvolutionBackwardBias ──────────────────────────────────────────────
extern "C" cudnnStatus_t cudnnConvolutionBackwardBias(cudnnHandle_t handle, const void *alpha, const cudnnTensorDescriptor_t dyDesc, const void *dy, const void *beta, const cudnnTensorDescriptor_t dbDesc, void *db) {
  const int sym = kSymBackwardBias;
  opencuda::kernels::C1BiasGradProblem problem;
  bool admit = false;
  do {
    // ── 空指针（官方全 2000 —— 探针）─────────────────────────────────────────
    if (handle == nullptr) {
      C1NoteReject(sym, kRejectNullHandle);
      break;
    }
    if (alpha == nullptr || beta == nullptr || dyDesc == nullptr ||
        dy == nullptr || dbDesc == nullptr || db == nullptr) {
      C1NoteReject(sym, kRejectNullPointer);
      break;
    }
    // ── desc 读取（hybrid）───────────────────────────────────────────────────
    GetTensorNdDescriptorFn tensor_getter = ResolveGetTensorNdDescriptor();
    TensorSnapshot dys, dbs;
    if (!ReadTensorSnapshot(tensor_getter, dyDesc, &dys) ||
        !ReadTensorSnapshot(tensor_getter, dbDesc, &dbs)) {
      C1NoteReject(sym, kRejectDescGetter);
      break;
    }
    // ── rank：dy 只收 rank-4（5D 官方 2000）；db 只认 [1,C,1,1] ──────────────
    if (dys.nb_dims != 4) {
      C1NoteReject(sym, kRejectRank);
      break;
    }
    if (dbs.nb_dims != 4 || dbs.dims[0] != 1 || dbs.dims[2] != 1 ||
        dbs.dims[3] != 1 || !IsContiguous(dbs)) {
      C1NoteReject(sym, kRejectShape);
      break;
    }
    const long long c_count = dys.dims[1];
    if (dbs.dims[1] != c_count) {
      C1NoteReject(sym, kRejectShape);
      break;
    }
    if (dys.dims[0] <= 0 || c_count <= 0 || dys.dims[2] <= 0 ||
        dys.dims[3] <= 0) {
      C1NoteReject(sym, kRejectShape);
      break;
    }
    // ── 连续性（dy NCHW 打包）────────────────────────────────────────────────
    if (!IsContiguous(dys)) {
      C1NoteReject(sym, kRejectNonContiguous);
      break;
    }
    // ── dtype：dy/db 一致 ∈ {FLOAT, DOUBLE}（HALF 累加未钉死 / BF16 官方 3000）──
    if (dys.data_type != dbs.data_type ||
        (dys.data_type != 0 && dys.data_type != 1)) {
      C1NoteReject(sym, kRejectDataType);
      break;
    }
    // ── alpha/beta（逐 dtype 规则）───────────────────────────────────────────
    double alpha_val = 0.0, beta_val = 0.0;
    if (!ReadScalarAsDouble(alpha, dys.data_type, &alpha_val) ||
        !ReadScalarAsDouble(beta, dys.data_type, &beta_val)) {
      C1NoteReject(sym, kRejectAlphaBeta);
      break;
    }
    // ── 溢出防御 ─────────────────────────────────────────────────────────────
    long long spatial = 0, tmp = 0;
    if (!SafeProduct(dys.dims[2], dys.dims[3], &spatial) ||
        !SafeProduct(dys.dims[0], c_count, &tmp) ||
        !SafeProduct(tmp, spatial, &tmp) || tmp > 2147483647LL) {
      C1NoteReject(sym, kRejectShape);
      break;
    }
    problem.dy = dy;
    problem.db = db;
    problem.dtype = dys.data_type;
    problem.n_count = dys.dims[0];
    problem.c_count = static_cast<int>(c_count);
    problem.spatial = spatial;
    problem.alpha = alpha_val;
    problem.beta = beta_val;
    admit = true;
  } while (false);
  if (!admit) {
    C1NoteForwarded(sym);
    return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnConvolutionBackwardBias,
                                    handle, alpha, dyDesc, dy, beta, dbDesc, db);
  }
  const auto choice = ResolveStreamChoice(handle);
  const int rc = opencuda::kernels::LaunchC1BiasGrad(problem, choice.stream);
  if (rc != 0) {
    ReportLaunchFailure(sym, rc);
    C1NoteForwarded(sym);
    return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnConvolutionBackwardBias,
                                    handle, alpha, dyDesc, dy, beta, dbDesc, db);
  }
  if (!ReportLocalAndSync(handle, sym, "cudnnConvolutionBackwardBias")) {
    C1NoteForwarded(sym);
    return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnConvolutionBackwardBias,
                                    handle, alpha, dyDesc, dy, beta, dbDesc, db);
  }
  return CUDNN_STATUS_SUCCESS;
}

// ── cudnnConvolutionBackwardData（dgrad）──────────────────────────────────────
extern "C" cudnnStatus_t cudnnConvolutionBackwardData(cudnnHandle_t handle, const void *alpha, const cudnnFilterDescriptor_t wDesc, const void *w, const cudnnTensorDescriptor_t dyDesc, const void *dy, const cudnnConvolutionDescriptor_t convDesc, cudnnConvolutionBwdDataAlgo_t algo, void *workSpace, size_t workSpaceSizeInBytes, const void *beta, const cudnnTensorDescriptor_t dxDesc, void *dx) {
  const int sym = kSymBackwardData;
  opencuda::kernels::C1DgradProblem problem;
  bool admit = false;
  do {
    if (handle == nullptr) {
      C1NoteReject(sym, kRejectNullHandle);
      break;
    }
    if (alpha == nullptr || beta == nullptr || wDesc == nullptr ||
        w == nullptr || dyDesc == nullptr || dy == nullptr ||
        convDesc == nullptr || dxDesc == nullptr || dx == nullptr) {
      // workSpace 可 NULL（ALGO_0/1 wsq=0 —— 探针）。
      C1NoteReject(sym, kRejectNullPointer);
      break;
    }
    // ── algo ∈ {ALGO_0(0), ALGO_1(1)}（均 wsq=0 + 与 CPU 参照逐位一致）──────
    if (algo != CUDNN_CONVOLUTION_BWD_DATA_ALGO_0 &&
        algo != CUDNN_CONVOLUTION_BWD_DATA_ALGO_1) {
      C1NoteReject(sym, kRejectAlgo);
      break;
    }
    // ── desc 读取（hybrid）───────────────────────────────────────────────────
    GetTensorNdDescriptorFn tensor_getter = ResolveGetTensorNdDescriptor();
    GetFilterNdFn filter_getter = ResolveGetFilterNd();
    TensorSnapshot dys, dxs;
    FilterSnapshot ws;
    ConvDescSnapshot cd;
    if (!ReadTensorSnapshot(tensor_getter, dyDesc, &dys) ||
        !ReadTensorSnapshot(tensor_getter, dxDesc, &dxs) ||
        !ReadFilterSnapshot(filter_getter, wDesc, &ws) ||
        !ReadConvSnapshot(convDesc, &cd)) {
      C1NoteReject(sym, kRejectDescGetter);
      break;
    }
    // ── mode/group/math/compute ──────────────────────────────────────────────
    if (!BackwardConvGates(cd, dys.data_type, sym)) {
      break;
    }
    // ── dtype：三者一致 ∈ {FLOAT, DOUBLE, HALF, BF16} ────────────────────────
    const bool dtype_ok =
        dys.data_type == 0 || dys.data_type == 1 || dys.data_type == 2 ||
        dys.data_type == 9;
    if (!dtype_ok || dys.data_type != dxs.data_type ||
        dys.data_type != ws.data_type) {
      C1NoteReject(sym, kRejectDataType);
      break;
    }
    // ── 几何：w=[K,C,R,S] NCHW · dy=[N,K,P,Q] · dx=[N,C,H,W]（全 rank-4 连续）──
    if (ws.nb_dims != 4 || ws.format != 0) {
      C1NoteReject(sym, kRejectFilterFormat);
      break;
    }
    const long long wn = ws.dims[0];
    const long long wc = ws.dims[1];
    const long long wr = ws.dims[2];
    const long long wss = ws.dims[3];
    if (wn <= 0 || wc <= 0 || wr <= 0 || wss <= 0 || dys.nb_dims != 4 ||
        dxs.nb_dims != 4) {
      C1NoteReject(sym, kRejectShape);
      break;
    }
    if (!IsContiguous(dys) || !IsContiguous(dxs)) {
      C1NoteReject(sym, kRejectNonContiguous);
      break;
    }
    if (dys.dims[0] <= 0 || dys.dims[1] <= 0 || dys.dims[2] <= 0 ||
        dys.dims[3] <= 0 || dxs.dims[0] <= 0 || dxs.dims[1] <= 0 ||
        dxs.dims[2] <= 0 || dxs.dims[3] <= 0) {
      C1NoteReject(sym, kRejectShape);
      break;
    }
    // 通道/batch 一致性：dy=[N,K,P,Q] vs w=[K,C,R,S] vs dx=[N,C,H,W]。
    if (dys.dims[0] != dxs.dims[0] || dys.dims[1] != wn ||
        dxs.dims[1] != wc) {
      C1NoteReject(sym, kRejectShape);
      break;
    }
    // 溢出防御（total ≤ 2^31 —— 内核 grid 上限）。
    long long total = 0, tmp = 0;
    if (!SafeProduct(dxs.dims[0], dxs.dims[1], &tmp) ||
        !SafeProduct(tmp, dxs.dims[2], &tmp) ||
        !SafeProduct(tmp, dxs.dims[3], &total) || total > 2147483647LL) {
      C1NoteReject(sym, kRejectShape);
      break;
    }
    // ── beta == 0（污染纪律）─────────────────────────────────────────────────
    double beta_val = 0.0;
    if (!ReadScalarAsDouble(beta, dys.data_type, &beta_val)) {
      C1NoteReject(sym, kRejectAlphaBeta);
      break;
    }
    if (beta_val != 0.0) {
      C1NoteReject(sym, kRejectBeta);
      break;
    }
    double alpha_val = 0.0;
    if (!ReadScalarAsDouble(alpha, dys.data_type, &alpha_val)) {
      C1NoteReject(sym, kRejectAlphaBeta);
      break;
    }
    problem.w = w;
    problem.dy = dy;
    problem.dx = dx;
    problem.dtype = dys.data_type;
    problem.n_count = dxs.dims[0];
    problem.c_count = dxs.dims[1];
    problem.h_size = dxs.dims[2];
    problem.w_size = dxs.dims[3];
    problem.k_count = static_cast<int>(wn);
    problem.r_size = static_cast<int>(wr);
    problem.s_size = static_cast<int>(wss);
    problem.p_size = dys.dims[2];
    problem.q_size = dys.dims[3];
    problem.pad_h = cd.pad[0];
    problem.pad_w = cd.pad[1];
    problem.stride_h = cd.stride[0];
    problem.stride_w = cd.stride[1];
    problem.dil_h = cd.dil[0];
    problem.dil_w = cd.dil[1];
    problem.alpha = alpha_val;
    admit = true;
  } while (false);
  if (!admit) {
    C1NoteForwarded(sym);
    return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnConvolutionBackwardData,
                                    handle, alpha, wDesc, w, dyDesc, dy,
                                    convDesc, algo, workSpace,
                                    workSpaceSizeInBytes, beta, dxDesc, dx);
  }
  const auto choice = ResolveStreamChoice(handle);
  const int rc = opencuda::kernels::LaunchC1Dgrad(problem, choice.stream);
  if (rc != 0) {
    ReportLaunchFailure(sym, rc);
    C1NoteForwarded(sym);
    return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnConvolutionBackwardData,
                                    handle, alpha, wDesc, w, dyDesc, dy,
                                    convDesc, algo, workSpace,
                                    workSpaceSizeInBytes, beta, dxDesc, dx);
  }
  if (!ReportLocalAndSync(handle, sym, "cudnnConvolutionBackwardData")) {
    C1NoteForwarded(sym);
    return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnConvolutionBackwardData,
                                    handle, alpha, wDesc, w, dyDesc, dy,
                                    convDesc, algo, workSpace,
                                    workSpaceSizeInBytes, beta, dxDesc, dx);
  }
  return CUDNN_STATUS_SUCCESS;
}

// ── cudnnConvolutionBackwardFilter（wgrad）────────────────────────────────────
extern "C" cudnnStatus_t cudnnConvolutionBackwardFilter(cudnnHandle_t handle, const void *alpha, const cudnnTensorDescriptor_t xDesc, const void *x, const cudnnTensorDescriptor_t dyDesc, const void *dy, const cudnnConvolutionDescriptor_t convDesc, cudnnConvolutionBwdFilterAlgo_t algo, void *workSpace, size_t workSpaceSizeInBytes, const void *beta, const cudnnFilterDescriptor_t dwDesc, void *dw) {
  const int sym = kSymBackwardFilter;
  opencuda::kernels::C1WgradProblem problem;
  bool admit = false;
  do {
    if (handle == nullptr) {
      C1NoteReject(sym, kRejectNullHandle);
      break;
    }
    if (alpha == nullptr || beta == nullptr || xDesc == nullptr ||
        x == nullptr || dyDesc == nullptr || dy == nullptr ||
        convDesc == nullptr || dwDesc == nullptr || dw == nullptr) {
      // ⚠️ 探针怪癖：NULL dwDesc 官方 rc=0（不崩不算错）—— 我们转发即忠实。
      C1NoteReject(sym, kRejectNullPointer);
      break;
    }
    // ── algo ∈ {ALGO_0(0), ALGO_1(1), ALGO_3(3)}（均 wsq=0 + 逐位一致）──────
    if (algo != CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0 &&
        algo != CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1 &&
        algo != CUDNN_CONVOLUTION_BWD_FILTER_ALGO_3) {
      C1NoteReject(sym, kRejectAlgo);
      break;
    }
    // ── desc 读取（hybrid）───────────────────────────────────────────────────
    GetTensorNdDescriptorFn tensor_getter = ResolveGetTensorNdDescriptor();
    GetFilterNdFn filter_getter = ResolveGetFilterNd();
    TensorSnapshot xs, dys;
    FilterSnapshot dws;
    ConvDescSnapshot cd;
    if (!ReadTensorSnapshot(tensor_getter, xDesc, &xs) ||
        !ReadTensorSnapshot(tensor_getter, dyDesc, &dys) ||
        !ReadFilterSnapshot(filter_getter, dwDesc, &dws) ||
        !ReadConvSnapshot(convDesc, &cd)) {
      C1NoteReject(sym, kRejectDescGetter);
      break;
    }
    if (!BackwardConvGates(cd, xs.data_type, sym)) {
      break;
    }
    const bool dtype_ok =
        xs.data_type == 0 || xs.data_type == 1 || xs.data_type == 2 ||
        xs.data_type == 9;
    if (!dtype_ok || xs.data_type != dys.data_type ||
        xs.data_type != dws.data_type) {
      C1NoteReject(sym, kRejectDataType);
      break;
    }
    // ── 几何：x=[N,C,H,W] · dy=[N,K,P,Q] · dw=[K,C,R,S] NCHW ─────────────────
    if (xs.nb_dims != 4 || dys.nb_dims != 4 || dws.nb_dims != 4 ||
        dws.format != 0) {
      C1NoteReject(sym,
                   dws.nb_dims == 4 ? kRejectRank : kRejectFilterFormat);
      break;
    }
    if (!IsContiguous(xs) || !IsContiguous(dys)) {
      C1NoteReject(sym, kRejectNonContiguous);
      break;
    }
    if (xs.dims[0] <= 0 || xs.dims[1] <= 0 || xs.dims[2] <= 0 ||
        xs.dims[3] <= 0 || dys.dims[0] <= 0 || dys.dims[1] <= 0 ||
        dys.dims[2] <= 0 || dys.dims[3] <= 0 || dws.dims[0] <= 0 ||
        dws.dims[1] <= 0 || dws.dims[2] <= 0 || dws.dims[3] <= 0) {
      C1NoteReject(sym, kRejectShape);
      break;
    }
    // 一致性：x=[N,C,H,W] vs dy=[N,K,P,Q] vs dw=[K,C,R,S]。
    if (xs.dims[0] != dys.dims[0] || xs.dims[1] != dws.dims[1] ||
        dys.dims[1] != dws.dims[0]) {
      C1NoteReject(sym, kRejectShape);
      break;
    }
    // P/Q 一致性：dy 的 P,Q 必须等于 x+conv 公式推出值（正向映射唯一 →
    // 能钉死不一致的 desc；官方会报错，我们转发即忠实）。
    const long long expect_p = opencuda::cudnn::ConvOutputSize(
        xs.dims[2], dws.dims[2], cd.stride[0], cd.pad[0], cd.dil[0]);
    const long long expect_q = opencuda::cudnn::ConvOutputSize(
        xs.dims[3], dws.dims[3], cd.stride[1], cd.pad[1], cd.dil[1]);
    if (expect_p != dys.dims[2] || expect_q != dys.dims[3]) {
      C1NoteReject(sym, kRejectShape);
      break;
    }
    // 溢出防御（total ≤ 2^31）。
    long long total = 0, tmp = 0;
    if (!SafeProduct(dws.dims[0], dws.dims[1], &tmp) ||
        !SafeProduct(tmp, dws.dims[2], &tmp) ||
        !SafeProduct(tmp, dws.dims[3], &total) || total > 2147483647LL) {
      C1NoteReject(sym, kRejectShape);
      break;
    }
    // ── beta == 0 ────────────────────────────────────────────────────────────
    double beta_val = 0.0;
    if (!ReadScalarAsDouble(beta, xs.data_type, &beta_val)) {
      C1NoteReject(sym, kRejectAlphaBeta);
      break;
    }
    if (beta_val != 0.0) {
      C1NoteReject(sym, kRejectBeta);
      break;
    }
    double alpha_val = 0.0;
    if (!ReadScalarAsDouble(alpha, xs.data_type, &alpha_val)) {
      C1NoteReject(sym, kRejectAlphaBeta);
      break;
    }
    problem.x = x;
    problem.dy = dy;
    problem.dw = dw;
    problem.dtype = xs.data_type;
    problem.n_count = xs.dims[0];
    problem.c_count = xs.dims[1];
    problem.h_size = xs.dims[2];
    problem.w_size = xs.dims[3];
    problem.k_count = dys.dims[1];
    problem.p_size = dys.dims[2];
    problem.q_size = dys.dims[3];
    problem.r_size = dws.dims[2];
    problem.s_size = dws.dims[3];
    problem.pad_h = cd.pad[0];
    problem.pad_w = cd.pad[1];
    problem.stride_h = cd.stride[0];
    problem.stride_w = cd.stride[1];
    problem.dil_h = cd.dil[0];
    problem.dil_w = cd.dil[1];
    problem.alpha = alpha_val;
    admit = true;
  } while (false);
  if (!admit) {
    C1NoteForwarded(sym);
    return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnConvolutionBackwardFilter,
                                    handle, alpha, xDesc, x, dyDesc, dy,
                                    convDesc, algo, workSpace,
                                    workSpaceSizeInBytes, beta, dwDesc, dw);
  }
  const auto choice = ResolveStreamChoice(handle);
  const int rc = opencuda::kernels::LaunchC1Wgrad(problem, choice.stream);
  if (rc != 0) {
    ReportLaunchFailure(sym, rc);
    C1NoteForwarded(sym);
    return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnConvolutionBackwardFilter,
                                    handle, alpha, xDesc, x, dyDesc, dy,
                                    convDesc, algo, workSpace,
                                    workSpaceSizeInBytes, beta, dwDesc, dw);
  }
  if (!ReportLocalAndSync(handle, sym, "cudnnConvolutionBackwardFilter")) {
    C1NoteForwarded(sym);
    return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnConvolutionBackwardFilter,
                                    handle, alpha, xDesc, x, dyDesc, dy,
                                    convDesc, algo, workSpace,
                                    workSpaceSizeInBytes, beta, dwDesc, dw);
  }
  return CUDNN_STATUS_SUCCESS;
}
