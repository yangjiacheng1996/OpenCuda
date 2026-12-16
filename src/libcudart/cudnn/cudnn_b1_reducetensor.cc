// OpenCuda · cuDNN · 「自己算 ReduceTensor」的强定义（SA-0139 批 B1）
//
// 任务：T-cudnn-v1-b1-smallops · SA-0139
//
// ── 本文件负责的符号（1 个）────────────────────────────────────────────────────
//
//   cudnnReduceTensor —— 准入到自研 grouped-reduce 内核
//
// ── desc 状态读取（hybrid 正常面；任务书三形态之二）────────────────────────────
//
//   reduceTensor 用 **ReduceTensorDescriptor**（policy：官方持有状态）。本文件
//   **经官方 getter 读** op / compType / nanOpt / indices / indicesType
//   （ResolveAs → 改名副本；不解引用不透明结构、不接管 Create/Destroy）。
//   workspace 尺寸亦**经官方 getter**（cudnnGetReductionWorkspaceSize）问出。
//
// ── 语义 grounding（官方公开头 cudnn_ops.h + SA-0139 值级探针实测，
//    证据链 ~/sa0139/probe_out/reducetensor.out + docs/reports/surface/SA-0139.md）─
//
//   C = α·reduce(A) + β·C（准入 α=1,β=0 → C = reduce(A)）：
//   **轴规则**（探针钉死）：cDesc 与 aDesc **同 rank**；逐维 c==1→归约、
//     c==a→保留；**至少一维被归约**（c==a 全同 → 官方 2000）；c 维 ∉{1,a}→2000；
//     rank 不匹配→2000；rank 3..5 可行；
//   **workspace 强制**（探针钉死）：ws=NULL/0 或尺寸 < 需求 → 官方一律 2000
//     （差 1 字节也拒）；尺寸经 cudnnGetReductionWorkspaceSize 问出（≈ A 字节数）；
//     本内核单遍归约**不用**调用方 workspace，但仍校验其尺寸（不足 → 转发，
//     官方 2000，行为一致）；
//   **op 公式**（逐 op 人工核算钉死）：ADD Σ · MUL Π(含零) · MIN · MAX ·
//     AMAX max|x| · AVG Σ/count · NORM1 Σ|x| · NORM2 sqrt(Σx²) ·
//     MUL_NO_ZEROS Π(非零；**全零组 = 1** 空积)；
//   **nan**（探针钉死）：ADD/MUL/AVG/NORM/MUL_NO_ZEROS 自然传播（nan→nan）；
//     MIN/MAX/AMAX nanOpt=NOT_PROPAGATE → 比较跳过 nan（init FLT_MAX/−FLT_MAX/0，
//     全 nan 组 → init 值）；PROPAGATE → 任一 nan→nan；
//   **indices**：只准入 NO_INDICES（FLATTENED_INDICES 的 indices 计算 + 尺寸
//     契约未钉死 → 转发）；
//   dtype×compType 接受域：(FLOAT,FLOAT) (DOUBLE,DOUBLE) (HALF,FLOAT) → rc=0；
//     (FLOAT,DOUBLE) (DOUBLE,FLOAT) (HALF,HALF) → 3000；BF16/INT8/INT32 →
//     Set 2000 或语义未钉死 → 转发；
//   非连续官方 2000 → 不准入；in-place（C==A）未钉死 → 转发；
//   ⚠️ NULL desc 官方**段错误**（探针 exit 139）→ 不解引用、转发（行为一致）。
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

// (dtype, compType) 接受域（探针钉死）：仅这三组官方 rc=0。
bool ReduceCompTypeAdmitted(int dtype, int comp_type) {
  return (dtype == 0 && comp_type == 0)   // FLOAT / FLOAT
         || (dtype == 1 && comp_type == 1)  // DOUBLE / DOUBLE
         || (dtype == 2 && comp_type == 0);  // HALF / FLOAT
}

bool TryBuildLocalReduce(
    cudnnHandle_t handle, const cudnnReduceTensorDescriptor_t red_desc,
    void* indices, size_t indices_size, void* workspace,
    size_t workspace_size, const void* alpha,
    const cudnnTensorDescriptor_t a_desc, const void* A, const void* beta,
    const cudnnTensorDescriptor_t c_desc, void* C,
    opencuda::kernels::B1ReduceProblem* problem) {
  const int sym = kSymReduceTensor;
  auto reject = [sym](int reason) {
    B1NoteReject(sym, reason);
    return false;
  };

  // ① handle 非空。
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② red_desc 非空（NULL 官方**段错误** → 不解引用、转发；行为一致）。
  if (red_desc == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③ 指针非空（alpha/aDesc/A/beta/cDesc/C；indices/workspace 可空视 desc）。
  if (alpha == nullptr || a_desc == nullptr || A == nullptr ||
      beta == nullptr || c_desc == nullptr || C == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ④ 读 reduce desc（经官方 getter；读不到不猜）。未 Set → op 垃圾 → 枚举拒。
  GetReduceTensorDescriptorFn getter = ResolveGetReduceTensorDescriptor();
  if (getter == nullptr) {
    return reject(kRejectDescGetter);
  }
  cudnnReduceTensorOp_t op = CUDNN_REDUCE_TENSOR_ADD;
  cudnnDataType_t comp_type = CUDNN_DATA_FLOAT;
  cudnnNanPropagation_t nan_opt = CUDNN_NOT_PROPAGATE_NAN;
  cudnnReduceTensorIndices_t indices_mode = CUDNN_REDUCE_TENSOR_NO_INDICES;
  cudnnIndicesType_t indices_type = CUDNN_32BIT_INDICES;
  if (getter(red_desc, &op, &comp_type, &nan_opt, &indices_mode,
             &indices_type) != CUDNN_STATUS_SUCCESS) {
    return reject(kRejectDescGetter);
  }
  // ⑤ op 接受域 0..8。
  const int op_v = static_cast<int>(op);
  if (op_v < 0 || op_v > 8) {
    return reject(kRejectEnumValue);
  }
  // ⑥ indices：只准入 NO_INDICES（FLATTENED_INDICES → 转发）。
  if (static_cast<int>(indices_mode) != 0) {
    return reject(kRejectIndices);
  }
  // ⑦ 张量 desc 快照（A/C）。
  GetTensorNdDescriptorFn tgetter = ResolveGetTensorNdDescriptor();
  TensorSnapshot as, cs;
  if (!ReadTensorSnapshot(tgetter, a_desc, &as) ||
      !ReadTensorSnapshot(tgetter, c_desc, &cs)) {
    return reject(kRejectDescGetter);
  }
  // ⑧ dtype × compType 接受域。
  if (!ReduceCompTypeAdmitted(as.data_type, static_cast<int>(comp_type))) {
    return reject(kRejectDataType);
  }
  // ⑨ rank ∈ {3,4,5} 且 A/C 同 rank。
  if (as.nb_dims < 3 || as.nb_dims > 5 || as.nb_dims != cs.nb_dims) {
    return reject(kRejectRank);
  }
  // ⑩ 连续步长。
  if (!IsContiguous(as) || !IsContiguous(cs)) {
    return reject(kRejectNonContiguous);
  }
  // ⑪ 别名：C 不得别名 A（in-place 未钉死 → 转发）。
  if (C == A) {
    return reject(kRejectAliasing);
  }

  // ⑫ 轴规则 + 组装几何：逐维 c==1→归约、c==a→保留；至少一维归约。
  opencuda::kernels::b1::B1ReduceGeom geom;
  geom.rank = as.nb_dims;
  long long recount = 1;
  int num_reduced = 0;
  for (int d = 0; d < as.nb_dims; ++d) {
    geom.a_dims[d] = as.dims[d];
    geom.c_dims[d] = cs.dims[d];
    // A 连续步长。
    long long stride = 1;
    for (int e = d + 1; e < as.nb_dims; ++e) stride *= as.dims[e];
    geom.a_strides[d] = static_cast<int>(stride);
    if (cs.dims[d] == 1) {
      geom.reduced_dims[num_reduced++] = d;
      recount *= as.dims[d];
    } else if (cs.dims[d] == as.dims[d]) {
      // 保留维。
    } else {
      return reject(kRejectShape);  // c 维 ∉ {1, a}。
    }
  }
  geom.num_reduced = num_reduced;
  if (num_reduced == 0) {
    return reject(kRejectShape);  // 全同形 = 无归约 → 官方 2000。
  }
  geom.recount = recount;

  // ⑬ workspace：经官方 getter 问需求尺寸；不足 → 转发（官方 2000）。
  //    本内核单遍归约不用调用方 workspace，但仍校验尺寸以与官方行为一致。
  GetReductionWorkspaceSizeFn ws_getter = ResolveGetReductionWorkspaceSize();
  if (ws_getter == nullptr) {
    return reject(kRejectDescGetter);
  }
  size_t required = 0;
  if (ws_getter(handle, red_desc, a_desc, c_desc, &required) !=
      CUDNN_STATUS_SUCCESS) {
    return reject(kRejectDescGetter);
  }
  if (required > 0 &&
      (workspace == nullptr || workspace_size < required)) {
    return reject(kRejectWorkspace);
  }

  // ⑭ α=1 ∧ β=0。
  double alpha_val = 0, beta_val = 0;
  if (!ReadScalarAsDouble(alpha, as.data_type, &alpha_val) ||
      !ReadScalarAsDouble(beta, as.data_type, &beta_val)) {
    return reject(kRejectAlphaBeta);
  }
  if (alpha_val != 1.0 || beta_val != 0.0) {
    return reject(kRejectAlphaBeta);
  }

  // ⑮ 输出元素总数（Π c_dims）。
  long long total_out = 1;
  for (int d = 0; d < as.nb_dims; ++d) total_out *= cs.dims[d];
  if (total_out <= 0) {
    return reject(kRejectShape);
  }

  // ── 组装 ───────────────────────────────────────────────────────────────────
  problem->A = A;
  problem->C = C;
  problem->dtype = as.data_type;
  problem->op = op_v;
  problem->nanopt = static_cast<int>(nan_opt);
  problem->geom = geom;
  problem->total_out = total_out;
  return true;
}

bool LaunchAndReportReduce(const opencuda::kernels::B1ReduceProblem& problem,
                           cudnnHandle_t handle) {
  const auto choice = ResolveStreamChoice(handle);
  const int rc =
      opencuda::kernels::LaunchB1ReduceTensor(problem, choice.stream);
  if (rc == opencuda::kernels::kSB1NoContext) {
    B1NoteReject(kSymReduceTensor, kRejectLaunchNoContext);
    return false;
  }
  if (rc != 0) {
    B1NoteFail(kSymReduceTensor);
    return false;
  }
  if (choice.need_sync) {
    const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
    if (sync_rc != 0) {
      B1NoteFail(kSymReduceTensor);
      return false;
    }
  }
  opencuda::forward::RecordCall("cudnn", "cudnnReduceTensor",
                                /*forwarded=*/false);
  B1NoteLocal(kSymReduceTensor);
  return true;
}

}  // namespace

// ── cudnnReduceTensor ─────────────────────────────────────────────────────────
extern "C" cudnnStatus_t cudnnReduceTensor(cudnnHandle_t handle, const cudnnReduceTensorDescriptor_t reduceTensorDesc, void *indices, size_t indicesSizeInBytes, void *workspace, size_t workspaceSizeInBytes, const void *alpha, const cudnnTensorDescriptor_t aDesc, const void *A, const void *beta, const cudnnTensorDescriptor_t cDesc, void *C) {
  opencuda::kernels::B1ReduceProblem problem;
  if (TryBuildLocalReduce(handle, reduceTensorDesc, indices,
                          indicesSizeInBytes, workspace, workspaceSizeInBytes,
                          alpha, aDesc, A, beta, cDesc, C, &problem) &&
      LaunchAndReportReduce(problem, handle)) {
    return CUDNN_STATUS_SUCCESS;
  }
  B1NoteForwarded(kSymReduceTensor);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnReduceTensor, handle,
                                  reduceTensorDesc, indices,
                                  indicesSizeInBytes, workspace,
                                  workspaceSizeInBytes, alpha, aDesc, A, beta,
                                  cDesc, C);
}
