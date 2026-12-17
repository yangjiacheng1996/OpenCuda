// OpenCuda · cuDNN · legacy CTC 损失族 —— 共享准入 + 本地执行
//（SA-0148 · T-cudnn-v1-xl-ctc · 内部头，不导出）
//
// 任务：T-cudnn-v1-xl-ctc
//
// 实现文件（cudnn_ctc_loss.cc / cudnn_ctc_loss_v8.cc）共用的：
//   * 官方 getter 解析与快照（复用 cudnn_b1_common.h 的 ResolveStreamChoice /
//     GetTensorNdDescriptor / ReadTensorSnapshot —— **不解引用**官方不透明结构，
//     读不到不猜 → 转发）；
//   * CTC 损失 desc 快照（cudnnGetCTCLossDescriptor_v9 经 ResolveAs 官方路径 ——
//     P1 探针钉死四档 getter 全回显 → hybrid 准入，沿 MHA attnDesc 判例）；
//   * 本地路径准入构建器（TryBuildLocalCtc —— 判据顺序 = 拒绝原因枚举顺序，
//     首个拒绝即计数）+ 本地执行器（RunLocalCtc —— 流三态判据 + 入队 +
//     兜底同步 + RecordCall false）。
//
// ── hybrid 正常面（任务书：desc getter 读取 = 正常面非 EP）────────────────────
//
//   本地路径消费的官方状态全部经公开 getter 读：
//     * cudnnGetCTCLossDescriptor_v9（compType/normMode/ctcGradMode/maxLabelLength）；
//     * cudnnGetTensorNdDescriptor ×2（probsDesc/gradientsDesc 的 dtype/dims/strides）；
//     * cudnnGetCTCLossWorkspaceSize{,_v8}（官方 ws 需求 —— 引擎内部启发式，
//       full_surface 注记钉「不可本地复现」→ 查询官方值作准入上界，不猜布局）。
//
// ── 语义 grounding（SA-0148 探针全表见 docs/reports/surface/SA-0148.md）──────
//
//   公式 / 自动机 / blank=0 / 折叠序 / 梯度修正项 / OOB / 写入域 —— 全部见
//   ctc_launcher.h 文件头（探针钉死条目逐条标注）。v1 准入域见
//   cudnn_ctc_admit_stats.h 文件头。
//
// ── v8 vs legacy ─────────────────────────────────────────────────────────────
//
//   v8 = legacy 语义 + labels/lengths 在设备；探针钉死有效输入下 cost/grads
//   与 legacy bitwise 一致。门控对 v8 做 D2H 校验（CtcMemcpyDtoH；失败 → 拒绝
//   → 转发 —— 无上下文/图捕获场景天然走转发），内核直读调用方设备数组。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_CTC_COMMON_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_CTC_COMMON_H_

#include <cudnn.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "forward/forward_dispatch.h"
#include "kernels/ctc_launcher.h"
#include "kernels/im2col_launcher.h"  // 只用其中的 SynchronizeStream（兜底同步）
#include "libcudart/cudnn/cudnn_b1_common.h"
#include "libcudart/cudnn/cudnn_ctc_admit_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace opencuda {
namespace cudnn {
namespace ctc {

using namespace opencuda::cudnn::b1;  // ResolveStreamChoice 等

// RecordCall 用的符号名（= 官方符号名）。
inline const char* CtcForwardSymbolName(int sym) {
  return CtcSymbolName(sym);
}

// 公共执行尾：兜底同步 + RecordCall(false) + NoteLocal。
// 返回 true = 本地完成；false = 调用方应转发（已计数）。
inline bool FinishCtc(int sym, const opencuda::cudnn::StreamChoice& choice,
                      int launch_rc) {
  if (launch_rc == 0) {
    if (choice.need_sync) {
      const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
      if (sync_rc != 0) {
        CtcNoteFail(sym);
        return false;
      }
    }
    opencuda::forward::RecordCall("cudnn", CtcForwardSymbolName(sym),
                                  /*forwarded=*/false);
    CtcNoteLocal(sym);
    return true;
  }
  if (launch_rc == opencuda::kernels::kCtcNoContext) {
    CtcNoteReject(sym, kRejectLaunchNoContext);
  } else {
    CtcNoteFail(sym);
  }
  return false;
}

// ════════════════════════════════════════════════════════════════════════════
// 官方 getter 解析（ResolveAs → 改名副本；CUDNN_DEPRECATED 声明取指针类型
// 不触发 -Wdeprecated-declarations —— b1/mha 同款，本环境零警告实证）
// ════════════════════════════════════════════════════════════════════════════

using GetCtcDescV9Fn = decltype(&::cudnnGetCTCLossDescriptor_v9);
using GetCtcWsSizeFn = decltype(&::cudnnGetCTCLossWorkspaceSize);
using GetCtcWsSizeV8Fn = decltype(&::cudnnGetCTCLossWorkspaceSize_v8);

inline GetCtcDescV9Fn ResolveGetCtcDescV9() {
  return opencuda::forward::ResolveAs<GetCtcDescV9Fn>(
      "cudnnGetCTCLossDescriptor_v9", "cudnn");
}
inline GetCtcWsSizeFn ResolveGetCtcWsSize() {
  return opencuda::forward::ResolveAs<GetCtcWsSizeFn>(
      "cudnnGetCTCLossWorkspaceSize", "cudnn");
}
inline GetCtcWsSizeV8Fn ResolveGetCtcWsSizeV8() {
  return opencuda::forward::ResolveAs<GetCtcWsSizeV8Fn>(
      "cudnnGetCTCLossWorkspaceSize_v8", "cudnn");
}

// ════════════════════════════════════════════════════════════════════════════
// 快照
// ════════════════════════════════════════════════════════════════════════════

struct CtcDescSnapshot {
  int compType = -1;
  int normMode = -1;
  int ctcGradMode = -1;
  int maxLabelLength = -1;
};

inline bool ReadCtcDescSnapshot(GetCtcDescV9Fn getter,
                                const cudnnCTCLossDescriptor_t desc,
                                CtcDescSnapshot* out) {
  if (getter == nullptr || desc == nullptr) {
    return false;
  }
  cudnnDataType_t ct = CUDNN_DATA_FLOAT;
  cudnnLossNormalizationMode_t nm = CUDNN_LOSS_NORMALIZATION_NONE;
  cudnnCTCGradMode_t gm = CUDNN_CTC_ZERO_OOB_GRADIENTS;
  int ml = -1;
  const cudnnStatus_t rc = getter(desc, &ct, &nm, &gm, &ml);
  if (rc != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->compType = static_cast<int>(ct);
  out->normMode = static_cast<int>(nm);
  out->ctcGradMode = static_cast<int>(gm);
  out->maxLabelLength = ml;
  return true;
}

// minLen(y) = U + 相邻重复对数（OOB 判据 —— fx6/fx7 + oob fixture 钉死：
// 非 2U-1）。重复标签的边界必须由 blank 标记 → 每对相邻重复至少多 1 步。
inline int CtcMinLabelLen(const int* labels, int offset, int U) {
  int minLen = U;
  for (int i = 1; i < U; ++i) {
    if (labels[offset + i] == labels[offset + i - 1]) ++minLen;
  }
  return minLen;
}

// ════════════════════════════════════════════════════════════════════════════
// 准入构建器（判据顺序 = RejectReason 枚举顺序；首个拒绝即计数）
// ════════════════════════════════════════════════════════════════════════════

// 公共校验核（legacy/v8 共用；标签源已由调用方落到 host 缓冲 hostLabels/
// hostLabelLengths/hostInputLengths —— legacy 直读调用方 host 数组，v8 经 D2H）。
// 返回 true = 准入通过（problem 已填全 —— 含 alphaWs = workspace + stageBytes、
// labelsCount = Σ labelLengths）。
inline bool CheckCtcAdmitCore(
    int sym, cudnnHandle_t handle, const cudnnCTCLossDescriptor_t ctcLossDesc,
    const cudnnTensorDescriptor_t probsDesc, const void* probs, void* costs,
    const cudnnTensorDescriptor_t gradientsDesc, void* gradients, int algo,
    void* workspace, size_t workSpaceSizeInBytes, const int* hostLabels,
    const int* hostLabelLengths, const int* hostInputLengths,
    bool legacyLabels, opencuda::kernels::CtcLossProblem* problem) {
  auto reject = [sym](int reason) {
    CtcNoteReject(sym, reason);
    return false;
  };
  // ① handle。
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 必需指针（官方对 NULL 的行为钉死：handle/probsDesc/ctcLossDesc → 段错误；
  //    probs/costs → rc=0 + 上下文损坏 —— 崩溃路径天然走转发，红线 D）。
  //    gradients 可空（cost-only）—— 配对在 ③ 检。
  if (ctcLossDesc == nullptr || probsDesc == nullptr || probs == nullptr ||
      costs == nullptr || hostLabels == nullptr || hostLabelLengths == nullptr ||
      hostInputLengths == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③ gradients 配对：gradients ≠ NULL 时 gradientsDesc 必须 ≠ NULL（无 desc
  //    无法写梯度）。gradients == NULL → cost-only（gDesc 任意 —— 官方实测
  //    (gDesc≠NULL, g=NULL) → rc=0 = cost-only，SA-0148 诊断钉死）。
  //    (gDesc=NULL, g≠NULL) 官方段错误（fail6 探针）→ 拒绝 → 转发忠实。
  if (gradients != nullptr && gradientsDesc == nullptr) {
    return reject(kRejectGradPair);
  }
  // ④ 描述符快照（官方 getter；读不到不猜）。
  GetCtcDescV9Fn getCtc = ResolveGetCtcDescV9();
  GetTensorNdDescriptorFn getNd = ResolveGetTensorNdDescriptor();
  CtcDescSnapshot ds;
  TensorSnapshot ps, gs;
  if (!ReadCtcDescSnapshot(getCtc, ctcLossDesc, &ds) ||
      !ReadTensorSnapshot(getNd, probsDesc, &ps)) {
    return reject(kRejectDescGetter);
  }
  if (gradientsDesc != nullptr && !ReadTensorSnapshot(getNd, gradientsDesc, &gs)) {
    return reject(kRejectDescGetter);
  }
  // ⑤ dtype：全 FLOAT（DOUBLE/HALF 官方 2000 —— dt 探针）。
  if (ps.data_type != CUDNN_DATA_FLOAT ||
      (gradientsDesc != nullptr && gs.data_type != CUDNN_DATA_FLOAT)) {
    return reject(kRejectDataType);
  }
  // ⑥ rank：恒 3（官方 2000 —— rank 探针）。
  if (ps.nb_dims != 3 || (gradientsDesc != nullptr && gs.nb_dims != 3)) {
    return reject(kRejectRank);
  }
  // ⑦ 布局：连续 [N·A, A, 1]（strided desc 官方尊重 strides —— strided 探针 ——
  //    但 v1 只收连续）。
  const int T = ps.dims[0];
  const int N = ps.dims[1];
  const int A = ps.dims[2];
  const int expStr0 = N * A;
  const int expStr1 = A;
  const int expStr2 = 1;
  if (ps.strides[0] != expStr0 || ps.strides[1] != expStr1 ||
      ps.strides[2] != expStr2) {
    return reject(kRejectLayout);
  }
  if (gradientsDesc != nullptr &&
      (gs.dims[0] != T || gs.dims[1] != N || gs.dims[2] != A ||
       gs.strides[0] != expStr0 || gs.strides[1] != expStr1 ||
       gs.strides[2] != expStr2)) {
    return reject(kRejectLayout);
  }
  // ⑧ compType = FLOAT（只探过 FLOAT）。
  if (ds.compType != CUDNN_DATA_FLOAT) {
    return reject(kRejectCompType);
  }
  // ⑨ normMode ∈ {NONE, SOFTMAX}；ctcGradMode ∈ {ZERO, SKIP}（OOB 已拒 →
  //    gradMode 实际不影响本地路径；越界值仍拒 —— 官方校验面未探，保守）。
  if (ds.normMode != CUDNN_LOSS_NORMALIZATION_NONE &&
      ds.normMode != CUDNN_LOSS_NORMALIZATION_SOFTMAX) {
    return reject(kRejectNormMode);
  }
  if (ds.ctcGradMode != CUDNN_CTC_ZERO_OOB_GRADIENTS &&
      ds.ctcGradMode != CUDNN_CTC_SKIP_OOB_GRADIENTS) {
    return reject(kRejectNormMode);
  }
  // ⑩ algo ∈ {0, 1}（algo=7 官方 3000 —— fail5 探针）。
  if (algo != CUDNN_CTC_LOSS_ALGO_DETERMINISTIC &&
      algo != CUDNN_CTC_LOSS_ALGO_NON_DETERMINISTIC) {
    return reject(kRejectAlgo);
  }
  // ⑪ 形状 / 域。
  int Umax = 0;
  size_t labelsCount = 0;
  for (int n = 0; n < N; ++n) {
    const int U = hostLabelLengths[n];
    const int L = hostInputLengths[n];
    if (U < 1) {
      return reject(kRejectShape);  // U=0 规则破坏（fx8 探针）
    }
    if (L < 1 || L > T) {
      return reject(kRejectShape);  // L=0 官方行为不一致（fx9 5003 / fail11 rc=0）
    }
    if (U > Umax) Umax = U;
    labelsCount += static_cast<size_t>(U);
  }
  if (T < 1 || T > opencuda::kernels::kCtcMaxT || N < 1 ||
      N > opencuda::kernels::kCtcMaxBatch || A < 2 ||
      A > opencuda::kernels::kCtcMaxAlpha || Umax > opencuda::kernels::kCtcMaxU ||
      static_cast<long long>(N) * Umax > opencuda::kernels::kCtcMaxTotalLabels) {
    return reject(kRejectShape);
  }
  // ⑫ 标签 ∈ [1, A-1]（blank=0 → 标签含 0 = 无效输入 —— n1b 探针官方行为
  //    钉不死；label ≥ A 官方不校验 —— fail13 探针 → 一律拒绝转发）。
  {
    int off = 0;
    for (int n = 0; n < N; ++n) {
      const int U = hostLabelLengths[n];
      for (int i = 0; i < U; ++i) {
        const int lab = hostLabels[off + i];
        if (lab < 1 || lab > A - 1) {
          return reject(kRejectLabels);
        }
      }
      off += U;
    }
  }
  // ⑬ OOB：L ≥ minLen(y)（fx6/fx7 官方 cost=0/grads 零或跳过 —— 本地 v1 不
  //    处理 OOB → 转发忠实）。
  {
    int off = 0;
    for (int n = 0; n < N; ++n) {
      const int U = hostLabelLengths[n];
      const int L = hostInputLengths[n];
      if (L < CtcMinLabelLen(hostLabels, off, U)) {
        return reject(kRejectOob);
      }
      off += U;
    }
  }
  // ⑭ workspace：非空 + ≥ max(官方报告值, 本地需求)（官方校验 ws —— wssmall
  //    探针 2000；官方 ws 是引擎内部启发式 → 查询官方值，不猜）。
  if (workspace == nullptr) {
    return reject(kRejectWorkspace);
  }
  opencuda::kernels::CtcConfig& cfg = problem->cfg;
  cfg.N = N;
  cfg.T = T;
  cfg.A = A;
  cfg.Umax = Umax;
  cfg.Smax = 2 * Umax + 1;
  cfg.logSpace = (ds.normMode == CUDNN_LOSS_NORMALIZATION_SOFTMAX) ? 1 : 0;
  cfg.wantGrad = (gradients != nullptr) ? 1 : 0;
  cfg.probs = static_cast<const float*>(probs);
  cfg.costs = static_cast<float*>(costs);
  cfg.grads = static_cast<float*>(gradients);
  cfg.alphaWs = nullptr;  // 启动器/调用方按 workspace 基址 + stageBytes 填
  cfg.labelsDev = nullptr;
  cfg.labelLengthsDev = nullptr;
  cfg.inputLengthsDev = nullptr;
  problem->legacyLabels = legacyLabels;
  problem->hostLabels = hostLabels;
  problem->hostLabelLengths = hostLabelLengths;
  problem->hostInputLengths = hostInputLengths;
  problem->labelsCount = labelsCount;
  problem->stageBytes = legacyLabels
                            ? ((static_cast<size_t>(N) * Umax * sizeof(int) +
                                2 * static_cast<size_t>(N) * sizeof(int) + 15) &
                               ~static_cast<size_t>(15))
                            : 0;
  // alpha 存储基址 = workspace + stageBytes（启动器/内核按此消费）。
  cfg.alphaWs = reinterpret_cast<float*>(
      reinterpret_cast<char*>(workspace) + problem->stageBytes);
  size_t wsNeed = 0;
  if (!opencuda::kernels::CtcWorkspaceBytes(cfg, legacyLabels, &wsNeed)) {
    return reject(kRejectWorkspace);
  }
  problem->alphaBytes = wsNeed - problem->stageBytes;
  // 官方 ws 需求查询。
  size_t wsOfficial = 0;
  bool wsQueryOk = false;
  if (legacyLabels) {
    GetCtcWsSizeFn getWs = ResolveGetCtcWsSize();
    if (getWs != nullptr) {
      const cudnnStatus_t rc = getWs(
          handle, probsDesc, gradientsDesc, hostLabels, hostLabelLengths,
          hostInputLengths, static_cast<cudnnCTCLossAlgo_t>(algo), ctcLossDesc,
          &wsOfficial);
      wsQueryOk = (rc == CUDNN_STATUS_SUCCESS);
    }
  } else {
    GetCtcWsSizeV8Fn getWs = ResolveGetCtcWsSizeV8();
    if (getWs != nullptr) {
      const cudnnStatus_t rc = getWs(handle,
                                     static_cast<cudnnCTCLossAlgo_t>(algo),
                                     ctcLossDesc, probsDesc, gradientsDesc,
                                     &wsOfficial);
      wsQueryOk = (rc == CUDNN_STATUS_SUCCESS);
    }
  }
  if (!wsQueryOk) {
    return reject(kRejectWorkspace);  // 查不到官方需求 → 保守拒绝
  }
  const size_t wsFloor =
      wsOfficial > wsNeed ? wsOfficial : wsNeed;
  if (workSpaceSizeInBytes < wsFloor) {
    return reject(kRejectWorkspace);
  }
  return true;
}

// legacy 准入（cudnnCTCLoss）。
inline bool TryBuildLocalCtcLoss(
    int sym, cudnnHandle_t handle, const cudnnTensorDescriptor_t probsDesc,
    const void* probs, const int hostLabels[], const int hostLabelLengths[],
    const int hostInputLengths[], void* costs,
    const cudnnTensorDescriptor_t gradientsDesc, void* gradients, int algo,
    cudnnCTCLossDescriptor_t ctcLossDesc, void* workspace,
    size_t workSpaceSizeInBytes, opencuda::kernels::CtcLossProblem* problem) {
  return CheckCtcAdmitCore(sym, handle, ctcLossDesc, probsDesc, probs, costs,
                           gradientsDesc, gradients, algo, workspace,
                           workSpaceSizeInBytes, hostLabels, hostLabelLengths,
                           hostInputLengths, /*legacyLabels=*/true, problem);
}

// v8 准入（cudnnCTCLoss_v8）：labels/lengths 在设备 → D2H 校验后内核直读
// 调用方设备数组。D2H 失败（无上下文/图捕获）→ 拒绝 → 转发。
inline bool TryBuildLocalCtcLossV8(
    int sym, cudnnHandle_t handle, int algo,
    cudnnCTCLossDescriptor_t ctcLossDesc, const cudnnTensorDescriptor_t probsDesc,
    const void* probs, const int devLabels[], const int devLabelLengths[],
    const int devInputLengths[], void* costs,
    const cudnnTensorDescriptor_t gradientsDesc, void* gradients,
    size_t workSpaceSizeInBytes, void* workspace,
    opencuda::kernels::CtcLossProblem* problem) {
  if (handle == nullptr || ctcLossDesc == nullptr || probsDesc == nullptr ||
      probs == nullptr || costs == nullptr || devLabels == nullptr ||
      devLabelLengths == nullptr || devInputLengths == nullptr) {
    CtcNoteReject(sym, kRejectNullPointer);
    return false;
  }
  // 先读 desc 拿 N/Umax 上界（D2H 缓冲 sizing）—— 读不到 → 拒绝。
  GetCtcDescV9Fn getCtc = ResolveGetCtcDescV9();
  GetTensorNdDescriptorFn getNd = ResolveGetTensorNdDescriptor();
  CtcDescSnapshot ds;
  TensorSnapshot ps;
  if (!ReadCtcDescSnapshot(getCtc, ctcLossDesc, &ds) ||
      !ReadTensorSnapshot(getNd, probsDesc, &ps)) {
    CtcNoteReject(sym, kRejectDescGetter);
    return false;
  }
  if (ps.nb_dims != 3) {
    CtcNoteReject(sym, kRejectRank);
    return false;
  }
  const int N = ps.dims[1];
  if (N < 1 || N > opencuda::kernels::kCtcMaxBatch) {
    CtcNoteReject(sym, kRejectShape);
    return false;
  }
  // D2H labelLengths（先拿 Umax）→ D2H labels/inputLengths。
  // 缓冲：labelLengths[N] + inputLengths[N] + labels[N·kCtcMaxU 上限防御]。
  // Umax 上界 = kCtcMaxU（核内 ⑪ 再核）→ labels 缓冲 N·kCtcMaxU 可能超大
  // （64·255·4 = 65KB 栈）→ 改用两段式：先 D2H lengths 拿真实 Umax，再按
  // N·Umax 分配（堆，防御性 —— 失败拒绝）。
  std::vector<int> hLabelLengths(static_cast<size_t>(N));
  std::vector<int> hInputLengths(static_cast<size_t>(N));
  if (opencuda::kernels::CtcMemcpyDtoH(hLabelLengths.data(), devLabelLengths,
                                       static_cast<size_t>(N) * sizeof(int)) != 0 ||
      opencuda::kernels::CtcMemcpyDtoH(hInputLengths.data(), devInputLengths,
                                       static_cast<size_t>(N) * sizeof(int)) != 0) {
    CtcNoteReject(sym, kRejectLaunchNoContext);  // D2H 失败（无上下文等）
    return false;
  }
  int Umax = 0;
  size_t labelsCount = 0;
  for (int n = 0; n < N; ++n) {
    const int U = hLabelLengths[n];
    if (U < 0 || U > opencuda::kernels::kCtcMaxU) {
      CtcNoteReject(sym, kRejectShape);
      return false;
    }
    if (U > Umax) Umax = U;
    labelsCount += static_cast<size_t>(U < 0 ? 0 : U);
  }
  if (labelsCount > static_cast<size_t>(opencuda::kernels::kCtcMaxTotalLabels)) {
    CtcNoteReject(sym, kRejectShape);
    return false;
  }
  std::vector<int> hLabels(labelsCount ? labelsCount : 1);
  if (labelsCount > 0 &&
      opencuda::kernels::CtcMemcpyDtoH(hLabels.data(), devLabels,
                                       labelsCount * sizeof(int)) != 0) {
    CtcNoteReject(sym, kRejectLaunchNoContext);
    return false;
  }
  // 核（host 校验用 D2H 副本；内核读调用方设备数组 —— cfg 由本函数置换）。
  const bool ok = CheckCtcAdmitCore(
      sym, handle, ctcLossDesc, probsDesc, probs, costs, gradientsDesc,
      gradients, algo, workspace, workSpaceSizeInBytes, hLabels.data(),
      hLabelLengths.data(), hInputLengths.data(), /*legacyLabels=*/false,
      problem);
  if (ok) {
    // v8：内核直读调用方设备数组（不走 workspace 暂存；stageBytes=0 →
    // alphaWs = workspace 基址，核内已填）。
    problem->cfg.labelsDev = devLabels;
    problem->cfg.labelLengthsDev = devLabelLengths;
    problem->cfg.inputLengthsDev = devInputLengths;
  }
  return ok;
}

// 本地执行（流三态 + 入队 + 兜底同步 + 打点）。alphaWs 由 entry 在调用前填
// （= workspace 基址 + stageBytes）。
inline bool RunLocalCtc(int sym, const opencuda::cudnn::StreamChoice& choice,
                        opencuda::kernels::CtcLossProblem* problem) {
  const int rc = opencuda::kernels::LaunchCtcLoss(*problem, choice.stream);
  return FinishCtc(sym, choice, rc);
}

}  // namespace ctc
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_CTC_COMMON_H_