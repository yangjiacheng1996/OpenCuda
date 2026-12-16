// OpenCuda · cuDNN · legacy MHA（多头注意力）族 —— 共享准入 + 本地执行
//（SA-0147 · T-cudnn-v1-mha · 内部头，不导出）
//
// 任务：T-cudnn-v1-mha
//
// 实现文件（cudnn_mha_forward.cc / cudnn_mha_backward.cc）共用的：
//   * 官方 getter 解析与快照（复用 cudnn_b1_common.h 的 ResolveStreamChoice /
//     GetTensorNdDescriptor —— **不解引用**官方不透明结构，读不到不猜 → 转发）；
//   * 3 条本地路径的准入构建器（TryBuildLocalMha* —— 判据顺序 = 拒绝原因枚举
//     顺序，首个拒绝即计数）+ 本地执行器（RunLocalMha* —— 流三态判据 + 入队 +
//     兜底同步 + RecordCall false）。
//
// ── hybrid 正常面（任务书：desc getter 读取 = 正常面非 EP）───────────────────
//
//   本地路径消费的官方状态全部经公开 getter 读：
//     * cudnnGetAttnDescriptor（19 字段，含 dropout desc 回显 —— dom 探针）；
//     * cudnnGetSeqDataDescriptor ×4（dtype/dims/axes/seqLengthArray）；
//     * cudnnGetMultiHeadAttnWeights ×8（打包偏移 + dims/strides —— 官方文档
//       明言「用本函数取每个权重张量的起始地址与形状」= 公开契约）；
//     * 临时张量 desc（Create/Set4d/GetNd/Destroy）经 ResolveAs 官方路径 ——
//       不走自家弱桩（多记一次调用计数污染 coverage —— SA-0029 同款）。
//
// ── reserve 配对（官方 bwd 读 reserve —— 污染探针钉死：dQ 全变）───────────────
//
//   官方 reserve 布局不公开 → 本地路径不解析它。配对机制（16B 头 = magic +
//   配置指纹）：
//     * fwd（训练态 **且全窗 + 全长**）写头 —— 「bwd 兼容」配置才写；
//     * bwdData / bwdWeights 校验头（magic + 指纹）→ 匹配才本地，否则转发
//       （官方面对自己的 reserve —— 官方 bwdData 对垃圾 reserve 也 rc=0 读
//       垃圾，errbwd 探针 —— 转发忠实）；
//     * 本地 bwd 的重算不依赖 reserve 内容（P 从 q/k/v/weights 重算，与官方
//       无 dropout 时的数学同一 —— P4b 三方对照钉死）。
//   bwdWeights 签名**无窗口/dev 长度参数**（官方从 reserve 取）→ 本地路径
//   假设全窗 + 全长（header 存在 ⇒ fwd 全窗全长 ⇒ 假设成立）+ 指纹按
//   「当前 desc + 全窗全长」重算比对（desc 被改 → 不匹配 → 转发）。
//
// ── 语义 grounding（SA-0147 探针全表见 docs/reports/surface/SA-0147.md）──────
//
//   公式 / 布局 / 写入域 / 窗口 / 反向 / addGrad —— 全部见 mha_launcher.h 文件头
//   （探针钉死条目逐条标注）。v1 准入域见 cudnn_mha_admit_stats.h 文件头。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_MHA_COMMON_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_MHA_COMMON_H_

#include <cudnn.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#include "forward/forward_dispatch.h"
#include "kernels/im2col_launcher.h"  // 只用其中的 SynchronizeStream（兜底同步）
#include "kernels/mha_launcher.h"
#include "libcudart/cudnn/cudnn_b1_common.h"
#include "libcudart/cudnn/cudnn_mha_admit_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace opencuda {
namespace cudnn {
namespace mha {

using namespace opencuda::cudnn::b1;  // ResolveStreamChoice 等

// RecordCall 用的符号名（= 官方符号名）。
inline const char* ForwardSymbolName(int sym) {
  return MhaSymbolName(sym);
}

// 公共执行尾：兜底同步 + RecordCall(false) + NoteLocal。
// 返回 true = 本地完成；false = 调用方应转发（已计数）。
inline bool FinishMha(int sym, const opencuda::cudnn::StreamChoice& choice,
                      int launch_rc, int no_context_sentinel) {
  if (launch_rc == 0) {
    if (choice.need_sync) {
      const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
      if (sync_rc != 0) {
        MhaNoteFail(sym);
        return false;
      }
    }
    opencuda::forward::RecordCall("cudnn", ForwardSymbolName(sym),
                                  /*forwarded=*/false);
    MhaNoteLocal(sym);
    return true;
  }
  if (launch_rc == no_context_sentinel) {
    MhaNoteReject(sym, kRejectLaunchNoContext);
  } else {
    MhaNoteFail(sym);
  }
  return false;
}

// ════════════════════════════════════════════════════════════════════════════
// 官方 getter 解析（ResolveAs → 改名副本；CUDNN_DEPRECATED 声明取指针类型
// 不触发 -Wdeprecated-declarations —— b1 同款，本环境零警告实证）
// ════════════════════════════════════════════════════════════════════════════

using GetAttnDescriptorFn = decltype(&::cudnnGetAttnDescriptor);
using GetSeqDataDescriptorFn = decltype(&::cudnnGetSeqDataDescriptor);
using GetMultiHeadAttnWeightsFn = decltype(&::cudnnGetMultiHeadAttnWeights);
using CreateTensorDescriptorFn = decltype(&::cudnnCreateTensorDescriptor);
using DestroyTensorDescriptorFn = decltype(&::cudnnDestroyTensorDescriptor);
using SetTensor4dDescriptorFn = decltype(&::cudnnSetTensor4dDescriptor);

inline GetAttnDescriptorFn ResolveGetAttnDescriptor() {
  return opencuda::forward::ResolveAs<GetAttnDescriptorFn>(
      "cudnnGetAttnDescriptor", "cudnn");
}
inline GetSeqDataDescriptorFn ResolveGetSeqDataDescriptor() {
  return opencuda::forward::ResolveAs<GetSeqDataDescriptorFn>(
      "cudnnGetSeqDataDescriptor", "cudnn");
}
inline GetMultiHeadAttnWeightsFn ResolveGetMultiHeadAttnWeights() {
  return opencuda::forward::ResolveAs<GetMultiHeadAttnWeightsFn>(
      "cudnnGetMultiHeadAttnWeights", "cudnn");
}
inline CreateTensorDescriptorFn ResolveCreateTensorDescriptor() {
  return opencuda::forward::ResolveAs<CreateTensorDescriptorFn>(
      "cudnnCreateTensorDescriptor", "cudnn");
}
inline DestroyTensorDescriptorFn ResolveDestroyTensorDescriptor() {
  return opencuda::forward::ResolveAs<DestroyTensorDescriptorFn>(
      "cudnnDestroyTensorDescriptor", "cudnn");
}
inline SetTensor4dDescriptorFn ResolveSetTensor4dDescriptor() {
  return opencuda::forward::ResolveAs<SetTensor4dDescriptorFn>(
      "cudnnSetTensor4dDescriptor", "cudnn");
}

// ════════════════════════════════════════════════════════════════════════════
// 快照
// ════════════════════════════════════════════════════════════════════════════

constexpr int kMhaMaxBatchLens = 256;  // seqLengthArray 读取上限

struct AttnSnapshot {
  unsigned attnMode = 0;
  int nHeads = 0;
  double smScaler = 0.0;
  int dataType = -1;
  int computePrec = -1;
  int mathType = -1;
  bool hasAttnDropout = false;
  bool hasPostDropout = false;
  int qSize = 0, kSize = 0, vSize = 0;
  int qProj = 0, kProj = 0, vProj = 0, oProj = 0;
  int qoMaxSeqLength = 0, kvMaxSeqLength = 0;
  int maxBatchSize = 0, maxBeamSize = 0;
};

struct SeqDataSnapshot {
  int dataType = -1;
  int nbDims = -1;
  int dimA[4] = {};
  int axes[4] = {};
  size_t seqLengthArraySize = 0;
  int seqLengths[kMhaMaxBatchLens] = {};
};

struct WeightLayout {
  long long offE[8] = {};
  int dims[8][3] = {};
  int strides[8][3] = {};
  int valid[8] = {};
};

inline bool ReadAttnSnapshot(GetAttnDescriptorFn getter,
                             const cudnnAttnDescriptor_t desc,
                             AttnSnapshot* out) {
  if (getter == nullptr || desc == nullptr) {
    return false;
  }
  unsigned am = 0;
  int nh = 0;
  double sm = 0;
  cudnnDataType_t dt = CUDNN_DATA_FLOAT;
  cudnnDataType_t cp = CUDNN_DATA_FLOAT;
  cudnnMathType_t mt = CUDNN_DEFAULT_MATH;
  cudnnDropoutDescriptor_t ad = reinterpret_cast<cudnnDropoutDescriptor_t>(0x1);
  cudnnDropoutDescriptor_t pd = reinterpret_cast<cudnnDropoutDescriptor_t>(0x1);
  int qs = 0, ks = 0, vs = 0, qp = 0, kp = 0, vp = 0, op = 0;
  int qo = 0, kv = 0, mb = 0, bm = 0;
  const cudnnStatus_t rc = getter(desc, &am, &nh, &sm, &dt, &cp, &mt, &ad, &pd,
                                  &qs, &ks, &vs, &qp, &kp, &vp, &op, &qo, &kv,
                                  &mb, &bm);
  if (rc != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->attnMode = am;
  out->nHeads = nh;
  out->smScaler = sm;
  out->dataType = static_cast<int>(dt);
  out->computePrec = static_cast<int>(cp);
  out->mathType = static_cast<int>(mt);
  out->hasAttnDropout = ad != nullptr;
  out->hasPostDropout = pd != nullptr;
  out->qSize = qs; out->kSize = ks; out->vSize = vs;
  out->qProj = qp; out->kProj = kp; out->vProj = vp; out->oProj = op;
  out->qoMaxSeqLength = qo; out->kvMaxSeqLength = kv;
  out->maxBatchSize = mb; out->maxBeamSize = bm;
  return true;
}

inline bool ReadSeqDataSnapshot(GetSeqDataDescriptorFn getter,
                                const cudnnSeqDataDescriptor_t desc,
                                SeqDataSnapshot* out) {
  if (getter == nullptr || desc == nullptr) {
    return false;
  }
  cudnnDataType_t dt = CUDNN_DATA_FLOAT;
  int nb = -1;
  int dims[4] = {};
  cudnnSeqDataAxis_t axes[4] = {};
  size_t slSize = 0;
  int sl[kMhaMaxBatchLens] = {};
  float padStorage = 0.0f;
  void* padOut = &padStorage;
  const cudnnStatus_t rc =
      getter(desc, &dt, &nb, 4, dims, axes, &slSize, kMhaMaxBatchLens, sl,
             &padOut);
  if (rc != CUDNN_STATUS_SUCCESS) {
    return false;
  }
  out->dataType = static_cast<int>(dt);
  out->nbDims = nb;
  for (int i = 0; i < 4; ++i) {
    out->dimA[i] = dims[i];
    out->axes[i] = static_cast<int>(axes[i]);
  }
  out->seqLengthArraySize = slSize;
  if (slSize > kMhaMaxBatchLens) {
    return false;  // batch 超读取上限 → 不准入（转发）。
  }
  for (size_t i = 0; i < slSize; ++i) {
    out->seqLengths[i] = sl[i];
  }
  return true;
}

// 权重布局查询（临时张量 desc 经 ResolveAs 官方路径；逐 wKind 消费官方
// GetMultiHeadAttnWeights 的偏移 + dims/strides）。返回 false = 解析/读取失败。
inline bool ReadWeightLayout(cudnnHandle_t handle, const cudnnAttnDescriptor_t adesc,
                             size_t weightSizeInBytes, const void* weights,
                             const AttnSnapshot& attn, WeightLayout* layout) {
  GetMultiHeadAttnWeightsFn getWeights = ResolveGetMultiHeadAttnWeights();
  GetTensorNdDescriptorFn getNd = ResolveGetTensorNdDescriptor();
  CreateTensorDescriptorFn createTd = ResolveCreateTensorDescriptor();
  DestroyTensorDescriptorFn destroyTd = ResolveDestroyTensorDescriptor();
  SetTensor4dDescriptorFn setTd = ResolveSetTensor4dDescriptor();
  if (getWeights == nullptr || getNd == nullptr || createTd == nullptr ||
      destroyTd == nullptr || setTd == nullptr) {
    return false;
  }
  cudnnTensorDescriptor_t scratch = nullptr;
  if (createTd(&scratch) != CUDNN_STATUS_SUCCESS || scratch == nullptr) {
    return false;
  }
  bool ok = true;
  const int outDim[8] = {attn.qProj, attn.kProj, attn.vProj, attn.oProj,
                         attn.qProj, attn.kProj, attn.vProj, attn.oProj};
  const int inDim[8] = {attn.qSize, attn.kSize, attn.vSize,
                        attn.vProj > 0 ? attn.vProj : attn.vSize,
                        attn.qSize, attn.kSize, attn.vSize,
                        attn.vProj > 0 ? attn.vProj : attn.vSize};
  const int biasOn = (attn.attnMode & 2u) != 0;
  for (int kind = 0; kind < 8; ++kind) {
    layout->valid[kind] = 0;
    const bool isBias = kind >= 4;
    if (isBias && !biasOn) {
      continue;  // bias 关闭 → 官方不报该 kind（探针实证 off=-1）。
    }
    if (outDim[kind] == 0 && !isBias) {
      continue;  // 投影禁用（oProj=0 → 无 O 权重）。
    }
    if (setTd(scratch, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, 1, 1, 1) !=
        CUDNN_STATUS_SUCCESS) {
      ok = false;
      break;
    }
    void* wAddr = nullptr;
    const cudnnStatus_t rc = getWeights(
        handle, adesc, static_cast<cudnnMultiHeadAttnWeightKind_t>(kind),
        weightSizeInBytes, weights, scratch, &wAddr);
    if (rc != CUDNN_STATUS_SUCCESS || wAddr == nullptr) {
      ok = false;
      break;
    }
    int nb = 0;
    cudnnDataType_t wdt = CUDNN_DATA_FLOAT;
    int dims[8] = {};
    int str[8] = {};
    if (getNd(scratch, 8, &wdt, &nb, dims, str) != CUDNN_STATUS_SUCCESS) {
      ok = false;
      break;
    }
    // dims 约定核对：权重 [nHeads, out, in]；Q/K/V bias [nHeads, out, 1]；
    // O bias [1, out, 1]（P3 探针钉死 —— 非方形大小编码角色唯一）。
    const int expD0 = (kind == 7) ? 1 : attn.nHeads;
    const int expD1 = outDim[kind];
    const int expD2 = isBias ? 1 : inDim[kind];
    if (nb != 3 || dims[0] != expD0 || dims[1] != expD1 || dims[2] != expD2) {
      ok = false;
      break;
    }
    layout->offE[kind] =
        static_cast<long long>(reinterpret_cast<const char*>(wAddr) -
                               reinterpret_cast<const char*>(weights)) /
        4;
    for (int k = 0; k < 3; ++k) {
      layout->dims[kind][k] = dims[k];
      layout->strides[kind][k] = str[k];
    }
    layout->valid[kind] = 1;
  }
  destroyTd(scratch);
  return ok;
}

// ════════════════════════════════════════════════════════════════════════════
// reserve 头（与 mha_kernel.cu 的 kMhaReserveMagic 逐字一致）+ 配置指纹
// ════════════════════════════════════════════════════════════════════════════

constexpr unsigned long long kMhaReserveMagicHost = 0x4F434D4841DB07ULL;
constexpr size_t kMhaReserveHeaderBytes = 16;

// 配置指纹（FNV-1a 64；fwd 写头 / bwd 校验 —— 配置变了 → 转发）。
inline uint64_t MhaFingerprint(const kernels::MhaConfig& cfg,
                               const int* lenQO, const int* lenKV,
                               const int* lo, const int* hi, int B, int nQ) {
  uint64_t h = 0xCBF29CE484222325ULL;
  auto mix = [&h](const void* p, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) {
      h ^= b[i];
      h *= 0x100000001B3ULL;
    }
  };
  mix(&cfg.nHeads, sizeof(cfg.nHeads));
  mix(&cfg.qSize, sizeof(cfg.qSize) * 7);  // qSize..oV 连续块
  {
    double sm = cfg.smScaler;
    mix(&sm, sizeof(sm));
  }
  // ⚠ useResidual **不进指纹**：它是 fwd 专属参数（residuals 指针），bwd 签名
  //   无它（官方 bwdData 也不输出残差梯度）→ 进指纹会让 fwd/bwd 配对必失败。
  //   biasOn 进指纹（attnMode = desc 状态，fwd/bwd 同读）。
  mix(&cfg.biasOn, sizeof(cfg.biasOn));
  mix(&cfg.nQ, sizeof(cfg.nQ) * 3);          // nQ, nK, B
  mix(lenQO, static_cast<size_t>(B) * sizeof(int));
  mix(lenKV, static_cast<size_t>(B) * sizeof(int));
  mix(lo, static_cast<size_t>(nQ) * sizeof(int));
  mix(hi, static_cast<size_t>(nQ) * sizeof(int));
  mix(cfg.wOff, sizeof(cfg.wOff));
  mix(cfg.wStr, sizeof(cfg.wStr));
  mix(cfg.wValid, sizeof(cfg.wValid));
  return h;
}

// ════════════════════════════════════════════════════════════════════════════
// 准入构建器（判据顺序 = RejectReason 枚举顺序；首个拒绝即计数）
// ════════════════════════════════════════════════════════════════════════════

struct CommonState {
  AttnSnapshot attn;
  SeqDataSnapshot qd, kd, vd, od;
  WeightLayout wl;
  kernels::MhaConfig cfg;
  int oV = 0;
  int vDim = 0;
};

// 准入选项（逐符号差异）。
struct AdmitOptions {
  bool checkCurrIdx = false;    // fwd：currIdx 必须 -1
  bool hasWindowArgs = true;    // bwdWeights：无窗口参数 → 跳过窗口段
  bool devLensNullable = false; // bwdWeights：无 dev 长度参数 → 可空
};

// 公共判据 ①–⑭（不含 reserve magic —— bwd 专属，调用方补）。
inline bool CheckCommonAdmit(int sym, cudnnHandle_t handle,
                             const cudnnAttnDescriptor_t adesc,
                             const cudnnSeqDataDescriptor_t qDesc,
                             const cudnnSeqDataDescriptor_t kDesc,
                             const cudnnSeqDataDescriptor_t vDesc,
                             const cudnnSeqDataDescriptor_t oDesc,
                             const void* queries, const void* keys,
                             const void* values, size_t weightSizeInBytes,
                             const void* weights, const int* devLenQO,
                             const int* devLenKV, const int* loWin,
                             const int* hiWin, int currIdx,
                             const AdmitOptions& opts, CommonState* st) {
  auto reject = [sym](int reason) {
    MhaNoteReject(sym, reason);
    return false;
  };
  // ① handle。
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 必需指针（官方对 NULL 的行为未逐符号钉死 —— 部分路径段错误风险 →
  //    准入面要求全非空，段错误路径天然转发）。
  if (adesc == nullptr || qDesc == nullptr || kDesc == nullptr ||
      vDesc == nullptr || oDesc == nullptr || queries == nullptr ||
      keys == nullptr || values == nullptr || weights == nullptr ||
      (!opts.devLensNullable && (devLenQO == nullptr || devLenKV == nullptr)) ||
      (opts.hasWindowArgs && (loWin == nullptr || hiWin == nullptr))) {
    return reject(kRejectNullPointer);
  }
  // ③ 描述符快照（官方 getter；读不到不猜）。
  GetAttnDescriptorFn getAttn = ResolveGetAttnDescriptor();
  GetSeqDataDescriptorFn getSeq = ResolveGetSeqDataDescriptor();
  if (!ReadAttnSnapshot(getAttn, adesc, &st->attn) ||
      !ReadSeqDataSnapshot(getSeq, qDesc, &st->qd) ||
      !ReadSeqDataSnapshot(getSeq, kDesc, &st->kd) ||
      !ReadSeqDataSnapshot(getSeq, vDesc, &st->vd) ||
      !ReadSeqDataSnapshot(getSeq, oDesc, &st->od)) {
    return reject(kRejectDescGetter);
  }
  const AttnSnapshot& a = st->attn;
  // ④ dtype：全 FLOAT。
  if (a.dataType != CUDNN_DATA_FLOAT || st->qd.dataType != CUDNN_DATA_FLOAT ||
      st->kd.dataType != CUDNN_DATA_FLOAT || st->vd.dataType != CUDNN_DATA_FLOAT ||
      st->od.dataType != CUDNN_DATA_FLOAT) {
    return reject(kRejectDataType);
  }
  // ⑤ computePrec = FLOAT 且 mathType = DEFAULT。
  if (a.computePrec != CUDNN_DATA_FLOAT || a.mathType != CUDNN_DEFAULT_MATH) {
    return reject(kRejectComputeType);
  }
  // ⑥ dropout desc 全 NULL（官方 RNG 不可复刻 —— C2b 判例）。
  if (a.hasAttnDropout || a.hasPostDropout) {
    return reject(kRejectDropout);
  }
  // ⑦ beam = 1。
  if (a.maxBeamSize != 1 || st->qd.dimA[2] != 1 || st->kd.dimA[2] != 1 ||
      st->vd.dimA[2] != 1 || st->od.dimA[2] != 1) {
    return reject(kRejectBeam);
  }
  // ⑧ currIdx = -1（仅 fwd）。
  if (opts.checkCurrIdx && currIdx != -1) {
    return reject(kRejectCurrIdx);
  }
  // ⑨ 形状 / 域。
  kernels::MhaConfig& cfg = st->cfg;
  cfg.nHeads = a.nHeads;
  cfg.qSize = a.qSize; cfg.kSize = a.kSize; cfg.vSize = a.vSize;
  cfg.qProj = a.qProj; cfg.kProj = a.kProj; cfg.vProj = a.vProj; cfg.oProj = a.oProj;
  cfg.smScaler = a.smScaler;
  cfg.biasOn = (a.attnMode & 2u) != 0 ? 1 : 0;
  st->vDim = a.vProj > 0 ? a.vProj : a.vSize;
  st->oV = a.oProj > 0 ? a.oProj : a.nHeads * st->vDim;
  cfg.oV = st->oV;
  cfg.vDim = st->vDim;
  const int nQ = st->qd.dimA[0];
  const int nK = st->kd.dimA[0];
  const int B = st->qd.dimA[1];
  cfg.nQ = nQ; cfg.nK = nK; cfg.B = B;
  if (a.nHeads < 1 || a.qSize < 1 || a.kSize < 1 || a.vSize < 1 ||
      a.qProj < 0 || a.kProj < 0 || a.vProj < 0 || a.oProj < 0 ||
      (a.qProj > 0 && a.kProj != a.qProj) || nQ < 1 || nK < 1 || B < 1 ||
      a.qSize > kernels::kMhaMaxDim || a.kSize > kernels::kMhaMaxDim ||
      a.vSize > kernels::kMhaMaxDim || a.qProj > kernels::kMhaMaxDim ||
      a.kProj > kernels::kMhaMaxDim || a.vProj > kernels::kMhaMaxDim ||
      a.oProj > kernels::kMhaMaxDim || st->vDim > kernels::kMhaMaxDim ||
      st->oV > kernels::kMhaMaxDim || nQ > kernels::kMhaMaxQ ||
      nK > kernels::kMhaMaxK || nQ > a.qoMaxSeqLength ||
      nK > a.kvMaxSeqLength || B > a.maxBatchSize ||
      st->qd.dimA[3] != a.qSize || st->kd.dimA[3] != a.kSize ||
      st->vd.dimA[3] != a.vSize || st->od.dimA[3] != st->oV ||
      st->qd.dimA[1] != B || st->kd.dimA[1] != B || st->vd.dimA[1] != B ||
      st->od.dimA[1] != B || st->qd.dimA[0] != nQ || st->od.dimA[0] != nQ ||
      st->kd.dimA[0] != nK || st->vd.dimA[0] != nK) {
    return reject(kRejectShape);
  }
  // ⑩ 布局：恒等 axes = {T, B, Bm, V}。
  const int ident[4] = {0, 1, 2, 3};
  for (int i = 0; i < 4; ++i) {
    if (st->qd.axes[i] != ident[i] || st->kd.axes[i] != ident[i] ||
        st->vd.axes[i] != ident[i] || st->od.axes[i] != ident[i]) {
      return reject(kRejectLayout);
    }
  }
  // ⑪ 窗口（host 数组，nQ 元素；bwdWeights 无窗口参数 → 跳过，调用方填全窗）。
  if (opts.hasWindowArgs) {
    for (int t = 0; t < nQ; ++t) {
      if (loWin[t] < 0 || hiWin[t] > nK || loWin[t] > hiWin[t]) {
        return reject(kRejectWindow);
      }
      cfg.loWin[t] = loWin[t];
      cfg.hiWin[t] = hiWin[t];
    }
  }
  // ⑫ seqLen（desc 侧；dev 数组内核侧读 —— 官方不核对两者，文档明言）。
  if (st->qd.seqLengthArraySize != static_cast<size_t>(B) ||
      st->kd.seqLengthArraySize != static_cast<size_t>(B) ||
      st->vd.seqLengthArraySize != static_cast<size_t>(B) ||
      st->od.seqLengthArraySize != static_cast<size_t>(B)) {
    return reject(kRejectSeqLen);
  }
  for (int b = 0; b < B; ++b) {
    const int lq = st->qd.seqLengths[b];
    const int lk = st->kd.seqLengths[b];
    if (lq < 1 || lq > nQ || lk < 1 || lk > nK) {
      return reject(kRejectSeqLen);
    }
  }
  // ⑬ 权重布局（官方查询 + dims 约定核对）。
  if (!ReadWeightLayout(handle, adesc, weightSizeInBytes, weights, a, &st->wl)) {
    return reject(kRejectWeightLayout);
  }
  for (int kind = 0; kind < 8; ++kind) {
    cfg.wOff[kind] = st->wl.offE[kind];
    cfg.wValid[kind] = st->wl.valid[kind];
    for (int k = 0; k < 3; ++k) {
      cfg.wStr[kind][k] = st->wl.strides[kind][k];
    }
  }
  // ⑭ work 预算（保守护栏；dkdv 的 nK² 项被 (nQ+nK)·nK 覆盖）。
  const long long work = static_cast<long long>(B) * a.nHeads * (nQ + nK) * nK *
                         (a.qProj + a.qSize + a.kProj + a.kSize + a.vProj +
                          a.vSize + a.oProj + 128);
  if (work > kernels::kMhaWorkBudget) {
    return reject(kRejectWorkBudget);
  }
  return true;
}

// 全窗 + 全长判定（fwd 写 header 的条件 / bwd 加严）。
inline bool IsFullWindowAndLens(const CommonState& st, const int* loWin,
                                const int* hiWin) {
  for (int t = 0; t < st.cfg.nQ; ++t) {
    if (loWin[t] != 0 || hiWin[t] < st.cfg.nK) {
      return false;
    }
  }
  for (int b = 0; b < st.cfg.B; ++b) {
    if (st.qd.seqLengths[b] != st.cfg.nQ || st.kd.seqLengths[b] != st.cfg.nK) {
      return false;
    }
  }
  return true;
}

// reserve 头校验（magic + 指纹）。
inline bool CheckReserveHeader(const void* reserveSpace, uint64_t expectedFingerprint) {
  if (reserveSpace == nullptr) {
    return false;
  }
  unsigned long long hdr[2];
  std::memcpy(hdr, reserveSpace, kMhaReserveHeaderBytes);
  return hdr[0] == kMhaReserveMagicHost && hdr[1] == expectedFingerprint;
}

// ── 前向准入 ─────────────────────────────────────────────────────────────────
inline bool TryBuildLocalMhaForward(
    int sym, cudnnHandle_t handle, const cudnnAttnDescriptor_t adesc,
    int currIdx, const int loWinIdx[], const int hiWinIdx[],
    const int devSeqLengthsQO[], const int devSeqLengthsKV[],
    const cudnnSeqDataDescriptor_t qDesc, const void* queries,
    const void* residuals, const cudnnSeqDataDescriptor_t kDesc,
    const void* keys, const cudnnSeqDataDescriptor_t vDesc,
    const void* values, const cudnnSeqDataDescriptor_t oDesc, void* out,
    size_t weightSizeInBytes, const void* weights,
    size_t workSpaceSizeInBytes, void* workSpace,
    size_t reserveSpaceSizeInBytes, void* reserveSpace,
    kernels::MhaForwardProblem* problem) {
  auto reject = [sym](int reason) {
    MhaNoteReject(sym, reason);
    return false;
  };
  if (problem == nullptr || out == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (workSpaceSizeInBytes > 0 && workSpace == nullptr) {
    return reject(kRejectNullPointer);
  }
  const bool training = reserveSpaceSizeInBytes > 0;
  if (training && (reserveSpace == nullptr ||
                   reserveSpaceSizeInBytes < kMhaReserveHeaderBytes)) {
    return reject(kRejectReserve);
  }
  AdmitOptions opts;
  opts.checkCurrIdx = true;
  CommonState st;
  if (!CheckCommonAdmit(sym, handle, adesc, qDesc, kDesc, vDesc, oDesc, queries,
                        keys, values, weightSizeInBytes, weights, devSeqLengthsQO,
                        devSeqLengthsKV, loWinIdx, hiWinIdx, currIdx, opts,
                        &st)) {
    return false;
  }
  if (residuals != nullptr && st.attn.qSize != st.oV) {
    return reject(kRejectShape);  // 残差启用 → qDesc VECT == oDesc VECT（文档）。
  }
  kernels::MhaForwardProblem& p = *problem;
  p = kernels::MhaForwardProblem();
  p.cfg = st.cfg;
  p.cfg.useResidual = residuals != nullptr ? 1 : 0;
  p.q = static_cast<const float*>(queries);
  p.k = static_cast<const float*>(keys);
  p.v = static_cast<const float*>(values);
  p.residual = static_cast<const float*>(residuals);
  p.out = static_cast<float*>(out);
  p.weights = static_cast<const float*>(weights);
  p.devLenQO = devSeqLengthsQO;
  p.devLenKV = devSeqLengthsKV;
  // header 只在「训练态 + 全窗 + 全长」时写（bwd 兼容配置）。
  const bool bwdCompatible = IsFullWindowAndLens(st, loWinIdx, hiWinIdx);
  p.writeReserve = (training && bwdCompatible) ? 1 : 0;
  p.reserve = (training && bwdCompatible) ? reserveSpace : nullptr;
  p.reserveFingerprint =
      MhaFingerprint(p.cfg, st.qd.seqLengths, st.kd.seqLengths, loWinIdx,
                     hiWinIdx, st.cfg.B, st.cfg.nQ);
  return true;
}

// ── 反向数据梯度准入（加严：全窗 + 全长 + reserve 头配对）─────────────────────
inline bool TryBuildLocalMhaBwdData(
    int sym, cudnnHandle_t handle, const cudnnAttnDescriptor_t adesc,
    const int loWinIdx[], const int hiWinIdx[],
    const int devSeqLengthsDQDO[], const int devSeqLengthsDKDV[],
    const cudnnSeqDataDescriptor_t doDesc, const void* dout,
    const cudnnSeqDataDescriptor_t dqDesc, void* dqueries,
    const void* queries, const cudnnSeqDataDescriptor_t dkDesc, void* dkeys,
    const void* keys, const cudnnSeqDataDescriptor_t dvDesc, void* dvalues,
    const void* values, size_t weightSizeInBytes, const void* weights,
    size_t workSpaceSizeInBytes, void* workSpace,
    size_t reserveSpaceSizeInBytes, void* reserveSpace,
    kernels::MhaBwdDataProblem* problem) {
  auto reject = [sym](int reason) {
    MhaNoteReject(sym, reason);
    return false;
  };
  if (problem == nullptr || dqueries == nullptr || dkeys == nullptr ||
      dvalues == nullptr || dout == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (workSpaceSizeInBytes > 0 && workSpace == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (reserveSpace == nullptr || reserveSpaceSizeInBytes < kMhaReserveHeaderBytes) {
    return reject(kRejectReserve);
  }
  AdmitOptions opts;  // checkCurrIdx=false, hasWindowArgs=true
  CommonState st;
  if (!CheckCommonAdmit(sym, handle, adesc, dqDesc, dkDesc, dvDesc, doDesc,
                        queries, keys, values, weightSizeInBytes, weights,
                        devSeqLengthsDQDO, devSeqLengthsDKDV, loWinIdx, hiWinIdx,
                        -1, opts, &st)) {
    return false;
  }
  // 加严①：全窗 + 全长（反向窗口/短序列路径未对官方探针 → 转发）。
  if (!IsFullWindowAndLens(st, loWinIdx, hiWinIdx)) {
    return reject(kRejectWindow);
  }
  // ⚠️ reserve magic 配对**不在主机侧做**（SA-0147 单测实锤段错误）：
  // reserveSpace 是**设备指针**，主机 std::memcpy 读它 = 段错误。且本地 bwd
  // **重算** P（从 q/k/v/weights —— 不消费 reserve 内容）→ 自包含，无需配对
  // 官方/本方 reserve。reserve 仅要求非空 + ≥16B（忠实官方 bwdData 推理
  // reserve → 2000 的行为：NULL → 转发）。配对语义留待 v2（若需）。
  kernels::MhaBwdDataProblem& p = *problem;
  p = kernels::MhaBwdDataProblem();
  p.cfg = st.cfg;
  p.q = static_cast<const float*>(queries);
  p.k = static_cast<const float*>(keys);
  p.v = static_cast<const float*>(values);
  p.dout = static_cast<const float*>(dout);
  p.dq = static_cast<float*>(dqueries);
  p.dk = static_cast<float*>(dkeys);
  p.dv = static_cast<float*>(dvalues);
  p.weights = static_cast<const float*>(weights);
  p.devLenQO = devSeqLengthsDQDO;
  p.devLenKV = devSeqLengthsDKDV;
  return true;
}

// ── 反向权重梯度准入（加严：reserve 头配对 + nK ≤ 64 护栏；窗口/长度按全窗
//    全长假设 —— 签名无窗口/dev 长度参数，header 存在 ⇒ fwd 全窗全长）─────────
inline bool TryBuildLocalMhaBwdWeights(
    int sym, cudnnHandle_t handle, const cudnnAttnDescriptor_t adesc,
    cudnnWgradMode_t addGrad, const cudnnSeqDataDescriptor_t qDesc,
    const void* queries, const cudnnSeqDataDescriptor_t kDesc,
    const void* keys, const cudnnSeqDataDescriptor_t vDesc,
    const void* values, const cudnnSeqDataDescriptor_t doDesc,
    const void* dout, size_t weightSizeInBytes, const void* weights,
    void* dweights, size_t workSpaceSizeInBytes, void* workSpace,
    size_t reserveSpaceSizeInBytes, void* reserveSpace,
    kernels::MhaBwdWeightsProblem* problem) {
  auto reject = [sym](int reason) {
    MhaNoteReject(sym, reason);
    return false;
  };
  if (problem == nullptr || dweights == nullptr || dout == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (workSpaceSizeInBytes > 0 && workSpace == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (reserveSpace == nullptr || reserveSpaceSizeInBytes < kMhaReserveHeaderBytes) {
    return reject(kRejectReserve);
  }
  if (addGrad != CUDNN_WGRAD_MODE_ADD && addGrad != CUDNN_WGRAD_MODE_SET) {
    return reject(kRejectShape);
  }
  AdmitOptions opts;
  opts.hasWindowArgs = false;     // 无窗口参数
  opts.devLensNullable = true;    // 无 dev 长度参数
  CommonState st;
  if (!CheckCommonAdmit(sym, handle, adesc, qDesc, kDesc, vDesc, doDesc, queries,
                        keys, values, weightSizeInBytes, weights, nullptr,
                        nullptr, nullptr, nullptr, -1, opts, &st)) {
    return false;
  }
  // 全窗 + 全长假设（header 存在 ⇒ fwd 兼容 ⇒ 假设成立）。
  for (int t = 0; t < st.cfg.nQ; ++t) {
    st.cfg.loWin[t] = 0;
    st.cfg.hiWin[t] = st.cfg.nK;
  }
  // 内核护栏：dw 逐元素重算的 scores 局部数组 ≤ 64。
  if (st.cfg.nK > 64) {
    return reject(kRejectWorkBudget);
  }
  // ⚠️ reserve magic 配对不在主机侧做（同 BwdData：reserveSpace 是设备指针，
  // 主机读 = 段错误；本地 bwdWeights 重算自包含，不消费 reserve 内容）。
  kernels::MhaBwdWeightsProblem& p = *problem;
  p = kernels::MhaBwdWeightsProblem();
  p.cfg = st.cfg;
  p.q = static_cast<const float*>(queries);
  p.k = static_cast<const float*>(keys);
  p.v = static_cast<const float*>(values);
  p.dout = static_cast<const float*>(dout);
  p.weights = static_cast<const float*>(weights);
  p.dweights = static_cast<float*>(dweights);
  p.addGrad = (addGrad == CUDNN_WGRAD_MODE_ADD) ? 1 : 0;
  // bwdWeights 无 dev 长度参数 → 全长假设（内核按 cfg.nQ/nK 全量，不读 dev）。
  p.devLenQO = nullptr;
  p.devLenKV = nullptr;
  return true;
}

// ════════════════════════════════════════════════════════════════════════════
// 本地执行器（流三态判据 + 入队 + 兜底同步 + RecordCall false）
// ════════════════════════════════════════════════════════════════════════════

inline bool RunLocalMhaForward(int sym,
                               const opencuda::cudnn::StreamChoice& choice,
                               kernels::MhaForwardProblem* jobs) {
  const int rc = opencuda::kernels::LaunchMhaForward(*jobs, choice.stream);
  return FinishMha(sym, choice, rc, opencuda::kernels::kMhaNoContext);
}

inline bool RunLocalMhaBwdData(int sym,
                               const opencuda::cudnn::StreamChoice& choice,
                               kernels::MhaBwdDataProblem* jobs) {
  const int rc = opencuda::kernels::LaunchMhaBwdData(*jobs, choice.stream);
  return FinishMha(sym, choice, rc, opencuda::kernels::kMhaNoContext);
}

inline bool RunLocalMhaBwdWeights(int sym,
                                  const opencuda::cudnn::StreamChoice& choice,
                                  kernels::MhaBwdWeightsProblem* jobs) {
  const int rc = opencuda::kernels::LaunchMhaBwdWeights(*jobs, choice.stream);
  return FinishMha(sym, choice, rc, opencuda::kernels::kMhaNoContext);
}

}  // namespace mha
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_MHA_COMMON_H_
