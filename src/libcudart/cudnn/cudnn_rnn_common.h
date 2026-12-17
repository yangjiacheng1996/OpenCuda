// OpenCuda · cuDNN · persistent RNN 前向（cudnnRNNForward）—— 共享准入 + 本地执行
//（SA-0151 · T-cudnn-v1-rnn-fwd · 内部头，不导出）
//
// 实现文件 cudnn_rnn_forward.cc 的共用件：
//   * 官方 getter 解析与快照（ResolveAs → 改名副本；**不解引用**官方不透明结构，
//     读不到不猜 → 转发 —— 沿 CTC/MHA/b1 判例）；
//   * 权重布局解码（GetRNNWeightParams → 9 tile 偏移/dims + 尾部 bias 区定位）；
//   * 本地路径准入构建器（TryBuildLocalRnnForward —— 判据顺序 = RejectReason
//     枚举顺序，首个拒绝即计数）+ 本地执行器（RunLocalRnnForward —— 流三态 +
//     逐伪层入队 + 兜底同步 + RecordCall false）。
//
// ── hybrid 正常面（任务书：desc getter 读取 = 正常面非 EP）────────────────────
//
//   本地路径消费的官方状态全部经公开 getter 读：
//     * cudnnGetRNNDescriptor_v8（14 字段 + dropoutDesc + auxFlags）；
//     * cudnnGetRNNDataDescriptor ×2（x/y 的 dtype/layout/T/N/V/seqArray/padFill）；
//     * cudnnGetTensorNdDescriptor ×2（h/c 的 dims/strides/dtype）；
//     * cudnnGetRNNWeightParams ×9（tile 偏移/dims —— 官方公开解码面）；
//     * cudnnGetRNNWeightSpaceSize / cudnnGetRNNTempSpaceSizes（官方 ws 需求 ——
//       引擎内部启发式 → 查询官方值作准入上界，不猜布局；⚠️ 必须按**调用方
//       desc + mode** 查询：引擎按 mode/dropout 校验 ws —— SA-0151 train0 探针
//       钉死 dd=NULL 尺寸跑 dd(0.5) desc → 2000）；
//     * cudnnGetDropoutDescriptor（rate 读取 —— 准入面 dd=NULL 或 rate==0）。
//
// ── 语义 grounding（SA-0151 探针全表见 docs/reports/surface/SA-0151.md）──────
//
//   投影 LSTM 公式 / 权重布局（9 tile + 尾部 bias）/ x/y 布局 [T][N][V] /
//   padding 语义（跳过 + y 写 padFill）/ hy=y[T-1] / hx,cx NULL→零 /
//   TRAIN y==INFERENCE bitwise / INFERENCE 忽略 dropout / 引擎默认 TF32
//   （NVIDIA_TF32_OVERRIDE 控制）—— 全部见 rnn_fwd_launcher.h 文件头（逐条
//   探针标注）。净室依据：cuDNN 公开文档 + 黑盒行为学（特征图案注入）。
//
// ── v1 准入域（保守；域外一律转发 —— 官方行为原样）──────────────────────────
//
//   见 rnn_fwd_launcher.h 文件头「v1 准入域」。要点：LSTM / DOUBLE_BIAS /
//   **UNI 1L**（BI/多层转发 —— 布局语义未钉，follow-up）/ FLOAT / DEFAULT math /
//   proj>0 / aux ENABLED / dd=NULL 或 rate==0 / SEQ_MAJOR_UNPACKED / h,c 4d 连续
//   [1,N,proj|hid,1] / seqLen∈[0,T] 且与 desc 一致 / ws 三件套 ≥ 官方查询值。
//   **TRAINING 准入声明**：y 与 INFERENCE bitwise 同（钉死）；reserve 本地内核
//   **不写**（官方 reserve 供 Backward 消费 —— 本地 TRAIN 的 reserve 不保证
//   官方兼容；需要梯度的调用方不得依赖本地 TRAIN 的 reserve）。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_RNN_COMMON_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_RNN_COMMON_H_

#include <cudnn.h>

#include <cstdint>
#include <vector>

#include "forward/forward_dispatch.h"
#include "kernels/im2col_launcher.h"  // 只用其中的 SynchronizeStream（兜底同步）
#include "kernels/rnn_fwd_launcher.h"
#include "libcudart/cudnn/cudnn_b1_common.h"
#include "libcudart/cudnn/cudnn_rnn_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace opencuda {
namespace cudnn {
namespace rnn {

using namespace opencuda::cudnn::b1;  // ResolveStreamChoice / ReadTensorSnapshot 等

// 公共执行尾：兜底同步 + RecordCall(false) + NoteLocal。
// 返回 true = 本地完成；false = 调用方应转发（已计数）。
inline bool FinishRnnFwd(int sym, const opencuda::cudnn::StreamChoice& choice,
                         int launch_rc) {
  if (launch_rc == 0) {
    if (choice.need_sync) {
      const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
      if (sync_rc != 0) {
        RnnNoteFail(sym);
        return false;
      }
    }
    opencuda::forward::RecordCall("cudnn", "cudnnRNNForward", /*forwarded=*/false);
    RnnNoteLocal(sym);
    return true;
  }
  if (launch_rc == opencuda::kernels::kRnnFwdNoContext) {
    RnnNoteReject(sym, kRejectLaunchNoContext);
  } else {
    RnnNoteFail(sym);
  }
  return false;
}

// ════════════════════════════════════════════════════════════════════════════
// 官方 getter 解析（ResolveAs → 改名副本；CUDNN_DEPRECATED 声明取指针类型
// 不触发 -Wdeprecated-declarations —— b1/mha/ctc 同款，本环境零警告实证）
// ════════════════════════════════════════════════════════════════════════════

using GetRnnDescV8Fn = decltype(&::cudnnGetRNNDescriptor_v8);
using GetRnnDataDescFn = decltype(&::cudnnGetRNNDataDescriptor);
using GetRnnWeightParamsFn = decltype(&::cudnnGetRNNWeightParams);
using GetRnnWeightSpaceSizeFn = decltype(&::cudnnGetRNNWeightSpaceSize);
using GetRnnTempSpaceSizesFn = decltype(&::cudnnGetRNNTempSpaceSizes);
using GetDropoutDescFn = decltype(&::cudnnGetDropoutDescriptor);
using CreateTensorDescFn = decltype(&::cudnnCreateTensorDescriptor);
using DestroyTensorDescFn = decltype(&::cudnnDestroyTensorDescriptor);

inline GetRnnDescV8Fn ResolveGetRnnDescV8() {
  return opencuda::forward::ResolveAs<GetRnnDescV8Fn>("cudnnGetRNNDescriptor_v8",
                                                      "cudnn");
}
inline GetRnnDataDescFn ResolveGetRnnDataDesc() {
  return opencuda::forward::ResolveAs<GetRnnDataDescFn>("cudnnGetRNNDataDescriptor",
                                                        "cudnn");
}
inline GetRnnWeightParamsFn ResolveGetRnnWeightParams() {
  return opencuda::forward::ResolveAs<GetRnnWeightParamsFn>(
      "cudnnGetRNNWeightParams", "cudnn");
}
inline GetRnnWeightSpaceSizeFn ResolveGetRnnWeightSpaceSize() {
  return opencuda::forward::ResolveAs<GetRnnWeightSpaceSizeFn>(
      "cudnnGetRNNWeightSpaceSize", "cudnn");
}
inline GetRnnTempSpaceSizesFn ResolveGetRnnTempSpaceSizes() {
  return opencuda::forward::ResolveAs<GetRnnTempSpaceSizesFn>(
      "cudnnGetRNNTempSpaceSizes", "cudnn");
}
inline GetDropoutDescFn ResolveGetDropoutDesc() {
  return opencuda::forward::ResolveAs<GetDropoutDescFn>("cudnnGetDropoutDescriptor",
                                                        "cudnn");
}
inline CreateTensorDescFn ResolveCreateTensorDesc() {
  return opencuda::forward::ResolveAs<CreateTensorDescFn>(
      "cudnnCreateTensorDescriptor", "cudnn");
}
inline DestroyTensorDescFn ResolveDestroyTensorDesc() {
  return opencuda::forward::ResolveAs<DestroyTensorDescFn>(
      "cudnnDestroyTensorDescriptor", "cudnn");
}

// ════════════════════════════════════════════════════════════════════════════
// 快照
// ════════════════════════════════════════════════════════════════════════════

struct RnnDescSnapshot {
  int algo = -1, cell = -1, bias = -1, dir = -1, inmode = -1;
  int dt = -1, mathPrec = -1, mathType = -1;
  int inputSize = -1, hiddenSize = -1, projSize = -1, numLayers = -1;
  cudnnDropoutDescriptor_t dropoutDesc = nullptr;
  uint32_t auxFlags = 0;
};

inline bool ReadRnnDescSnapshot(GetRnnDescV8Fn getter,
                                const cudnnRNNDescriptor_t desc,
                                RnnDescSnapshot* out) {
  if (getter == nullptr || desc == nullptr) return false;
  // 哨兵初始化（rc≠0 时出参是陈旧残值 —— SA-0150 坑）。
  cudnnRNNAlgo_t algo = (cudnnRNNAlgo_t)99;
  cudnnRNNMode_t cell = (cudnnRNNMode_t)99;
  cudnnRNNBiasMode_t bias = (cudnnRNNBiasMode_t)99;
  cudnnDirectionMode_t dir = (cudnnDirectionMode_t)99;
  cudnnRNNInputMode_t inmode = (cudnnRNNInputMode_t)99;
  cudnnDataType_t dt = (cudnnDataType_t)99, mp = (cudnnDataType_t)99;
  cudnnMathType_t mt = (cudnnMathType_t)99;
  int32_t inS = -7, hidS = -7, projS = -7, L = -7;
  cudnnDropoutDescriptor_t dd = (cudnnDropoutDescriptor_t)0xdead;
  uint32_t aux = 0xdeadbeefu;
  const cudnnStatus_t rc = getter(desc, &algo, &cell, &bias, &dir, &inmode, &dt,
                                  &mp, &mt, &inS, &hidS, &projS, &L, &dd, &aux);
  if (rc != CUDNN_STATUS_SUCCESS) return false;
  out->algo = static_cast<int>(algo);
  out->cell = static_cast<int>(cell);
  out->bias = static_cast<int>(bias);
  out->dir = static_cast<int>(dir);
  out->inmode = static_cast<int>(inmode);
  out->dt = static_cast<int>(dt);
  out->mathPrec = static_cast<int>(mp);
  out->mathType = static_cast<int>(mt);
  out->inputSize = inS;
  out->hiddenSize = hidS;
  out->projSize = projS;
  out->numLayers = L;
  out->dropoutDesc = dd;
  out->auxFlags = aux;
  return true;
}

struct RnnDataSnapshot {
  int dataType = -1;
  int layout = -1;
  int maxSeqLength = -1;
  int batchSize = -1;
  int vectorSize = -1;
  float padFill = 0.0f;
  std::vector<int> seqLengths;
};

inline bool ReadRnnDataSnapshot(GetRnnDataDescFn getter,
                                const cudnnRNNDataDescriptor_t desc, int nExpect,
                                RnnDataSnapshot* out) {
  if (getter == nullptr || desc == nullptr || nExpect <= 0) return false;
  cudnnDataType_t dt = (cudnnDataType_t)99;
  cudnnRNNDataLayout_t layout = (cudnnRNNDataLayout_t)99;
  int maxT = -7, N = -7, V = -7;
  std::vector<int> seq(static_cast<size_t>(nExpect), -7);
  float padFill = -12345.0f;
  // paddingFill 出参 = 所存指针指向的值（SA-0137 E3）。
  const cudnnStatus_t rc = getter(desc, &dt, &layout, &maxT, &N, &V, nExpect,
                                  seq.data(), &padFill);
  if (rc != CUDNN_STATUS_SUCCESS) return false;
  out->dataType = static_cast<int>(dt);
  out->layout = static_cast<int>(layout);
  out->maxSeqLength = maxT;
  out->batchSize = N;
  out->vectorSize = V;
  out->padFill = padFill;
  out->seqLengths = std::move(seq);
  return true;
}

// ════════════════════════════════════════════════════════════════════════════
// 准入构建器（判据顺序 = RejectReason 枚举顺序；首个拒绝即计数）
// ════════════════════════════════════════════════════════════════════════════

// 本地执行上下文（准入通过后由调用方交给 RunLocalRnnForward）。
struct RnnFwdLocal {
  opencuda::kernels::RnnFwdConfig cfg{};
};

inline bool TryBuildLocalRnnForward(
    int sym, cudnnHandle_t handle, const cudnnRNNDescriptor_t rnnDesc,
    cudnnForwardMode_t fwdMode, const int32_t devSeqLengths[],
    const cudnnRNNDataDescriptor_t xDesc, const void* x,
    const cudnnRNNDataDescriptor_t yDesc, void* y,
    const cudnnTensorDescriptor_t hDesc, const void* hx, void* hy,
    const cudnnTensorDescriptor_t cDesc, const void* cx, void* cy,
    size_t weightSpaceSize, const void* weightSpace, size_t workSpaceSize,
    void* workSpace, size_t reserveSpaceSize, void* reserveSpace,
    RnnFwdLocal* local) {
  auto reject = [sym](int reason) {
    RnnNoteReject(sym, reason);
    return false;
  };
  // ① handle / desc。
  if (handle == nullptr || rnnDesc == nullptr || xDesc == nullptr ||
      yDesc == nullptr || hDesc == nullptr || cDesc == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 必需指针（官方 err 矩阵：NULL workSpace(sz>0) → 2000 —— 镜像拒绝）。
  if (x == nullptr || y == nullptr || devSeqLengths == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (weightSpaceSize > 0 && weightSpace == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (workSpaceSize > 0 && workSpace == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (reserveSpaceSize > 0 && reserveSpace == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③ rnnDesc 快照（官方 getter；读不到不猜）。
  RnnDescSnapshot ds;
  if (!ReadRnnDescSnapshot(ResolveGetRnnDescV8(), rnnDesc, &ds)) {
    return reject(kRejectDescGetter);
  }
  // ④ 形态（v1 准入域 —— rnn_fwd_launcher.h 文件头）。
  if (ds.algo != CUDNN_RNN_ALGO_STANDARD || ds.cell != CUDNN_LSTM ||
      ds.bias != CUDNN_RNN_DOUBLE_BIAS || ds.dir != CUDNN_UNIDIRECTIONAL ||
      ds.inmode != CUDNN_LINEAR_INPUT || ds.dt != CUDNN_DATA_FLOAT ||
      ds.mathPrec != CUDNN_DATA_FLOAT || ds.mathType != CUDNN_DEFAULT_MATH ||
      ds.projSize <= 0 || ds.numLayers != 1 ||
      (ds.auxFlags & CUDNN_RNN_PADDED_IO_ENABLED) == 0 ||
      (fwdMode != CUDNN_FWD_MODE_INFERENCE && fwdMode != CUDNN_FWD_MODE_TRAINING) ||
      ds.inputSize > opencuda::kernels::kRnnFwdMaxVec ||
      ds.hiddenSize > opencuda::kernels::kRnnFwdMaxVec ||
      ds.projSize > opencuda::kernels::kRnnFwdMaxVec) {
    return reject(kRejectForm);
  }
  // ⑤ x/y RNNData 快照。
  RnnDataSnapshot xs, ys;
  if (!ReadRnnDataSnapshot(ResolveGetRnnDataDesc(), xDesc, 1, &xs) ||
      !ReadRnnDataSnapshot(ResolveGetRnnDataDesc(), yDesc, 1, &ys)) {
    return reject(kRejectDescGetter);
  }
  // seqLengthArray 要 N 个 —— 先拿 batchSize 再重读一次（getter 出参按请求数）。
  // （⑤ 的首读 nExpect=1 只拿 batchSize；这里按真实 N 重读。）
  const int N = xs.batchSize;
  if (N < 1 || N > opencuda::kernels::kRnnFwdMaxBatch) {
    return reject(kRejectShape);
  }
  if (!ReadRnnDataSnapshot(ResolveGetRnnDataDesc(), xDesc, N, &xs) ||
      !ReadRnnDataSnapshot(ResolveGetRnnDataDesc(), yDesc, N, &ys)) {
    return reject(kRejectDescGetter);
  }
  if (xs.dataType != CUDNN_DATA_FLOAT || ys.dataType != CUDNN_DATA_FLOAT) {
    return reject(kRejectDataType);
  }
  if (xs.layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED ||
      ys.layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED) {
    return reject(kRejectLayout);
  }
  // ⑥ 形状互斥（vectorSize / T / N 与 desc 字段；官方谓词链 SA-0150 §4）。
  if (xs.maxSeqLength != ys.maxSeqLength || xs.batchSize != ys.batchSize ||
      xs.maxSeqLength > opencuda::kernels::kRnnFwdMaxT ||
      xs.vectorSize != ds.inputSize || ys.vectorSize != ds.projSize) {
    return reject(kRejectShape);
  }
  const int T = xs.maxSeqLength;
  // ⑦ h/c desc（4d 连续 [1, N, proj|hid, 1]；dimA[3]==1 要求 —— 伪维度 >1 转发）。
  TensorSnapshot hs, cs;
  GetTensorNdDescriptorFn getNd = ResolveGetTensorNdDescriptor();
  if (!ReadTensorSnapshot(getNd, hDesc, &hs) || !ReadTensorSnapshot(getNd, cDesc, &cs)) {
    return reject(kRejectDescGetter);
  }
  if (hs.data_type != CUDNN_DATA_FLOAT || cs.data_type != CUDNN_DATA_FLOAT ||
      hs.nb_dims != 4 || cs.nb_dims != 4 ||
      hs.dims[0] != 1 || hs.dims[1] != N || hs.dims[2] != ds.projSize ||
      hs.dims[3] != 1 || cs.dims[0] != 1 || cs.dims[1] != N ||
      cs.dims[2] != ds.hiddenSize || cs.dims[3] != 1 ||
      !IsContiguous(hs) || !IsContiguous(cs)) {
    return reject(kRejectLayout);
  }
  // ⑧ dropout：dd=NULL 或 rate==0（>0 转发 —— DropoutForward 判例 + SA-0151
  //    钉死 rate>0 引擎消费 RNG；rate 读不到 → 拒绝不猜）。
  //    ⚠️ states/seed 出参传真实栈指针（官方是否容忍 nullptr 未探 → 保守）。
  if (ds.dropoutDesc != nullptr) {
    GetDropoutDescFn getDd = ResolveGetDropoutDesc();
    if (getDd == nullptr) return reject(kRejectDescGetter);
    float rate = -1.0f;
    void* statesOut = nullptr;
    unsigned long long seedOut = 0;
    const cudnnStatus_t rc =
        getDd(ds.dropoutDesc, handle, &rate, &statesOut, &seedOut);
    if (rc != CUDNN_STATUS_SUCCESS) return reject(kRejectDescGetter);
    if (rate != 0.0f) return reject(kRejectDropout);
  }
  // ⑨ seqLen D2H 校验（∈ [0,T] 且与 desc seqLengthArray 一致；D2H 失败 →
  //    无上下文/图捕获 → 转发）。
  std::vector<int> hLen(static_cast<size_t>(N), -1);
  if (opencuda::kernels::RnnMemcpyDtoH(hLen.data(), devSeqLengths,
                                       static_cast<size_t>(N) * sizeof(int)) != 0) {
    return reject(kRejectLaunchNoContext);
  }
  for (int n = 0; n < N; ++n) {
    if (hLen[n] < 0 || hLen[n] > T || hLen[n] != xs.seqLengths[n]) {
      return reject(kRejectSeqLens);
    }
  }
  // ⑩ workspace 三件套 ≥ 官方查询值（按调用方 desc+mode —— 引擎按 mode/dropout
  //    校验 ws；SA-0151 train0 探针钉死）。
  GetRnnWeightSpaceSizeFn getWsSize = ResolveGetRnnWeightSpaceSize();
  size_t wsOfficial = 0;
  if (getWsSize == nullptr ||
      getWsSize(handle, rnnDesc, &wsOfficial) != CUDNN_STATUS_SUCCESS ||
      weightSpaceSize < wsOfficial) {
    return reject(kRejectWorkspace);
  }
  GetRnnTempSpaceSizesFn getTmp = ResolveGetRnnTempSpaceSizes();
  size_t wsNeed = 0, rsNeed = 0;
  if (getTmp == nullptr ||
      getTmp(handle, rnnDesc, fwdMode, xDesc, &wsNeed, &rsNeed) !=
          CUDNN_STATUS_SUCCESS ||
      workSpaceSize < wsNeed ||
      (rsNeed > 0 && reserveSpaceSize < rsNeed)) {
    return reject(kRejectWorkspace);
  }
  // ⑩b SA-0152 出路 (b)：TRAIN 模式 → 私有 reserve 容量（**紧凑布局**：头部
  //    128B + 载荷 20·H·sumLen —— sumLen = ΣseqLen（⑨ 已 D2H）；官方 rs 同
  //    按 ΣseqLen 缩放（SA-0152 rsscale 探针钉死）→ 按官方查询分配即 FITS）。
  //    容量不足 → 拒绝转发（kRejectReserveCap=13，append-only 新原因）。
  //    INFERENCE：官方 rs=0（SA-0151 钉死）→ 不写不查。y 与 reserve 无关 →
  //    SA-0151 测试零回归。
  if (fwdMode == CUDNN_FWD_MODE_TRAINING) {
    int sumLen = 0;
    for (int n = 0; n < N; ++n) sumLen += hLen[static_cast<size_t>(n)];
    const size_t resvNeed =
        opencuda::kernels::RnnReserveBytes(sumLen, ds.hiddenSize);
    if (reserveSpace == nullptr || reserveSpaceSize < resvNeed) {
      return reject(kRejectReserveCap);
    }
    local->cfg.reserve = static_cast<float*>(reserveSpace);
    local->cfg.writeReserve = 1;
  }
  // ⑪ 权重布局（GetRNNWeightParams ×9 → tile 偏移/dims 校验 + 尾部 bias 区）。
  GetRnnWeightParamsFn getWp = ResolveGetRnnWeightParams();
  CreateTensorDescFn createTd = ResolveCreateTensorDesc();
  DestroyTensorDescFn destroyTd = ResolveDestroyTensorDesc();
  if (getWp == nullptr || createTd == nullptr || destroyTd == nullptr) {
    return reject(kRejectDescGetter);
  }
  opencuda::kernels::RnnFwdConfig& cfg = local->cfg;
  cfg.N = N;
  cfg.T = T;
  cfg.V = ds.inputSize;
  cfg.H = ds.hiddenSize;
  cfg.P = ds.projSize;
  cfg.D = 1;
  cfg.numPL = 1;
  cfg.hasProj = (ds.projSize != ds.hiddenSize) ? 1 : 0;
  cfg.x = static_cast<const float*>(x);
  cfg.y = static_cast<float*>(y);
  cfg.hx = static_cast<const float*>(hx);
  cfg.cx = static_cast<const float*>(cx);
  cfg.hy = static_cast<float*>(hy);
  cfg.cy = static_cast<float*>(cy);
  cfg.weightSpace = static_cast<const float*>(weightSpace);
  cfg.seqLen = devSeqLengths;
  cfg.padFill = xs.padFill;
  // 逐 tile 解码（pl=0；lin 0..8）。
  int64_t maxTileEnd = 0;
  int okTiles = 0;
  for (int lin = 0; lin < 9; ++lin) {
    cudnnTensorDescriptor_t m = nullptr, b = nullptr;
    if (createTd(&m) != CUDNN_STATUS_SUCCESS || createTd(&b) != CUDNN_STATUS_SUCCESS) {
      if (m) destroyTd(m);
      if (b) destroyTd(b);
      return reject(kRejectDescGetter);
    }
    // lin=8（W_p）：proj==hid → 无 W_p tile（恒等投影）。getter 可能返回退化
    // tile，也可能返回**公式位置的「幻影」合法 tile**（SA-0152 钉死：
    // in16/hid32/proj32 幻影 tile 使 maxTileEnd 越过 bias 区 → biasBytes 检查
    // 误拒 weight_layout —— 本修复）→ 两种都忽略置 -1（内核 hasProj=0 → 恒等
    // 投影，不读 tile 8）。
    if (lin == 8 && ds.projSize == ds.hiddenSize) {
      destroyTd(m);
      destroyTd(b);
      cfg.pl[0].tileOff[8] = -1;
      cfg.pl[0].tileCols[8] = 0;
      continue;
    }
    void* mAddr = nullptr;
    void* bAddr = nullptr;
    const cudnnStatus_t rc = getWp(handle, rnnDesc, 0, weightSpaceSize,
                                   weightSpace, lin, m, &mAddr, b, &bAddr);
    if (rc != CUDNN_STATUS_SUCCESS) {
      destroyTd(m);
      destroyTd(b);
      // lin=8 在 proj==hid 时返回退化 tile（rc=0 + elems=0）—— 见下方判定；
      // 其余 lin 失败 = 布局异常。
      if (lin == 8) {
        cfg.pl[0].tileOff[8] = -1;
        cfg.pl[0].tileCols[8] = 0;
        continue;
      }
      return reject(kRejectWeightLayout);
    }
    TensorSnapshot ms;
    const bool readOk = ReadTensorSnapshot(getNd, m, &ms);
    destroyTd(m);
    destroyTd(b);
    if (!readOk || ms.nb_dims != 3 || ms.dims[0] != 1) {
      return reject(kRejectWeightLayout);
    }
    const long long offBytes =
        static_cast<long long>(reinterpret_cast<intptr_t>(mAddr) -
                               reinterpret_cast<intptr_t>(weightSpace));
    // ⚠️ getter 的 mAddr 偏移 = **字节**；内核 cfg 用**元素**索引（ws 是
    // float*）→ 此处转元素（float tile → 4 对齐；SA-0151 布局测试钉死）。
    if ((offBytes & 3) != 0) {
      return reject(kRejectWeightLayout);
    }
    const long long off = offBytes / 4;
    const long long elems =
        static_cast<long long>(ms.dims[1]) * static_cast<long long>(ms.dims[2]);
    if (off < 0 || elems <= 0) {
      if (lin == 8) {
        cfg.pl[0].tileOff[8] = -1;
        cfg.pl[0].tileCols[8] = 0;
        continue;  // 退化 W_p（proj==hid）→ 恒等投影。
      }
      return reject(kRejectWeightLayout);
    }
    // dims 校验：lin0..3 = [1,H,V]；lin4..7 = [1,H,P]；lin8 = [1,P,H]。
    const int expD1 = (lin <= 7) ? ds.hiddenSize : ds.projSize;
    const int expD2 = (lin <= 3) ? ds.inputSize : (lin <= 7 ? ds.projSize
                                                             : ds.hiddenSize);
    if (ms.dims[1] != expD1 || ms.dims[2] != expD2 ||
        ms.strides[1] != ms.dims[2] || ms.strides[2] != 1) {
      return reject(kRejectWeightLayout);
    }
    cfg.pl[0].tileOff[lin] = off;
    cfg.pl[0].tileCols[lin] = ms.dims[2];
    maxTileEnd = (off + elems > maxTileEnd) ? (off + elems) : maxTileEnd;
    if (lin <= 7) ++okTiles;  // ⚠️ 只数 lin0..7（矩阵 8 tile）；lin8（W_p）单独判。
  }
  if (okTiles != 8) {  // lin0..7 必须全在；lin8 可缺（proj==hid → 恒等投影）。
    return reject(kRejectWeightLayout);
  }
  if (cfg.hasProj && cfg.pl[0].tileOff[8] < 0) {
    return reject(kRejectWeightLayout);  // proj!=hid 但 W_p 缺失。
  }
  // bias 区 = 矩阵区之后的尾部（SA-0151 钉死：uni 1L DOUBLE_BIAS = 8×H float）。
  const long long biasBytes = static_cast<long long>(weightSpaceSize) - maxTileEnd * 4;
  if (biasBytes != 8LL * ds.hiddenSize * 4LL) {
    return reject(kRejectWeightLayout);
  }
  cfg.pl[0].biasOff = maxTileEnd;  // 已是元素（maxTileEnd = off + elems，元素）。
  return true;
}

// 本地执行（流三态 + 逐伪层入队 + 兜底同步 + 打点）。
inline bool RunLocalRnnForward(int sym, const opencuda::cudnn::StreamChoice& choice,
                               RnnFwdLocal* local) {
  for (int pl = 0; pl < local->cfg.numPL; ++pl) {
    const int rc = opencuda::kernels::LaunchRnnForward(local->cfg, pl,
                                                       choice.stream);
    if (rc != 0) {
      return FinishRnnFwd(sym, choice, rc);
    }
  }
  return FinishRnnFwd(sym, choice, 0);
}

}  // namespace rnn
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_RNN_COMMON_H_
