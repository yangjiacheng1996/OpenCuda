// OpenCuda · cuDNN · persistent RNN 反向（cudnnRNNBackwardData_v8 /
// cudnnRNNBackwardWeights_v8）—— 共享准入 + 本地执行
//（SA-0152 · T-cudnn-v1-rnn-bwd · 内部头，不导出）
//
// 实现文件 cudnn_rnn_backward_data.cc / cudnn_rnn_backward_weights.cc 的共用件：
//   * 官方 getter 解析与快照（复用 cudnn_rnn_common.h / cudnn_b1_common.h）；
//   * 私有 reserve / δ dump 头部校验（SA-0152 出路 (b) 链 —— magic + 维度 +
//     版本；链断 → 拒绝转发）；
//   * 权重布局解码（GetRNNWeightParams → 9 tile + 尾部 bias 区；**偏移必须
//     == 模型** —— P2 内核按模型边界分类区域，比 fwd 准入更严）；
//   * 本地路径准入构建器（TryBuildLocalRnnBwdData / TryBuildLocalRnnBwdWeights）
//     + 本地执行器（RunLocalRnnBwdData / RunLocalRnnBwdWeights）。
//
// ── 语义 grounding（SA-0152 探针全表见 docs/reports/surface/SA-0152.md）──────
//
//   反向公式 / dx pad=0 / len0 恒等（dhx=dhy, dcx=dcy）/ dhy/dcy 注入点
//   （t == len-1）/ NULL 容忍（dhy/dcy/dhx/dcx/hx/cx）/ ADD 累加 / SET→3000 /
//   dW 布局 == weightSpace（bias 双侧同值）/ **dy 经 reserve 有状态传递**
//   （bwchain 矩阵：官方 BwdWeights 无 dy 入参而 dW 依赖 dy —— 官方链
//   fwd→BwdData→BwdWeights 经 reserve 传递；本地链同构：fwd 写私有 reserve
//   门控 → BwdData 读门控+dy 写私有 dump（workSpace 区）→ BwdWeights 读两者）
//   —— 全部见 rnn_bwd_launcher.h 文件头（逐条探针标注）。
//
// ── v1 准入域（保守；域外一律转发 —— 官方行为原样）──────────────────────────
//
//   与 fwd 同构（cudnn_rnn_common.h 文件头）+ 私有链判据：
//     * BwdData：reserve magic + 维度匹配 + 容量足；workSpace ≥ 官方 TRAIN ws
//       且 ≥ dump 容量（内核写 dump 头部 + 实步 δz/g_t）；dx 非空。
//     * BwdWeights：**仅 ADD**（SET → 官方 3000 → 转发）；reserve magic +
//       维度；**dump magic + 维度**（BwdData 未经本地跑 → 链断 → 转发）；
//       dweight 非空。
//   混合链（本地 fwd + 官方 bwd / 官方 fwd + 本地 bwd / 缺 BwdData 的
//   BwdWeights）不受支持 —— magic 校验阻断本地路径，余量转发（报告申报）。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_RNN_BWD_COMMON_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_RNN_BWD_COMMON_H_

#include <cudnn.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "forward/forward_dispatch.h"
#include "kernels/im2col_launcher.h"  // 只用其中的 SynchronizeStream（兜底同步）
#include "kernels/rnn_bwd_launcher.h"
#include "libcudart/cudnn/cudnn_b1_common.h"
#include "libcudart/cudnn/cudnn_rnn_common.h"
#include "libcudart/cudnn/cudnn_rnn_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace opencuda {
namespace cudnn {
namespace rnn {

using namespace opencuda::cudnn::b1;  // ResolveStreamChoice / ReadTensorSnapshot 等

// 公共执行尾：兜底同步 + RecordCall(false) + NoteLocal。
// 返回 true = 本地完成；false = 调用方应转发（已计数）。
inline bool FinishRnnBwd(int sym, const char* recName,
                         const opencuda::cudnn::StreamChoice& choice,
                         int launch_rc) {
  if (launch_rc == 0) {
    if (choice.need_sync) {
      const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
      if (sync_rc != 0) {
        RnnNoteFail(sym);
        return false;
      }
    }
    opencuda::forward::RecordCall("cudnn", recName, /*forwarded=*/false);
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
// 私有 reserve / dump 头部校验（SA-0152 出路 (b) 链）
// ════════════════════════════════════════════════════════════════════════════

struct RnnPrivateHeader {
  uint64_t magic = 0;
  int32_t T = 0, N = 0, H = 0, P = 0;
  int32_t version = 0;
  uint32_t sumLen = 0;  // ΣseqLen（紧凑布局核对 —— seqLen 变更 → 拒绝）
};

// D2H 128B 头部 → 解析（失败 = D2H 错误 → 调用方归因 launch_no_context）。
inline bool ReadRnnPrivateHeader(void* devBuf, RnnPrivateHeader* out) {
  if (devBuf == nullptr || out == nullptr) return false;
  unsigned char raw[128] = {};
  if (opencuda::kernels::RnnMemcpyDtoH(raw, devBuf, 128) != 0) return false;
  std::memcpy(&out->magic, raw, 8);
  std::memcpy(&out->T, raw + 8, 4);
  std::memcpy(&out->N, raw + 12, 4);
  std::memcpy(&out->H, raw + 16, 4);
  std::memcpy(&out->P, raw + 20, 4);
  std::memcpy(&out->version, raw + 24, 4);
  std::memcpy(&out->sumLen, raw + 28, 4);
  return true;
}

// 私有 reserve 校验（fwd 写的紧凑门控载荷）：magic + version + 维度 +
// sumLen + 容量。
inline bool CheckRnnPrivateReserve(int sym, void* reserveSpace,
                                   size_t reserveSpaceSize, int T, int N,
                                   int H, int sumLen) {
  RnnPrivateHeader h;
  if (!ReadRnnPrivateHeader(reserveSpace, &h)) {
    RnnNoteReject(sym, kRejectLaunchNoContext);
    return false;
  }
  if (h.magic != opencuda::kernels::kRnnReserveMagic || h.version != 1 ||
      h.T != T || h.N != N || h.H != H ||
      static_cast<int>(h.sumLen) != sumLen) {
    RnnNoteReject(sym, kRejectReserveInvalid);
    return false;
  }
  if (reserveSpaceSize < opencuda::kernels::RnnReserveBytes(sumLen, H)) {
    RnnNoteReject(sym, kRejectReserveCap);
    return false;
  }
  return true;
}

// 私有 δ dump 校验（BwdData 写的 δz/g_t 载荷）：容量 + magic + version +
// 维度 + sumLen。
inline bool CheckRnnPrivateDump(int sym, void* workSpace, size_t workSpaceSize,
                                int T, int N, int H, int P, int sumLen) {
  if (workSpaceSize < opencuda::kernels::RnnBwdDumpBytes(T, N, H, P)) {
    RnnNoteReject(sym, kRejectReserveCap);
    return false;
  }
  RnnPrivateHeader h;
  if (!ReadRnnPrivateHeader(workSpace, &h)) {
    RnnNoteReject(sym, kRejectLaunchNoContext);
    return false;
  }
  if (h.magic != opencuda::kernels::kRnnBwdDumpMagic || h.version != 1 ||
      h.T != T || h.N != N || h.H != H || h.P != P ||
      static_cast<int>(h.sumLen) != sumLen) {
    RnnNoteReject(sym, kRejectReserveInvalid);
    return false;
  }
  return true;
}

// ════════════════════════════════════════════════════════════════════════════
// 共享形态门（①–⑨；与 fwd 准入同判据 —— rnn_fwd_launcher.h 文件头 v1 域）
// ════════════════════════════════════════════════════════════════════════════

struct RnnBwdShared {
  int N = 0, T = 0, V = 0, H = 0, P = 0;
  int sumLen = 0;  // ΣseqLen（⑨ D2H 后求和 —— 紧凑布局核对用）
  RnnDescSnapshot ds;
  RnnDataSnapshot xs;  // seqLengths 比对用（⑨）
  size_t wsOfficial = 0, wsNeed = 0, rsNeed = 0;
};

// cDesc == nullptr → 跳过 c 侧检查（BwdWeights 无 cDesc）。
inline bool CheckRnnBwdForm(int sym, cudnnHandle_t handle,
                            const cudnnRNNDescriptor_t rnnDesc,
                            const cudnnRNNDataDescriptor_t xDesc,
                            const cudnnRNNDataDescriptor_t yDesc,
                            const cudnnTensorDescriptor_t hDesc,
                            const cudnnTensorDescriptor_t cDesc,
                            const int32_t devSeqLengths[],
                            RnnBwdShared* out) {
  auto reject = [sym](int reason) {
    RnnNoteReject(sym, reason);
    return false;
  };
  // ③ rnnDesc 快照（官方 getter；读不到不猜）。
  if (!ReadRnnDescSnapshot(ResolveGetRnnDescV8(), rnnDesc, &out->ds)) {
    return reject(kRejectDescGetter);
  }
  const RnnDescSnapshot& ds = out->ds;
  // ④ 形态（v1 准入域；与 fwd 同）。
  if (ds.algo != CUDNN_RNN_ALGO_STANDARD || ds.cell != CUDNN_LSTM ||
      ds.bias != CUDNN_RNN_DOUBLE_BIAS || ds.dir != CUDNN_UNIDIRECTIONAL ||
      ds.inmode != CUDNN_LINEAR_INPUT || ds.dt != CUDNN_DATA_FLOAT ||
      ds.mathPrec != CUDNN_DATA_FLOAT || ds.mathType != CUDNN_DEFAULT_MATH ||
      ds.projSize <= 0 || ds.numLayers != 1 ||
      (ds.auxFlags & CUDNN_RNN_PADDED_IO_ENABLED) == 0 ||
      ds.inputSize > opencuda::kernels::kRnnFwdMaxVec ||
      ds.hiddenSize > opencuda::kernels::kRnnFwdMaxVec ||
      ds.projSize > opencuda::kernels::kRnnFwdMaxVec) {
    return reject(kRejectForm);
  }
  // ⑤ x/y RNNData 快照（两遍：先拿 batchSize 再按 N 重读）。
  GetRnnDataDescFn getData = ResolveGetRnnDataDesc();
  RnnDataSnapshot yFirst;
  if (!ReadRnnDataSnapshot(getData, xDesc, 1, &out->xs) ||
      !ReadRnnDataSnapshot(getData, yDesc, 1, &yFirst)) {
    return reject(kRejectDescGetter);
  }
  const int N = out->xs.batchSize;
  if (N < 1 || N > opencuda::kernels::kRnnFwdMaxBatch) {
    return reject(kRejectShape);
  }
  RnnDataSnapshot ys;
  if (!ReadRnnDataSnapshot(getData, xDesc, N, &out->xs) ||
      !ReadRnnDataSnapshot(getData, yDesc, N, &ys)) {
    return reject(kRejectDescGetter);
  }
  if (out->xs.dataType != CUDNN_DATA_FLOAT ||
      ys.dataType != CUDNN_DATA_FLOAT) {
    return reject(kRejectDataType);
  }
  if (out->xs.layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED ||
      ys.layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED) {
    return reject(kRejectLayout);
  }
  // ⑥ 形状互斥（vectorSize / T / N 与 desc 字段；官方谓词链 SA-0150 §4）。
  if (out->xs.maxSeqLength != ys.maxSeqLength ||
      out->xs.batchSize != ys.batchSize ||
      out->xs.maxSeqLength > opencuda::kernels::kRnnFwdMaxT ||
      out->xs.vectorSize != ds.inputSize || ys.vectorSize != ds.projSize) {
    return reject(kRejectShape);
  }
  out->N = N;
  out->T = out->xs.maxSeqLength;
  out->V = ds.inputSize;
  out->H = ds.hiddenSize;
  out->P = ds.projSize;
  // ⑦ h/c desc（4d 连续 [1,N,proj|hid,1]；cDesc==nullptr → 跳过 c 侧）。
  TensorSnapshot hs;
  GetTensorNdDescriptorFn getNd = ResolveGetTensorNdDescriptor();
  if (!ReadTensorSnapshot(getNd, hDesc, &hs)) {
    return reject(kRejectDescGetter);
  }
  if (hs.data_type != CUDNN_DATA_FLOAT || hs.nb_dims != 4 ||
      hs.dims[0] != 1 || hs.dims[1] != N || hs.dims[2] != ds.projSize ||
      hs.dims[3] != 1 || !IsContiguous(hs)) {
    return reject(kRejectLayout);
  }
  if (cDesc != nullptr) {
    TensorSnapshot cs;
    if (!ReadTensorSnapshot(getNd, cDesc, &cs)) {
      return reject(kRejectDescGetter);
    }
    if (cs.data_type != CUDNN_DATA_FLOAT || cs.nb_dims != 4 ||
        cs.dims[0] != 1 || cs.dims[1] != N || cs.dims[2] != ds.hiddenSize ||
        cs.dims[3] != 1 || !IsContiguous(cs)) {
      return reject(kRejectLayout);
    }
  }
  // ⑧ dropout：dd=NULL 或 rate==0（与 fwd 同；出参传真实栈指针 —— 坑⑦）。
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
  // ⑨ seqLen D2H 校验（∈ [0,T] 且与 desc seqLengthArray 一致）。
  std::vector<int> hLen(static_cast<size_t>(N), -1);
  if (opencuda::kernels::RnnMemcpyDtoH(hLen.data(), devSeqLengths,
                                       static_cast<size_t>(N) * sizeof(int)) !=
      0) {
    return reject(kRejectLaunchNoContext);
  }
  for (int n = 0; n < N; ++n) {
    if (hLen[n] < 0 || hLen[n] > out->T ||
        hLen[n] != out->xs.seqLengths[static_cast<size_t>(n)]) {
      return reject(kRejectSeqLens);
    }
  }
  // sumLen（紧凑布局核对：私有 reserve/dump 头部均存 ΣseqLen）。
  for (int n = 0; n < N; ++n) out->sumLen += hLen[static_cast<size_t>(n)];
  return true;
}

// ⑩ ws 镜像（官方查询：weightSpaceSize / TRAIN ws / rs —— 引擎按 desc+mode
// 校验；SA-0151 坑⑥/SA-0152 E7b 钉死 ws-1 → 2000）。
inline bool CheckRnnBwdWorkspace(int sym, cudnnHandle_t handle,
                                 const cudnnRNNDescriptor_t rnnDesc,
                                 const cudnnRNNDataDescriptor_t xDesc,
                                 size_t weightSpaceSize, size_t workSpaceSize,
                                 size_t reserveSpaceSize, RnnBwdShared* out) {
  auto reject = [sym](int reason) {
    RnnNoteReject(sym, reason);
    return false;
  };
  GetRnnWeightSpaceSizeFn getWsSize = ResolveGetRnnWeightSpaceSize();
  if (getWsSize == nullptr ||
      getWsSize(handle, rnnDesc, &out->wsOfficial) != CUDNN_STATUS_SUCCESS ||
      weightSpaceSize < out->wsOfficial) {
    return reject(kRejectWorkspace);
  }
  GetRnnTempSpaceSizesFn getTmp = ResolveGetRnnTempSpaceSizes();
  if (getTmp == nullptr ||
      getTmp(handle, rnnDesc, CUDNN_FWD_MODE_TRAINING, xDesc, &out->wsNeed,
             &out->rsNeed) != CUDNN_STATUS_SUCCESS ||
      workSpaceSize < out->wsNeed ||
      (out->rsNeed > 0 && reserveSpaceSize < out->rsNeed)) {
    return reject(kRejectWorkspace);
  }
  return true;
}

// ════════════════════════════════════════════════════════════════════════════
// 权重布局解码（fwd ⑪ 同构 + **偏移必须 == 模型**）
//   P2 内核按模型边界（k·H·V 等）分类 dW 区域 → tile 偏移与模型不一致即拒
//   （fwd 准入只验 dims/strides/bias 区 —— bwd 更严，报告申报）。
// ════════════════════════════════════════════════════════════════════════════

inline bool DecodeRnnBwdWeightLayout(int sym, cudnnHandle_t handle,
                                     const cudnnRNNDescriptor_t rnnDesc,
                                     size_t weightSpaceSize,
                                     const void* weightSpace, int V, int H,
                                     int P,
                                     opencuda::kernels::RnnFwdPLayout*
                                         outLayout) {
  auto reject = [sym](int reason) {
    RnnNoteReject(sym, reason);
    return false;
  };
  GetRnnWeightParamsFn getWp = ResolveGetRnnWeightParams();
  CreateTensorDescFn createTd = ResolveCreateTensorDesc();
  DestroyTensorDescFn destroyTd = ResolveDestroyTensorDesc();
  GetTensorNdDescriptorFn getNd = ResolveGetTensorNdDescriptor();
  if (getWp == nullptr || createTd == nullptr || destroyTd == nullptr ||
      getNd == nullptr) {
    return reject(kRejectDescGetter);
  }
  const long long HV = static_cast<long long>(H) * V;
  const long long HP = static_cast<long long>(H) * P;
  const bool hasProj = (P != H);
  const long long modelOff[9] = {
      0, HV, 2 * HV, 3 * HV,                       // lin0..3 W_i [H×V]
      4 * HV, 4 * HV + HP, 4 * HV + 2 * HP,        // lin4..7 W_h [H×P]
      4 * HV + 3 * HP, 4 * HV + 4 * HP};           // lin8  W_p [P×H]
  int okTiles = 0;
  for (int lin = 0; lin < 9; ++lin) {
    cudnnTensorDescriptor_t m = nullptr, b = nullptr;
    if (createTd(&m) != CUDNN_STATUS_SUCCESS ||
        createTd(&b) != CUDNN_STATUS_SUCCESS) {
      if (m) destroyTd(m);
      if (b) destroyTd(b);
      return reject(kRejectDescGetter);
    }
    // lin=8（W_p）：proj==hid → 无 W_p tile —— getter 可能返回退化或幻影
    // 合法 tile（fwd 准入同款修复，见 cudnn_rnn_common.h）→ 忽略置 -1。
    if (lin == 8 && !hasProj) {
      destroyTd(m);
      destroyTd(b);
      outLayout->tileOff[8] = -1;
      outLayout->tileCols[8] = 0;
      continue;
    }
    void* mAddr = nullptr;
    void* bAddr = nullptr;
    const cudnnStatus_t rc = getWp(handle, rnnDesc, 0, weightSpaceSize,
                                   weightSpace, lin, m, &mAddr, b, &bAddr);
    if (rc != CUDNN_STATUS_SUCCESS) {
      destroyTd(m);
      destroyTd(b);
      if (lin == 8 && !hasProj) {
        // proj==hid → 退化 tile（无 W_p；恒等投影）—— 合法。
        outLayout->tileOff[8] = -1;
        outLayout->tileCols[8] = 0;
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
    // ⚠️ getter 偏移 = 字节；内核 cfg 用元素索引（坑②）。
    if ((offBytes & 3) != 0) {
      return reject(kRejectWeightLayout);
    }
    const long long off = offBytes / 4;
    const long long elems =
        static_cast<long long>(ms.dims[1]) * static_cast<long long>(ms.dims[2]);
    if (off < 0 || elems <= 0) {
      if (lin == 8 && !hasProj) {
        outLayout->tileOff[8] = -1;
        outLayout->tileCols[8] = 0;
        continue;
      }
      return reject(kRejectWeightLayout);
    }
    // dims 校验：lin0..3 = [1,H,V]；lin4..7 = [1,H,P]；lin8 = [1,P,H]。
    const int expD1 = (lin <= 7) ? H : P;
    const int expD2 = (lin <= 3) ? V : (lin <= 7 ? P : H);
    if (ms.dims[1] != expD1 || ms.dims[2] != expD2 ||
        ms.strides[1] != ms.dims[2] || ms.strides[2] != 1) {
      return reject(kRejectWeightLayout);
    }
    // ⚠️ 偏移必须 == 模型（P2 区域分类依赖；fwd 准入无此严）。
    if (off != modelOff[lin]) {
      return reject(kRejectWeightLayout);
    }
    outLayout->tileOff[lin] = off;
    outLayout->tileCols[lin] = ms.dims[2];
    if (lin <= 7) ++okTiles;
  }
  if (okTiles != 8) {
    return reject(kRejectWeightLayout);
  }
  if (hasProj && outLayout->tileOff[8] < 0) {
    return reject(kRejectWeightLayout);  // proj!=hid 但 W_p 缺失。
  }
  // bias 区 = 矩阵区之后的尾部 8·H float（SA-0151 坑⑧：尾部非头部）。
  const long long matEnd =
      4 * HV + 4 * HP + (hasProj ? static_cast<long long>(P) * H : 0);
  const long long biasBytes =
      static_cast<long long>(weightSpaceSize) - matEnd * 4;
  if (biasBytes != 8LL * H * 4) {
    return reject(kRejectWeightLayout);
  }
  outLayout->biasOff = matEnd;
  return true;
}

// ════════════════════════════════════════════════════════════════════════════
// BwdData 准入 + 本地执行
// ════════════════════════════════════════════════════════════════════════════

struct RnnBwdDataLocal {
  opencuda::kernels::RnnBwdDataConfig cfg;
};

inline bool TryBuildLocalRnnBwdData(
    int sym, cudnnHandle_t handle, const cudnnRNNDescriptor_t rnnDesc,
    const int32_t devSeqLengths[], const cudnnRNNDataDescriptor_t yDesc,
    const void* y, const void* dy, const cudnnRNNDataDescriptor_t xDesc,
    void* dx, const cudnnTensorDescriptor_t hDesc, const void* hx,
    const void* dhy, void* dhx, const cudnnTensorDescriptor_t cDesc,
    const void* cx, const void* dcy, void* dcx, size_t weightSpaceSize,
    const void* weightSpace, size_t workSpaceSize, void* workSpace,
    size_t reserveSpaceSize, void* reserveSpace, RnnBwdDataLocal* local) {
  auto reject = [sym](int reason) {
    RnnNoteReject(sym, reason);
    return false;
  };
  // ① handle / desc。
  if (handle == nullptr || rnnDesc == nullptr || yDesc == nullptr ||
      xDesc == nullptr || hDesc == nullptr || cDesc == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 必需指针（dhy/dcy/dhx/dcx 可 null —— bwdsem④ 容忍面；镜像官方）。
  if (y == nullptr || dy == nullptr || dx == nullptr ||
      devSeqLengths == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (weightSpaceSize > 0 && weightSpace == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (workSpaceSize > 0 && workSpace == nullptr) {
    return reject(kRejectNullPointer);
  }
  // reserve：rsNeed > 0（TRAIN 恒正 —— rsscale 钉死）→ ⑩ 要求非空；此处镜像
  // E4（reserve NULL + rs>0 → 官方 2000）。
  if (reserveSpace == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③–⑨ 共享形态门。
  RnnBwdShared sh;
  if (!CheckRnnBwdForm(sym, handle, rnnDesc, xDesc, yDesc, hDesc, cDesc,
                       devSeqLengths, &sh)) {
    return false;
  }
  // ⑩ ws 镜像。
  if (!CheckRnnBwdWorkspace(sym, handle, rnnDesc, xDesc, weightSpaceSize,
                            workSpaceSize, reserveSpaceSize, &sh)) {
    return false;
  }
  // ⑩b dump 容量（workSpace 私有区：头部 + δz[T][N][4][H] + g_t[T][N][P]）。
  if (workSpaceSize < opencuda::kernels::RnnBwdDumpBytes(sh.T, sh.N, sh.H,
                                                         sh.P)) {
    return reject(kRejectReserveCap);
  }
  // ⑫ 私有 reserve（fwd 写的紧凑门控载荷）：magic + 维度 + sumLen + 容量。
  if (!CheckRnnPrivateReserve(sym, reserveSpace, reserveSpaceSize, sh.T, sh.N,
                              sh.H, sh.sumLen)) {
    return false;
  }
  // ⑪ 权重布局（偏移 == 模型）。
  opencuda::kernels::RnnBwdDataConfig& cfg = local->cfg;
  if (!DecodeRnnBwdWeightLayout(sym, handle, rnnDesc, weightSpaceSize,
                                weightSpace, sh.V, sh.H, sh.P, &cfg.pl)) {
    return false;
  }
  // ── cfg 组装 ──
  cfg.N = sh.N;
  cfg.T = sh.T;
  cfg.V = sh.V;
  cfg.H = sh.H;
  cfg.P = sh.P;
  cfg.hasProj = (sh.P != sh.H) ? 1 : 0;
  cfg.weightSpace = static_cast<const float*>(weightSpace);
  cfg.reserve =
      static_cast<const float*>(reserveSpace) +
      opencuda::kernels::kRnnReserveHeaderFloats;  // 载荷基址（头部已校验）
  cfg.seqLen = devSeqLengths;
  cfg.y = static_cast<const float*>(y);
  cfg.dy = static_cast<const float*>(dy);
  cfg.dx = static_cast<float*>(dx);
  cfg.hx = static_cast<const float*>(hx);
  cfg.cx = static_cast<const float*>(cx);
  cfg.dhy = static_cast<const float*>(dhy);
  cfg.dhx = static_cast<float*>(dhx);
  cfg.dcy = static_cast<const float*>(dcy);
  cfg.dcx = static_cast<float*>(dcx);
  cfg.dump = static_cast<float*>(workSpace);  // 内核写头部 + 实步 δz/g_t
  return true;
}

inline bool RunLocalRnnBwdData(int sym,
                               const opencuda::cudnn::StreamChoice& choice,
                               RnnBwdDataLocal* local) {
  const int rc = opencuda::kernels::LaunchRnnBwdData(local->cfg, choice.stream);
  return FinishRnnBwd(sym, "cudnnRNNBackwardData_v8", choice, rc);
}

// ════════════════════════════════════════════════════════════════════════════
// BwdWeights 准入 + 本地执行（仅 ADD；消费 BwdData 的 δ dump）
// ════════════════════════════════════════════════════════════════════════════

struct RnnBwdWeightsLocal {
  opencuda::kernels::RnnBwdWeightsConfig cfg;
};

inline bool TryBuildLocalRnnBwdWeights(
    int sym, cudnnHandle_t handle, const cudnnRNNDescriptor_t rnnDesc,
    const cudnnWgradMode_t addGrad, const int32_t devSeqLengths[],
    const cudnnRNNDataDescriptor_t xDesc, const void* x,
    const cudnnTensorDescriptor_t hDesc, const void* hx,
    const cudnnRNNDataDescriptor_t yDesc, const void* y,
    size_t weightSpaceSize, void* dweight, size_t workSpaceSize,
    void* workSpace, size_t reserveSpaceSize, void* reserveSpace,
    RnnBwdWeightsLocal* local) {
  auto reject = [sym](int reason) {
    RnnNoteReject(sym, reason);
    return false;
  };
  // ⓪ 仅 ADD（SET → 官方 3000 —— SA-0150 钉死 + dep⑥ 复核；转发保 rc 一致）。
  if (addGrad != CUDNN_WGRAD_MODE_ADD) {
    return reject(kRejectForm);
  }
  // ① handle / desc（BwdWeights 无 cDesc）。
  if (handle == nullptr || rnnDesc == nullptr || xDesc == nullptr ||
      yDesc == nullptr || hDesc == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 必需指针（dweight NULL → 官方 2000 —— E6 镜像；hx 可 null —— fwd 先例）。
  if (x == nullptr || dweight == nullptr || devSeqLengths == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (weightSpaceSize > 0 && dweight == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (workSpaceSize > 0 && workSpace == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (reserveSpace == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③–⑨ 共享形态门（cDesc = nullptr → 跳过 c 侧）。
  RnnBwdShared sh;
  if (!CheckRnnBwdForm(sym, handle, rnnDesc, xDesc, yDesc, hDesc, nullptr,
                       devSeqLengths, &sh)) {
    return false;
  }
  // ⑩ ws 镜像。
  if (!CheckRnnBwdWorkspace(sym, handle, rnnDesc, xDesc, weightSpaceSize,
                            workSpaceSize, reserveSpaceSize, &sh)) {
    return false;
  }
  // ⑩b dump 容量。
  if (workSpaceSize < opencuda::kernels::RnnBwdDumpBytes(sh.T, sh.N, sh.H,
                                                         sh.P)) {
    return reject(kRejectReserveCap);
  }
  // ⑫ 私有 reserve（门控载荷 —— dW_p 的 h̃ = o·tanh(c) 重算源）。
  if (!CheckRnnPrivateReserve(sym, reserveSpace, reserveSpaceSize, sh.T, sh.N,
                              sh.H, sh.sumLen)) {
    return false;
  }
  // ⑬ 私有 δ dump（BwdData 写的 δz/g_t —— dy 载体；链断 → 转发）。
  if (!CheckRnnPrivateDump(sym, workSpace, workSpaceSize, sh.T, sh.N, sh.H,
                           sh.P, sh.sumLen)) {
    return false;
  }
  // ⑪ 权重布局（偏移 == 模型；dweight 与 weightSpace 同布局 —— dwfit 钉死）。
  //    ⚠️ BwdWeights 签名**无 weightSpace 入参**（dW = δz⊗x/h 不需权重本身）——
  //    以 dweightSpace 为基址解码（getter 是官方布局 oracle，返回 base+off；
  //    dwfit 三配置实证 dweight 布局 == weightSpace 布局 → 相对偏移有效）。
  opencuda::kernels::RnnBwdWeightsConfig& cfg = local->cfg;
  if (!DecodeRnnBwdWeightLayout(sym, handle, rnnDesc, weightSpaceSize,
                                dweight, sh.V, sh.H, sh.P, &cfg.pl)) {
    return false;
  }
  // ── cfg 组装 ──
  const long long HV = static_cast<long long>(sh.H) * sh.V;
  const long long HP = static_cast<long long>(sh.H) * sh.P;
  const long long modelElems =
      4 * HV + 4 * HP + ((sh.P != sh.H) ? static_cast<long long>(sh.P) * sh.H
                                        : 0) +
      8LL * sh.H;
  cfg.N = sh.N;
  cfg.T = sh.T;
  cfg.V = sh.V;
  cfg.H = sh.H;
  cfg.P = sh.P;
  cfg.hasProj = (sh.P != sh.H) ? 1 : 0;
  cfg.wsElems = static_cast<int>(modelElems);
  cfg.reserve =
      static_cast<const float*>(reserveSpace) +
      opencuda::kernels::kRnnReserveHeaderFloats;
  cfg.seqLen = devSeqLengths;
  cfg.x = static_cast<const float*>(x);
  cfg.y = static_cast<const float*>(y);
  cfg.hx = static_cast<const float*>(hx);
  cfg.dweight = static_cast<float*>(dweight);
  cfg.dump =
      static_cast<const float*>(workSpace) +
      opencuda::kernels::kRnnBwdDumpHeaderFloats;  // 载荷基址（头部已校验）
  return true;
}

inline bool RunLocalRnnBwdWeights(int sym,
                                  const opencuda::cudnn::StreamChoice& choice,
                                  RnnBwdWeightsLocal* local) {
  const int rc =
      opencuda::kernels::LaunchRnnBwdWeights(local->cfg, choice.stream);
  return FinishRnnBwd(sym, "cudnnRNNBackwardWeights_v8", choice, rc);
}

}  // namespace rnn
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_RNN_BWD_COMMON_H_
