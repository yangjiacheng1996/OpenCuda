// OpenCuda · 自写内核 · cuDNN legacy MHA（多头注意力）族（SA-0147 · T-cudnn-v1-mha）
//
// ── 这个文件里有什么 / 没有什么 ──────────────────────────────────────────────
//
// 有：**只有** `__global__` 内核（4 个：fwd / bwd_dq / bwd_dkdv / bwd_dw）+
//     设备侧 helper。没有：任何 host 代码（在 mha_launcher.cc，驱动 API）。
//
// 内核被编译成 **PTX**（nvcc -ptx，compute_80），运行时由 CUDA 驱动
// cuModuleLoadData 加载 —— 与 stf_sampler_kernel.cu 同一套机制。
//
// ── 语义 grounding（SA-0147 探针全表见 docs/reports/surface/SA-0147.md）──────
//
//   前向（P2/P3 探针钉死；nonsquare 干净 fp32 形状 vs 官方 3.3e-7）：
//     每头 i：qh = W_Q,i·q[t] + b_Q,i；kh = W_K,i·k[s] + b_K,i；vh 同；
//     scores[t][s] = sm·Σ_p qh[p]·kh[p][s]（s ∈ 窗 [lo[t], hi[t]) ∩ seqLenKV）；
//     P = softmax_s（减 max；CUDNN_SOFTMAX_ACCURATE）；
//     hh[p] = Σ_s P[s]·vh[p][s]；
//     out[t][o] = Σ_i Σ_p W_O,i[o][p]·hh_i[p] + b_O[o]（+ residual）。
//     oProj=0 → out[t] = 各头 hh_i 拼接。无效槽位（t ≥ seqLenQO）写 0。
//   权重打包布局：官方 GetMultiHeadAttnWeights 报告 dims=[nHeads,out,in] +
//     strides —— 一律按 strides 消费（Q/K/V head 交错、O head 分块，实测）。
//   反向（P4b 三方对照：解析 = 官方 = 数值伴随）：见 mha_launcher.h 文件头公式。
//   addGrad：SET 覆写 / ADD 累加（位级钉死）。
//
// ── 数值 ─────────────────────────────────────────────────────────────────────
//
//   fp32 存储 + **double 累加**（dot/softmax/归约）→ 与官方干净 fp32 路径
//   差 ~1e-6（容差档 models.cudnn_conv.fp32 覆盖）。
//   ⚠ 官方对 4-对齐小维度形状走低精度路径（~1e-2 相对噪声，P4a）→ 差分对照
//   用非 4-对齐形状；square 形状走「vs host double 参照」腿。
//
// ── 并行化（blockDim = 256）──────────────────────────────────────────────────
//
//   fwd/dq：block = (b,t)；dkdv：block = (b,s)；dw：一线程一权重元素
//   （顺序循环 → 确定性，无 atomic）。线程角色：p = tid 映射投影维（≤256），
//   s = tid 映射窗口位（winLen 可 > 256 → 步长循环），o = tid 映射输出维。
//   共享内存：scores/dP ≤ 4096 float（16KB×2）+ 向量 ≤ 256 float —— 静态
//   48KB 内。buffer 复用（draw 原位覆写 dP）压峰值。
//
// ── 同步纪律 ─────────────────────────────────────────────────────────────────
//
//   所有 __syncthreads() 都在 block 一致路径上（早退路径整块一致：t ≥ lenQO /
//   s ≥ lenKV 的零写分支在首个 sync 之前返回）。

#include "kernels/mha_launcher.h"

#include <cuda_runtime.h>

namespace opencuda {
namespace kernels {
namespace {

// ── reserve 头（配对凭证；16B = magic + 配置指纹）───────────────────────────
constexpr unsigned long long kMhaReserveMagic = 0x4F434D4841DB07ULL;

// ── 打包权重 / bias 读取（官方报告 strides；elem 单位）───────────────────────
__device__ __forceinline__ float mha_w(const MhaConfig& c, const float* w, int kind,
                                       int i, int o, int ci) {
  return w[c.wOff[kind] + (long long)i * c.wStr[kind][0] +
           (long long)o * c.wStr[kind][1] + (long long)ci * c.wStr[kind][2]];
}
__device__ __forceinline__ float mha_b(const MhaConfig& c, const float* w, int kind,
                                       int i, int o) {
  if (!c.biasOn || !c.wValid[kind]) return 0.0f;
  return w[c.wOff[kind] + (long long)i * c.wStr[kind][0] + (long long)o * c.wStr[kind][1]];
}

// ── 序列数据元素（恒等布局 axes={T,B,Bm,V}，beam=1）──────────────────────────
__device__ __forceinline__ float mha_at(const float* p, int t, int b, int v, int B,
                                        int vect) {
  return p[((long long)t * B + b) * vect + v];
}

// ── block 归约（max / sum；red 为共享暂存，调用方保证 ≥ 256 float）──────────
// ⚠️ 广播**必须经共享内存槽**（red[kMhaRedBcast]）：局部变量是 per-thread 的，
// `*out = v2`（out 指向调用方线程局部变量）只写得到线程 0 自己 → 其余线程读不到
// 归约结果（SA-0147 单测实锤：softmax max/sum 广播失败 → 除线程 0 外全错）。
constexpr int kMhaRedBcast = 31;  // red[0..7] 被两级归约占用；red[31] 空闲（blockDim=256）

__device__ float mha_warp_reduce(float val, int op_max) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    float other = __shfl_down_sync(0xFFFFFFFFu, val, offset);
    if (op_max) {
      if (other > val) val = other;
    } else {
      val += other;
    }
  }
  return val;
}
// 广播版：归约结果经共享槽 red[kMhaRedBcast] 送达**所有**线程的 *out。
__device__ void mha_block_reduce_bcast(float val, float* red, float* out, int tid,
                                       int nThreads, int op_max) {
  const int lane = tid & 31;
  const int warp = tid >> 5;
  val = mha_warp_reduce(val, op_max);
  if (lane == 0) red[warp] = val;
  __syncthreads();
  const int nWarps = (nThreads + 31) >> 5;
  float v2 = (tid < nWarps) ? red[tid] : (op_max ? -INFINITY : 0.0f);
  if (warp == 0) v2 = mha_warp_reduce(v2, op_max);
  if (tid == 0) red[kMhaRedBcast] = v2;  // 共享广播槽
  __syncthreads();
  *out = red[kMhaRedBcast];  // 所有线程读共享槽 → 各自局部
  __syncthreads();
}

// ── softmax（scores[0..winLen) 原位；red 暂存；广播 max/sum）─────────────────
__device__ void mha_softmax(float* scores, int winLen, float* red, int tid,
                            int nThreads) {
  if (winLen <= 0) return;
  float localMax = -INFINITY;
  for (int s = tid; s < winLen; s += nThreads)
    if (scores[s] > localMax) localMax = scores[s];
  float mx = 0.0f;
  mha_block_reduce_bcast(localMax, red, &mx, tid, nThreads, 1);
  float localSum = 0.0f;
  for (int s = tid; s < winLen; s += nThreads) {
    float e = (float)exp((double)scores[s] - (double)mx);
    scores[s] = e;
    localSum += e;
  }
  float sum = 0.0f;
  mha_block_reduce_bcast(localSum, red, &sum, tid, nThreads, 0);
  if (sum > 0.0f) {
    for (int s = tid; s < winLen; s += nThreads) scores[s] /= sum;
  }
}

// ── 相位 helper（线程角色：p = tid 映射投影/输出维；s = tid 映射窗口位）──────

// qh[p] = b_Q + Σ_ci W_Q,i[p][ci]·q[b,t,ci]（p = tid < qProj）
__device__ void mha_phase_qh(const MhaConfig& c, const float* w, const float* q,
                             int b, int t, int i, float* qh, int tid) {
  const int p = tid;
  if (p < c.qProj) {
    double acc = (double)mha_b(c, w, 4, i, p);
    for (int ci = 0; ci < c.qSize; ci++)
      acc += (double)mha_w(c, w, 0, i, p, ci) * (double)mha_at(q, t, b, ci, c.B, c.qSize);
    qh[p] = (float)acc;
  }
}
// kh(p, s) = b_K + Σ_ci W_K,i[p][ci]·k[b,s,ci]
__device__ float mha_kh(const MhaConfig& c, const float* w, const float* k, int b,
                        int s, int i, int p) {
  double acc = (double)mha_b(c, w, 5, i, p);
  for (int ci = 0; ci < c.kSize; ci++)
    acc += (double)mha_w(c, w, 1, i, p, ci) * (double)mha_at(k, s, b, ci, c.B, c.kSize);
  return (float)acc;
}
// vh(p, s) 同构
__device__ float mha_vh(const MhaConfig& c, const float* w, const float* v, int b,
                        int s, int i, int p) {
  double acc = (double)mha_b(c, w, 6, i, p);
  for (int ci = 0; ci < c.vSize; ci++)
    acc += (double)mha_w(c, w, 2, i, p, ci) * (double)mha_at(v, s, b, ci, c.B, c.vSize);
  return (float)acc;
}
// scores[s] = sm·Σ_p qh[p]·kh(p, loS+s)（s = tid 步长循环 < winLen）
__device__ void mha_phase_scores(const MhaConfig& c, const float* w, const float* k,
                                 int b, int loS, int winLen, int i, const float* qh,
                                 float* scores, int tid, int nThreads) {
  for (int s = tid; s < winLen; s += nThreads) {
    double dot = 0.0;
    for (int p = 0; p < c.qProj; p++)
      dot += (double)qh[p] * (double)mha_kh(c, w, k, b, loS + s, i, p);
    scores[s] = (float)(c.smScaler * dot);
  }
}
// hh[p] = Σ_s P[s]·vh(p, loS+s)（p = tid < vDim）
__device__ void mha_phase_hh(const MhaConfig& c, const float* w, const float* v, int b,
                             int loS, int winLen, int i, const float* scores,
                             float* hh, int tid) {
  const int p = tid;
  if (p < c.vDim) {
    double acc = 0.0;
    for (int s = 0; s < winLen; s++)
      acc += (double)scores[s] * (double)mha_vh(c, w, v, b, loS + s, i, p);
    hh[p] = (float)acc;
  }
}
// dhh[p] = Σ_o W_O,i[o][p]·dout[b,t,o]（p = tid < vDim；oProj=0 → 0）
__device__ void mha_phase_dhh(const MhaConfig& c, const float* w, const float* dout,
                              int b, int t, int i, float* dhh, int tid) {
  const int p = tid;
  if (p >= c.vDim) return;
  if (c.oProj <= 0) { dhh[p] = 0.0f; return; }
  double acc = 0.0;
  for (int o = 0; o < c.oProj; o++)
    acc += (double)mha_w(c, w, 3, i, o, p) * (double)mha_at(dout, t, b, o, c.B, c.oV);
  dhh[p] = (float)acc;
}
// dP[s] = Σ_p vh(p, loS+s)·dhh[p]（s = tid 步长 < winLen）
__device__ void mha_phase_dP(const MhaConfig& c, const float* w, const float* v, int b,
                             int loS, int winLen, int i, const float* dhh, float* dP,
                             int tid, int nThreads) {
  for (int s = tid; s < winLen; s += nThreads) {
    double acc = 0.0;
    for (int p = 0; p < c.vDim; p++)
      acc += (double)mha_vh(c, w, v, b, loS + s, i, p) * (double)dhh[p];
    dP[s] = (float)acc;
  }
}
// dqh[p] = Σ_s draw[s]·kh(p, loS+s)（p = tid < qProj；draw 原位 = dP buffer）
__device__ void mha_phase_dqh(const MhaConfig& c, const float* w, const float* k, int b,
                              int loS, int winLen, int i, const float* draw, float* dqh,
                              int tid) {
  const int p = tid;
  if (p >= c.qProj) return;
  double acc = 0.0;
  for (int s = 0; s < winLen; s++)
    acc += (double)draw[s] * (double)mha_kh(c, w, k, b, loS + s, i, p);
  dqh[p] = (float)acc;
}
// draw 原位：dP[s] = sm·P[s]·(dP[s] − row)（s = tid 步长）
__device__ void mha_phase_draw(const MhaConfig& c, const float* scores, float* dP,
                               float row, int winLen, int tid, int nThreads) {
  for (int s = tid; s < winLen; s += nThreads)
    dP[s] = (float)(c.smScaler * (double)scores[s] * ((double)dP[s] - (double)row));
}
// row = Σ_s P[s]·dP[s]（广播）
__device__ void mha_phase_row(const float* scores, const float* dP, int winLen,
                              float* red, float* out, int tid, int nThreads) {
  float local = 0.0f;
  for (int s = tid; s < winLen; s += nThreads)
    local += scores[s] * dP[s];
  mha_block_reduce_bcast(local, red, out, tid, nThreads, 0);
}

// ── 窗口有效位（host 配置 lo/hi + 设备 seqLen 裁剪）───────────────────────────
__device__ inline void mha_window(const MhaConfig& c, int t, int lenKV, int* loS,
                                  int* winLen) {
  int lo = c.loWin[t];
  int hi = c.hiWin[t];
  if (lo < 0) lo = 0;
  if (hi > lenKV) hi = lenKV;
  if (hi < lo) hi = lo;
  *loS = lo;
  *winLen = hi - lo;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 前向内核：block = (b, t)；grid = B·nQ
// ════════════════════════════════════════════════════════════════════════════
extern "C" __global__ void mha_forward_kernel(
    const MhaConfig cfg, const float* q, const float* k, const float* v,
    const float* residual, float* out, const float* weights,
    const int* devLenQO, const int* devLenKV, void* reserve,
    unsigned long long fingerprint, int writeReserve) {
  extern __shared__ float smem[];
  float* qh = smem;                    // [256]
  float* scores = smem + 256;          // [kMhaMaxK]
  float* hh = scores + kMhaMaxK;       // [256]
  float* outAcc = hh + 256;            // [256]
  float* red = outAcc + 256;           // [256]
  const int tid = threadIdx.x;
  const int nThreads = blockDim.x;
  const int b = blockIdx.x / cfg.nQ;
  const int t = blockIdx.x % cfg.nQ;

  // reserve 头（配对凭证）—— 块 (0,0) 写
  if (writeReserve && blockIdx.x == 0 && tid == 0) {
    unsigned long long* hdr = (unsigned long long*)reserve;
    hdr[0] = kMhaReserveMagic;
    hdr[1] = fingerprint;
  }

  const int lenQO = devLenQO ? devLenQO[b] : cfg.nQ;
  const int lenKV = devLenKV ? devLenKV[b] : cfg.nK;

  // 无效槽位：官方写 0（sentinel 探针钉死）
  if (t >= lenQO) {
    for (int o = tid; o < cfg.oV; o += nThreads)
      out[((long long)t * cfg.B + b) * cfg.oV + o] = 0.0f;
    return;
  }

  for (int o = tid; o < cfg.oV; o += nThreads) outAcc[o] = 0.0f;

  for (int i = 0; i < cfg.nHeads; i++) {
    mha_phase_qh(cfg, weights, q, b, t, i, qh, tid);
    __syncthreads();
    int loS = 0, winLen = 0;
    mha_window(cfg, t, lenKV, &loS, &winLen);
    mha_phase_scores(cfg, weights, k, b, loS, winLen, i, qh, scores, tid, nThreads);
    __syncthreads();
    mha_softmax(scores, winLen, red, tid, nThreads);
    __syncthreads();
    mha_phase_hh(cfg, weights, v, b, loS, winLen, i, scores, hh, tid);
    __syncthreads();
    // 输出投影累加（跨头；head 循环顺序 + 每地址单写者（o ≤ 256 = blockDim，
    // o = tid 映射）→ 普通 += 即确定，无 atomic 次序问题）
    if (cfg.oProj > 0) {
      for (int o = tid; o < cfg.oProj; o += nThreads) {
        double acc = 0.0;
        for (int p = 0; p < cfg.vDim; p++)
          acc += (double)mha_w(cfg, weights, 3, i, o, p) * (double)hh[p];
        outAcc[o] += (float)acc;
      }
    } else {
      for (int p = tid; p < cfg.vDim; p += nThreads)
        outAcc[i * cfg.vDim + p] = hh[p];
    }
    __syncthreads();
  }

  // 收尾：+ O bias + residual → out
  for (int o = tid; o < cfg.oV; o += nThreads) {
    double val = (double)outAcc[o];
    if (cfg.oProj > 0 && cfg.biasOn && cfg.wValid[7])
      val += (double)mha_b(cfg, weights, 7, 0, o);
    if (cfg.useResidual)
      val += (double)mha_at(residual, t, b, o, cfg.B, cfg.qSize);
    out[((long long)t * cfg.B + b) * cfg.oV + o] = (float)val;
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 反向数据梯度 · dQ：block = (b, t)；grid = B·nQ
// ════════════════════════════════════════════════════════════════════════════
extern "C" __global__ void mha_bwd_dq_kernel(const MhaConfig cfg, const float* q,
                                             const float* k, const float* v,
                                             const float* dout, float* dq,
                                             const float* weights,
                                             const int* devLenQO,
                                             const int* devLenKV) {
  extern __shared__ float smem[];
  float* qh = smem;                 // [256]
  float* scores = smem + 256;       // [kMhaMaxK]（softmax 后 = P）
  float* dP = scores + kMhaMaxK;    // [kMhaMaxK]（→ 原位 draw）
  float* dhh = dP + kMhaMaxK;       // [256]
  float* dqh = dhh + 256;           // [256]
  float* dqAcc = dqh + 256;         // [256]（qSize ≤ 256）
  float* red = dqAcc + 256;         // [256]
  const int tid = threadIdx.x;
  const int nThreads = blockDim.x;
  const int b = blockIdx.x / cfg.nQ;
  const int t = blockIdx.x % cfg.nQ;

  const int lenQO = devLenQO ? devLenQO[b] : cfg.nQ;
  const int lenKV = devLenKV ? devLenKV[b] : cfg.nK;

  if (t >= lenQO) {
    for (int ci = tid; ci < cfg.qSize; ci += nThreads)
      dq[((long long)t * cfg.B + b) * cfg.qSize + ci] = 0.0f;
    return;
  }

  for (int ci = tid; ci < cfg.qSize; ci += nThreads) dqAcc[ci] = 0.0f;

  for (int i = 0; i < cfg.nHeads; i++) {
    mha_phase_qh(cfg, weights, q, b, t, i, qh, tid);
    __syncthreads();
    int loS = 0, winLen = 0;
    mha_window(cfg, t, lenKV, &loS, &winLen);
    mha_phase_scores(cfg, weights, k, b, loS, winLen, i, qh, scores, tid, nThreads);
    __syncthreads();
    mha_softmax(scores, winLen, red, tid, nThreads);
    __syncthreads();
    mha_phase_dhh(cfg, weights, dout, b, t, i, dhh, tid);
    __syncthreads();
    mha_phase_dP(cfg, weights, v, b, loS, winLen, i, dhh, dP, tid, nThreads);
    __syncthreads();
    float row = 0.0f;
    mha_phase_row(scores, dP, winLen, red, &row, tid, nThreads);
    mha_phase_draw(cfg, scores, dP, row, winLen, tid, nThreads);
    __syncthreads();
    mha_phase_dqh(cfg, weights, k, b, loS, winLen, i, dP, dqh, tid);
    __syncthreads();
    // dq 累加（跨头；head 循环顺序 + 每地址单写者（ci ≤ 256）→ 确定性）
    for (int ci = tid; ci < cfg.qSize; ci += nThreads) {
      double acc = 0.0;
      for (int p = 0; p < cfg.qProj; p++)
        acc += (double)mha_w(cfg, weights, 0, i, p, ci) * (double)dqh[p];
      dqAcc[ci] += (float)acc;
    }
    __syncthreads();
  }

  for (int ci = tid; ci < cfg.qSize; ci += nThreads)
    dq[((long long)t * cfg.B + b) * cfg.qSize + ci] = dqAcc[ci];
}

// ════════════════════════════════════════════════════════════════════════════
// 反向数据梯度 · dK/dV：block = (b, s)；grid = B·nK
// ════════════════════════════════════════════════════════════════════════════
extern "C" __global__ void mha_bwd_dkdv_kernel(const MhaConfig cfg, const float* q,
                                               const float* k, const float* v,
                                               const float* dout, float* dk,
                                               float* dv, const float* weights,
                                               const int* devLenQO,
                                               const int* devLenKV) {
  extern __shared__ float smem[];
  float* qh = smem;                 // [256]
  float* scores = smem + 256;       // [kMhaMaxK]
  float* dP = scores + kMhaMaxK;    // [kMhaMaxK]
  float* dhh = dP + kMhaMaxK;       // [256]
  float* dkh = dhh + 256;           // [256]（当前头，跨 t 累加）
  float* dvh = dkh + 256;           // [256]
  float* dkAcc = dvh + 256;         // [256]（kSize ≤ 256）
  float* dvAcc = dkAcc + 256;       // [256]
  float* red = dvAcc + 256;         // [256]
  float* drawS = red + 256;         // [1]（当前 (t,i) 对本块 s 的 draw）
  const int tid = threadIdx.x;
  const int nThreads = blockDim.x;
  const int b = blockIdx.x / cfg.nK;
  const int s = blockIdx.x % cfg.nK;

  const int lenQO = devLenQO ? devLenQO[b] : cfg.nQ;
  const int lenKV = devLenKV ? devLenKV[b] : cfg.nK;

  if (s >= lenKV) {
    for (int ci = tid; ci < cfg.kSize; ci += nThreads)
      dk[((long long)s * cfg.B + b) * cfg.kSize + ci] = 0.0f;
    for (int ci = tid; ci < cfg.vSize; ci += nThreads)
      dv[((long long)s * cfg.B + b) * cfg.vSize + ci] = 0.0f;
    return;
  }

  for (int ci = tid; ci < cfg.kSize; ci += nThreads) dkAcc[ci] = 0.0f;
  for (int ci = tid; ci < cfg.vSize; ci += nThreads) dvAcc[ci] = 0.0f;

  for (int i = 0; i < cfg.nHeads; i++) {
    for (int p = tid; p < cfg.qProj; p += nThreads) dkh[p] = 0.0f;
    for (int p = tid; p < cfg.vDim; p += nThreads) dvh[p] = 0.0f;
    __syncthreads();

    for (int t = 0; t < cfg.nQ; t++) {
      if (t >= lenQO) continue;  // 无效 Q 槽位：官方输出写 0 → 梯度贡献 0
      // 本块 s 是否在本 t 的窗内？
      int loS = 0, winLen = 0;
      mha_window(cfg, t, lenKV, &loS, &winLen);
      const int inWin = (s >= loS && s < loS + winLen) ? 1 : 0;

      mha_phase_qh(cfg, weights, q, b, t, i, qh, tid);
      __syncthreads();
      mha_phase_scores(cfg, weights, k, b, loS, winLen, i, qh, scores, tid, nThreads);
      __syncthreads();
      mha_softmax(scores, winLen, red, tid, nThreads);
      __syncthreads();
      mha_phase_dhh(cfg, weights, dout, b, t, i, dhh, tid);
      __syncthreads();
      mha_phase_dP(cfg, weights, v, b, loS, winLen, i, dhh, dP, tid, nThreads);
      __syncthreads();
      float row = 0.0f;
      mha_phase_row(scores, dP, winLen, red, &row, tid, nThreads);
      // draw 对本块 s（单值）：drawS = sm·P[s-loS]·(dP[s-loS] − row)
      if (tid == 0) {
        drawS[0] = inWin
                       ? (float)(cfg.smScaler * (double)scores[s - loS] *
                                 ((double)dP[s - loS] - (double)row))
                       : 0.0f;
      }
      __syncthreads();
      // dkh[p] += drawS·qh[p]；dvh[p] += dhh[p]·P[s-loS]
      for (int p = tid; p < cfg.qProj; p += nThreads)
        dkh[p] += drawS[0] * qh[p];
      for (int p = tid; p < cfg.vDim; p += nThreads)
        dvh[p] += dhh[p] * (inWin ? scores[s - loS] : 0.0f);
      __syncthreads();
    }

    // 当前头收尾 → dkAcc/dvAcc（跨头累加；head 循环顺序 + 每地址单写者）
    for (int ci = tid; ci < cfg.kSize; ci += nThreads) {
      double acc = 0.0;
      for (int p = 0; p < cfg.kProj; p++)
        acc += (double)mha_w(cfg, weights, 1, i, p, ci) * (double)dkh[p];
      dkAcc[ci] += (float)acc;
    }
    for (int ci = tid; ci < cfg.vSize; ci += nThreads) {
      double acc = 0.0;
      for (int p = 0; p < cfg.vDim; p++)
        acc += (double)mha_w(cfg, weights, 2, i, p, ci) * (double)dvh[p];
      dvAcc[ci] += (float)acc;
    }
    __syncthreads();
  }

  for (int ci = tid; ci < cfg.kSize; ci += nThreads)
    dk[((long long)s * cfg.B + b) * cfg.kSize + ci] = dkAcc[ci];
  for (int ci = tid; ci < cfg.vSize; ci += nThreads)
    dv[((long long)s * cfg.B + b) * cfg.vSize + ci] = dvAcc[ci];
}

// ════════════════════════════════════════════════════════════════════════════
// 反向权重梯度：一线程一元素（4 组）；顺序 (b,t)/(b,s) 循环 → 确定性
// ════════════════════════════════════════════════════════════════════════════
//
// 每元素重算全套 per-(b,t,i) 状态（work 预算准入护栏压住规模 —— 域外转发）。
// 元素布局：[dWQ: H·P·S][dWK: H·kP·kS][dWV: H·vD·vS][dWO: H·O·vD]，
// 写入位置 = 官方打包布局（wOff/wStr）；SET 覆写 / ADD 累加（读旧值）。
extern "C" __global__ void mha_bwd_dw_kernel(const MhaConfig cfg, const float* q,
                                             const float* k, const float* v,
                                             const float* dout, float* dweights,
                                             const float* weights, int addGrad,
                                             const int* devLenQO,
                                             const int* devLenKV) {
  // 无共享内存 —— 逐线程串行重算（局部数组；work 预算准入护栏压住规模）。
  const int tid = threadIdx.x;
  const int e = blockIdx.x * blockDim.x + tid;

  const int nQ = cfg.nHeads * cfg.qProj * cfg.qSize;
  const int nK = cfg.nHeads * cfg.kProj * cfg.kSize;
  const int nV = cfg.nHeads * cfg.vDim * cfg.vSize;
  const int nO = cfg.nHeads * cfg.oProj * cfg.vDim;

  const int lenQOdefault = cfg.nQ;
  const int lenKVdefault = cfg.nK;

  if (e < nQ) {
    // dWQ[i][p][ci] = Σ_{b,t} dqh_i[p][t]·q[b,t,ci]
    int ci = e % cfg.qSize;
    int rem = e / cfg.qSize;
    int p = rem % cfg.qProj;
    int i = rem / cfg.qProj;
    double acc = 0.0;
    for (int b = 0; b < cfg.B; b++) {
      int lenQO = devLenQO ? devLenQO[b] : lenQOdefault;
      int lenKV = devLenKV ? devLenKV[b] : lenKVdefault;
      for (int t = 0; t < lenQO; t++) {
        // 重算 (b,t,i)：qh → scores → softmax → dhh → dP → row → draw → dqh[p]
        // 逐线程串行（局部数组）
        float lqh[256];
        for (int pp = 0; pp < cfg.qProj; pp++) {
          double accq = (double)mha_b(cfg, weights, 4, i, pp);
          for (int cc = 0; cc < cfg.qSize; cc++)
            accq += (double)mha_w(cfg, weights, 0, i, pp, cc) *
                    (double)mha_at(q, t, b, cc, cfg.B, cfg.qSize);
          lqh[pp] = (float)accq;
        }
        int loS = 0, winLen = 0;
        mha_window(cfg, t, lenKV, &loS, &winLen);
        float lscores[64];  // 准入护栏：dw 形状 winLen ≤ 64（域外转发）
        if (winLen > 64) continue;  // 防御（准入已拦）
        for (int s = 0; s < winLen; s++) {
          double dot = 0.0;
          for (int pp = 0; pp < cfg.qProj; pp++)
            dot += (double)lqh[pp] * (double)mha_kh(cfg, weights, k, b, loS + s, i, pp);
          lscores[s] = (float)(cfg.smScaler * dot);
        }
        {
          float mx = -INFINITY;
          for (int s = 0; s < winLen; s++) if (lscores[s] > mx) mx = lscores[s];
          float sum = 0.0f;
          for (int s = 0; s < winLen; s++) {
            lscores[s] = (float)exp((double)lscores[s] - (double)mx);
            sum += lscores[s];
          }
          if (sum > 0.0f) for (int s = 0; s < winLen; s++) lscores[s] /= sum;
        }
        // dhh（全 p）→ dP（暂存）→ row → draw（原位）→ dqh[p]
        float ldhh[256];
        for (int pp = 0; pp < cfg.vDim; pp++) {
          double a = 0.0;
          if (cfg.oProj > 0)
            for (int o = 0; o < cfg.oProj; o++)
              a += (double)mha_w(cfg, weights, 3, i, o, pp) *
                   (double)mha_at(dout, t, b, o, cfg.B, cfg.oV);
          ldhh[pp] = (float)a;
        }
        float ldraw[64];
        float row = 0.0f;
        for (int s = 0; s < winLen; s++) {
          double a = 0.0;
          for (int pp = 0; pp < cfg.vDim; pp++)
            a += (double)mha_vh(cfg, weights, v, b, loS + s, i, pp) * (double)ldhh[pp];
          ldraw[s] = (float)a;  // 暂存 dP
          row += lscores[s] * a;
        }
        for (int s = 0; s < winLen; s++)
          ldraw[s] = (float)(cfg.smScaler * (double)lscores[s] *
                             ((double)ldraw[s] - (double)row));
        double dqh_p = 0.0;
        for (int s = 0; s < winLen; s++)
          dqh_p += (double)ldraw[s] * (double)mha_kh(cfg, weights, k, b, loS + s, i, p);
        acc += dqh_p * (double)mha_at(q, t, b, ci, cfg.B, cfg.qSize);
      }
    }
    long long wIdx = cfg.wOff[0] + (long long)i * cfg.wStr[0][0] +
                     (long long)p * cfg.wStr[0][1] + (long long)ci * cfg.wStr[0][2];
    dweights[wIdx] = addGrad ? (dweights[wIdx] + (float)acc) : (float)acc;
  } else if (e < nQ + nK) {
    // dWK[i][p][ci] = Σ_{b,s} dkh_i[p][s]·k[b,s,ci]
    int ei = e - nQ;
    int ci = ei % cfg.kSize;
    int rem = ei / cfg.kSize;
    int p = rem % cfg.kProj;
    int i = rem / cfg.kProj;
    double acc = 0.0;
    for (int b = 0; b < cfg.B; b++) {
      int lenKV = devLenKV ? devLenKV[b] : lenKVdefault;
      int lenQO = devLenQO ? devLenQO[b] : lenQOdefault;
      for (int s = 0; s < lenKV; s++) {
        // dkh_i[p][s] = Σ_t draw_i[t][s]·qh_i[p][t]
        double dkh_ps = 0.0;
        for (int t = 0; t < lenQO; t++) {
          int loS = 0, winLen = 0;
          mha_window(cfg, t, lenKV, &loS, &winLen);
          if (!(s >= loS && s < loS + winLen)) continue;
          float lqh[256];
          for (int pp = 0; pp < cfg.qProj; pp++) {
            double accq = (double)mha_b(cfg, weights, 4, i, pp);
            for (int cc = 0; cc < cfg.qSize; cc++)
              accq += (double)mha_w(cfg, weights, 0, i, pp, cc) *
                      (double)mha_at(q, t, b, cc, cfg.B, cfg.qSize);
            lqh[pp] = (float)accq;
          }
          float lscores[64];
          if (winLen > 64) continue;
          for (int ss = 0; ss < winLen; ss++) {
            double dot = 0.0;
            for (int pp = 0; pp < cfg.qProj; pp++)
              dot += (double)lqh[pp] *
                     (double)mha_kh(cfg, weights, k, b, loS + ss, i, pp);
            lscores[ss] = (float)(cfg.smScaler * dot);
          }
          float mx = -INFINITY;
          for (int ss = 0; ss < winLen; ss++) if (lscores[ss] > mx) mx = lscores[ss];
          float sum = 0.0f;
          for (int ss = 0; ss < winLen; ss++) {
            lscores[ss] = (float)exp((double)lscores[ss] - (double)mx);
            sum += lscores[ss];
          }
          if (sum > 0.0f) for (int ss = 0; ss < winLen; ss++) lscores[ss] /= sum;
          float ldhh[256];
          for (int pp = 0; pp < cfg.vDim; pp++) {
            double a = 0.0;
            if (cfg.oProj > 0)
              for (int o = 0; o < cfg.oProj; o++)
                a += (double)mha_w(cfg, weights, 3, i, o, pp) *
                     (double)mha_at(dout, t, b, o, cfg.B, cfg.oV);
            ldhh[pp] = (float)a;
          }
          float row = 0.0f;
          float ldP = 0.0f;
          {
            double a = 0.0;
            for (int pp = 0; pp < cfg.vDim; pp++)
              a += (double)mha_vh(cfg, weights, v, b, s, i, pp) * (double)ldhh[pp];
            ldP = (float)a;
          }
          for (int ss = 0; ss < winLen; ss++) {
            double a = 0.0;
            for (int pp = 0; pp < cfg.vDim; pp++)
              a += (double)mha_vh(cfg, weights, v, b, loS + ss, i, pp) * (double)ldhh[pp];
            row += lscores[ss] * a;
          }
          float draw = (float)(cfg.smScaler * (double)lscores[s - loS] *
                               ((double)ldP - (double)row));
          dkh_ps += (double)draw * (double)lqh[p];
        }
        acc += dkh_ps * (double)mha_at(k, s, b, ci, cfg.B, cfg.kSize);
      }
    }
    long long wIdx = cfg.wOff[1] + (long long)i * cfg.wStr[1][0] +
                     (long long)p * cfg.wStr[1][1] + (long long)ci * cfg.wStr[1][2];
    dweights[wIdx] = addGrad ? (dweights[wIdx] + (float)acc) : (float)acc;
  } else if (e < nQ + nK + nV) {
    // dWV[i][p][ci] = Σ_{b,s} dvh_i[p][s]·v[b,s,ci]
    int ei = e - nQ - nK;
    int ci = ei % cfg.vSize;
    int rem = ei / cfg.vSize;
    int p = rem % cfg.vDim;
    int i = rem / cfg.vDim;
    double acc = 0.0;
    for (int b = 0; b < cfg.B; b++) {
      int lenKV = devLenKV ? devLenKV[b] : lenKVdefault;
      int lenQO = devLenQO ? devLenQO[b] : lenQOdefault;
      for (int s = 0; s < lenKV; s++) {
        double dvh_ps = 0.0;
        for (int t = 0; t < lenQO; t++) {
          int loS = 0, winLen = 0;
          mha_window(cfg, t, lenKV, &loS, &winLen);
          if (!(s >= loS && s < loS + winLen)) continue;
          float lqh[256];
          for (int pp = 0; pp < cfg.qProj; pp++) {
            double accq = (double)mha_b(cfg, weights, 4, i, pp);
            for (int cc = 0; cc < cfg.qSize; cc++)
              accq += (double)mha_w(cfg, weights, 0, i, pp, cc) *
                      (double)mha_at(q, t, b, cc, cfg.B, cfg.qSize);
            lqh[pp] = (float)accq;
          }
          float lscores[64];
          if (winLen > 64) continue;
          for (int ss = 0; ss < winLen; ss++) {
            double dot = 0.0;
            for (int pp = 0; pp < cfg.qProj; pp++)
              dot += (double)lqh[pp] *
                     (double)mha_kh(cfg, weights, k, b, loS + ss, i, pp);
            lscores[ss] = (float)(cfg.smScaler * dot);
          }
          float mx = -INFINITY;
          for (int ss = 0; ss < winLen; ss++) if (lscores[ss] > mx) mx = lscores[ss];
          float sum = 0.0f;
          for (int ss = 0; ss < winLen; ss++) {
            lscores[ss] = (float)exp((double)lscores[ss] - (double)mx);
            sum += lscores[ss];
          }
          if (sum > 0.0f) for (int ss = 0; ss < winLen; ss++) lscores[ss] /= sum;
          float ldhh[256];
          for (int pp = 0; pp < cfg.vDim; pp++) {
            double a = 0.0;
            if (cfg.oProj > 0)
              for (int o = 0; o < cfg.oProj; o++)
                a += (double)mha_w(cfg, weights, 3, i, o, pp) *
                     (double)mha_at(dout, t, b, o, cfg.B, cfg.oV);
            ldhh[pp] = (float)a;
          }
          // dvh_i[p][s] = Σ_t dhh_i[p][t]·P_i[t][s] —— 当前 t 的贡献：
          dvh_ps += ldhh[p] * lscores[s - loS];
        }
        acc += dvh_ps * (double)mha_at(v, s, b, ci, cfg.B, cfg.vSize);
      }
    }
    long long wIdx = cfg.wOff[2] + (long long)i * cfg.wStr[2][0] +
                     (long long)p * cfg.wStr[2][1] + (long long)ci * cfg.wStr[2][2];
    dweights[wIdx] = addGrad ? (dweights[wIdx] + (float)acc) : (float)acc;
  } else if (e < nQ + nK + nV + nO) {
    // dWO[i][o][p] = Σ_{b,t} hh_i[p][t]·dout[b,t,o]
    int ei = e - nQ - nK - nV;
    int p = ei % cfg.vDim;
    int rem = ei / cfg.vDim;
    int o = rem % cfg.oProj;
    int i = rem / cfg.oProj;
    double acc = 0.0;
    for (int b = 0; b < cfg.B; b++) {
      int lenQO = devLenQO ? devLenQO[b] : lenQOdefault;
      int lenKV = devLenKV ? devLenKV[b] : lenKVdefault;
      for (int t = 0; t < lenQO; t++) {
        float lqh[256];
        for (int pp = 0; pp < cfg.qProj; pp++) {
          double accq = (double)mha_b(cfg, weights, 4, i, pp);
          for (int cc = 0; cc < cfg.qSize; cc++)
            accq += (double)mha_w(cfg, weights, 0, i, pp, cc) *
                    (double)mha_at(q, t, b, cc, cfg.B, cfg.qSize);
          lqh[pp] = (float)accq;
        }
        int loS = 0, winLen = 0;
        mha_window(cfg, t, lenKV, &loS, &winLen);
        if (winLen > 64) continue;
        float lscores[64];
        for (int ss = 0; ss < winLen; ss++) {
          double dot = 0.0;
          for (int pp = 0; pp < cfg.qProj; pp++)
            dot += (double)lqh[pp] *
                   (double)mha_kh(cfg, weights, k, b, loS + ss, i, pp);
          lscores[ss] = (float)(cfg.smScaler * dot);
        }
        float mx = -INFINITY;
        for (int ss = 0; ss < winLen; ss++) if (lscores[ss] > mx) mx = lscores[ss];
        float sum = 0.0f;
        for (int ss = 0; ss < winLen; ss++) {
          lscores[ss] = (float)exp((double)lscores[ss] - (double)mx);
          sum += lscores[ss];
        }
        if (sum > 0.0f) for (int ss = 0; ss < winLen; ss++) lscores[ss] /= sum;
        double h_p = 0.0;
        for (int ss = 0; ss < winLen; ss++)
          h_p += (double)lscores[ss] *
                 (double)mha_vh(cfg, weights, v, b, loS + ss, i, p);
        acc += h_p * (double)mha_at(dout, t, b, o, cfg.B, cfg.oV);
      }
    }
    long long wIdx = cfg.wOff[3] + (long long)i * cfg.wStr[3][0] +
                     (long long)o * cfg.wStr[3][1] + (long long)p * cfg.wStr[3][2];
    dweights[wIdx] = addGrad ? (dweights[wIdx] + (float)acc) : (float)acc;
  }
}

}  // namespace kernels
}  // namespace opencuda
