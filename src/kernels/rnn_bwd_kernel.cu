// OpenCuda · 自写内核 · cuDNN persistent RNN 反向（SA-0152 · T-cudnn-v1-rnn-bwd）
//
// ── 这个文件里有什么 / 没有什么 ──────────────────────────────────────────────
//
// 有：**只有** `__global__` 内核（2 个：rnn_bwd_data_kernel /
//     rnn_bwd_weights_kernel）+ 设备侧 helper。
//     没有：任何 host 代码（在 rnn_bwd_launcher.cc，驱动 API）。
//
// 内核被编译成 **PTX**（nvcc -ptx，compute_80），运行时由 CUDA 驱动
// cuModuleLoadData 加载 —— 与 rnn_fwd_kernel.cu 同一套机制。
//
// ── 语义 grounding（SA-0152 探针全表见 docs/reports/surface/SA-0152.md）──────
//
//   公式 = rnn_bwd_launcher.h 文件头（复步长 FD 参照逐元素验证 ~1e-8；
//   bwchain 矩阵钉死 dy 经 reserve 有状态传递 → 本地 dump 同构）。
//   前向中间量从私有 reserve 载荷读（出路 (b)）；δ 态写/读私有 dump 区。
//
// ── 数值 ─────────────────────────────────────────────────────────────────────
//
//   fp32 存储 + double 累加（与 fwd 核同款策略）。vs 官方干净 fp32 路径
//   （NVIDIA_TF32_OVERRIDE=0）预期 ~1e-6（容差档 models.cudnn_conv.fp32 覆盖；
//   实测见报告）；⚠️ 官方默认 TF32 → 默认环境差 ~1e-4..3e-4（申报；不复刻）。
//
// ── 并行化与确定性 ───────────────────────────────────────────────────────────
//
//   data：block = 样本 n；t 反向串行；共享内存 gcur[P]+dc[H]+ht[H]+dz[4H]。
//   weights：dweight 元素并行；(t,n) 求和序固定。无 atomic → 同输入 bitwise。
//
// ── 同步纪律 ─────────────────────────────────────────────────────────────────
//
//   所有 __syncthreads() 都在 block 一致路径上（pad 分支不触共享内存 —— 与
//   fwd 核同款；real 路径固定 4 次 sync/t）。

#include "kernels/rnn_bwd_launcher.h"

#include <cuda_runtime.h>

namespace opencuda {
namespace kernels {
namespace {

// reserve 载荷段基址（每 (t,n) 5 段 [i|f|g|o|c]，段宽 H）。
__device__ __forceinline__ const float* rnn_resv_seg(const float* pay, int tn,
                                                     int seg, int H) {
  return pay + ((size_t)tn * 5 + (size_t)seg) * (size_t)H;
}

}  // namespace

// ⚠️ __global__ 必须在匿名命名空间**外** + extern "C"（PTX 符号名 = 函数名）。

// ── BwdData：dx / dhx / dcx + δ dump（block = 样本 n；t 反向串行）────────────
extern "C" __global__ void rnn_bwd_data_kernel(RnnBwdDataConfig cfg, int pl) {
  (void)pl;  // v1 准入 numPL=1（单伪层）；保留形参对齐 fwd 核惯例。
  extern __shared__ float sm[];
  // 布局：gcur[P] | dc[H] | ht[H] | dz[4H]
  float* gcur = sm;
  float* dc = gcur + cfg.P;
  float* ht = dc + cfg.H;
  float* dz = ht + cfg.H;

  const int n = blockIdx.x;
  const int tid = threadIdx.x;
  const RnnFwdPLayout& L = cfg.pl;
  const float* ws = cfg.weightSpace;
  const float* pay = cfg.reserve;
  // dump 载荷基址（头部由 block0/tid0 写；dump == nullptr → 只算梯度不写）。
  float* dpay = cfg.dump ? cfg.dump + kRnnBwdDumpHeaderFloats : nullptr;
  if (cfg.dump && blockIdx.x == 0 && threadIdx.x == 0) {
    uint64_t* m = reinterpret_cast<uint64_t*>(cfg.dump);
    int32_t* h32 = reinterpret_cast<int32_t*>(cfg.dump);
    int sumLen = 0;
    for (int q = 0; q < cfg.N; ++q) sumLen += cfg.seqLen[q];
    m[0] = kRnnBwdDumpMagic;
    h32[2] = cfg.T;
    h32[3] = cfg.N;
    h32[4] = cfg.H;
    h32[5] = cfg.P;
    h32[6] = 1;       // version
    h32[7] = sumLen;  // ΣseqLen（BwdWeights 准入比对）
    for (int i = 8; i < kRnnBwdDumpHeaderFloats; ++i) h32[i] = 0;
  }
  // 紧凑 reserve 前缀和（样本 n 的实步占据步区间 [resvPrefix, resvPrefix+len)；
  // N ≤ 64 → 廉价；全线程冗余算）。
  int resvPrefix = 0;
  for (int m = 0; m < n; ++m) resvPrefix += cfg.seqLen[m];

  const float* wi[4];
  const float* wh[4];
  const float* wp = nullptr;
  for (int k = 0; k < 4; ++k) {
    wi[k] = ws + L.tileOff[k];
    wh[k] = ws + L.tileOff[4 + k];
  }
  if (cfg.hasProj && L.tileOff[8] >= 0) wp = ws + L.tileOff[8];

  const int len = cfg.seqLen[n];
  // 游标从 t = T-1 递减（dy/dx 布局 [T][N][·]）。
  float* dxout = cfg.dx + ((size_t)(cfg.T - 1) * cfg.N + n) * cfg.V;
  const float* dyout = cfg.dy + ((size_t)(cfg.T - 1) * cfg.N + n) * cfg.P;
  const size_t step = (size_t)cfg.N;  // ×维宽在循环递减处分别乘。

  for (int j = tid; j < cfg.H; j += blockDim.x) dc[j] = 0.0f;
  // gcur 初始 0（首轮 t=T-1 无来向；⚠️ SA-0152 初版漏初始化 + 载入循环覆写
  // 丢掉来向 —— 多步流断，FD 三方比对捕获）。
  for (int p = tid; p < cfg.P; p += blockDim.x) gcur[p] = 0.0f;
  __syncthreads();

  for (int t = cfg.T - 1; t >= 0; --t, dxout -= step * cfg.V,
                                 dyout -= step * cfg.P) {
    if (t >= len) {
      // pad 步：dx = 0（bwdsem① 钉死官方写 0）；状态不动；dump 不写。
      for (int v = tid; v < cfg.V; v += blockDim.x) dxout[v] = 0.0f;
      continue;
    }
    // dump 载荷段基址：δz 区 [T][N][4][H]；g_t 区紧随 [T][N][P]。
    const size_t tn = (size_t)t * cfg.N + n;
    float* dzSeg = nullptr;
    float* gSeg = nullptr;
    if (dpay) {
      dzSeg = dpay + tn * 4 * cfg.H;
      gSeg = dpay + (size_t)cfg.T * cfg.N * 4 * cfg.H + tn * cfg.P;
    }
    // g[t] = dy[t] + 来向 gcur（= W_h^T δz[t+1]；首轮 0）+ (t==len-1 ? dhy : 0)；
    // 同时落 dump（g_t 段）。⚠️ 来向必须叠加（SA-0152 初版覆写丢失 —— 见上）。
    // ⚠️ dhy 布局 [N][P] → 必须带样本 n 偏移（SA-0152 初版漏 n → 样本 1 用
    // 样本 0 的注入 —— FD 三方比对捕获）。
    for (int p = tid; p < cfg.P; p += blockDim.x) {
      double g = (double)dyout[p] + (double)gcur[p];
      if (t == len - 1 && cfg.dhy)
        g += (double)cfg.dhy[(size_t)n * cfg.P + p];
      gcur[p] = (float)g;
      if (gSeg) gSeg[p] = (float)g;
    }
    __syncthreads();
    // δh̃ = W_p^T g（proj==hid → 恒等）。
    for (int r = tid; r < cfg.H; r += blockDim.x) {
      double acc;
      if (!wp) {
        acc = (double)gcur[r];
      } else {
        acc = 0.0;
        for (int p = 0; p < cfg.P; ++p)
          acc += (double)gcur[p] * (double)wp[(size_t)p * cfg.H + r];
      }
      ht[r] = (float)acc;
    }
    __syncthreads();
    // 门值（紧凑 reserve）→ δc 更新 + δz（同时落 dump δz 段）。
    // 步索引 = resvPrefix + t（样本 n 的实步区间）。
    const int stepIdx = resvPrefix + t;
    const float* segI = rnn_resv_seg(pay, stepIdx, 0, cfg.H);
    const float* segF = rnn_resv_seg(pay, stepIdx, 1, cfg.H);
    const float* segG = rnn_resv_seg(pay, stepIdx, 2, cfg.H);
    const float* segO = rnn_resv_seg(pay, stepIdx, 3, cfg.H);
    const float* segC = rnn_resv_seg(pay, stepIdx, 4, cfg.H);
    for (int j = tid; j < cfg.H; j += blockDim.x) {
      const double iV = (double)segI[j];
      const double fV = (double)segF[j];
      const double gV = (double)segG[j];
      const double oV = (double)segO[j];
      const double tc = tanh((double)segC[j]);
      // δc_total = δh̃·o·(1-tc²) + δc_carry ⊙ f[t+1] + (t==len-1 ? dcy : 0)。
      // ⚠️ f[t+1] 乘项（SA-0152 单测 FD 自检捕获的初版漏乘 —— c[t+1] =
      // f[t+1]⊙c[t] + … → ∂c[t+1]/∂c[t] = f[t+1]）。
      double dct = (double)ht[j] * oV * (1.0 - tc * tc);
      if (t < len - 1) {
        dct += (double)dc[j] *
               (double)rnn_resv_seg(pay, stepIdx + 1, 1, cfg.H)[j];
      } else if (cfg.dcy) {
        // ⚠️ dcy 布局 [N][H] → 带样本 n 偏移（同上）。
        dct += (double)cfg.dcy[(size_t)n * cfg.H + j];
      }
      dc[j] = (float)dct;
      // c[t-1]（t==0 → cx；NULL → 0）。
      double cprev;
      if (t > 0) {
        cprev = (double)rnn_resv_seg(pay, stepIdx - 1, 4, cfg.H)[j];
      } else {
        cprev = cfg.cx ? (double)cfg.cx[(size_t)n * cfg.H + j] : 0.0;
      }
      const double di = dct * gV;
      const double df = dct * cprev;
      const double dgc = dct * iV;
      const double doG = (double)ht[j] * tc;  // δo = δh̃ ⊙ tanh(c)
      // ⚠️ sigmoid 导数 σ' = σ(1-σ)（SA-0152 初版误写 σ(1-σ²) —— FD 自检捕获；
      // tanh 导数 (1-g²) 无此问题）。
      const double z0 = di * iV * (1.0 - iV);
      const double z1 = df * fV * (1.0 - fV);
      const double z2 = dgc * (1.0 - gV * gV);
      const double z3 = doG * oV * (1.0 - oV);
      dz[j] = (float)z0;
      dz[cfg.H + j] = (float)z1;
      dz[2 * cfg.H + j] = (float)z2;
      dz[3 * cfg.H + j] = (float)z3;
      if (dzSeg) {
        dzSeg[j] = (float)z0;
        dzSeg[cfg.H + j] = (float)z1;
        dzSeg[2 * cfg.H + j] = (float)z2;
        dzSeg[3 * cfg.H + j] = (float)z3;
      }
    }
    __syncthreads();
    // dx[t] = W_i^T δz。
    for (int v = tid; v < cfg.V; v += blockDim.x) {
      double acc = 0.0;
      for (int k = 0; k < 4; ++k) {
        const float* rowk = wi[k];
        const int cols = (int)L.tileCols[k];
        for (int j = 0; j < cfg.H; ++j)
          acc += (double)rowk[(size_t)j * cols + v] *
                 (double)dz[k * cfg.H + j];
      }
      dxout[v] = (float)acc;
    }
    __syncthreads();
    // gnext = W_h^T δz → 覆盖 gcur（下一轮 t-1 的来向）。
    for (int p = tid; p < cfg.P; p += blockDim.x) {
      double acc = 0.0;
      for (int k = 0; k < 4; ++k) {
        const float* rowk = wh[k];
        const int cols = (int)L.tileCols[4 + k];
        for (int j = 0; j < cfg.H; ++j)
          acc += (double)rowk[(size_t)j * cols + p] *
                 (double)dz[k * cfg.H + j];
      }
      gcur[p] = (float)acc;
    }
    __syncthreads();
  }

  // dhx：len>0 → W_h^T δz[0]（= 循环后的 gcur）；**len==0 → 0**（⚠️ 官方
  // 丢弃 dhy —— SA-0152 钉死：len0 样本即使注入 dhy，官方 dhx=0（无实步 →
  // 无注入点）；数学语义 dhx=dhy（hy=hx 恒等）与官方偏离 —— 本地匹配官方，
  // 报告申报）。
  if (cfg.dhx) {
    for (int p = tid; p < cfg.P; p += blockDim.x) {
      const double acc = (len > 0) ? (double)gcur[p] : 0.0;
      cfg.dhx[(size_t)n * cfg.P + p] = (float)acc;
    }
  }
  // dcx：len>0 → δc[0] ⊙ f[0]（dc = δc_total[0]；f[0] = 本样本首实步 f 段）；
  // **len==0 → 0**（同 dhx —— 官方丢弃 dcy；数学语义 dcx=dcy 偏离，申报）。
  if (cfg.dcx) {
    for (int j = tid; j < cfg.H; j += blockDim.x) {
      double acc = 0.0;
      if (len > 0) {
        const double f0 =
            (double)rnn_resv_seg(pay, resvPrefix, 1, cfg.H)[j];
        acc = (double)dc[j] * f0;
      }
      cfg.dcx[(size_t)n * cfg.H + j] = (float)acc;
    }
  }
}

// ── BwdWeights：dW 元素并行累加（ADD：dweight += grad；消费 δ dump）──────────
extern "C" __global__ void rnn_bwd_weights_kernel(RnnBwdWeightsConfig cfg,
                                                  int pl) {
  (void)pl;
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((int)e >= cfg.wsElems) return;

  const int H = cfg.H, P = cfg.P, V = cfg.V;
  const long long HV = (long long)H * V;
  const long long HP = (long long)H * P;
  const long long PH = (long long)P * H;
  const long long matNoP = 4 * HV + 4 * HP;
  const long long matEnd = matNoP + (cfg.hasProj ? PH : 0);
  const RnnFwdPLayout& L = cfg.pl;

  // 区域分类（模型边界；准入已验证 getter 偏移 == 模型）。
  // 类型 0 = W_i / 1 = W_h / 2 = W_p / 3 = bias。
  int kind = 3;
  long long idx = (long long)e;
  if ((long long)e < 4 * HV) {
    kind = 0;
  } else if ((long long)e < matNoP) {
    kind = 1;
    idx -= 4 * HV;
  } else if (cfg.hasProj && (long long)e < matEnd) {
    kind = 2;
    idx -= matNoP;
  } else {
    idx -= matEnd;  // bias：vec = idx / H；j = idx % H。
  }

  const float* pay = cfg.reserve;
  const float* dpay = cfg.dump;  // 载荷基址（头部已 host 校验）。
  // dump 载荷：δz [T][N][4][H] 紧接 g_t [T][N][P]（网格布局）。
  // reserve 载荷：**紧凑布局**（实步区间）→ 外层样本 nn + 前缀和 running。
  const size_t dzRegionElems = (size_t)cfg.T * cfg.N * 4 * H;
  double acc = 0.0;
  int prefix = 0;  // Σ_{m<nn} seqLen[m]
  for (int nn = 0; nn < cfg.N; ++nn) {
    const int lenN = cfg.seqLen[nn];
    for (int t = 0; t < lenN; ++t) {
      const size_t tn = (size_t)t * cfg.N + nn;       // dump/x/y 网格索引
      const int stepIdx = prefix + t;                  // reserve 紧凑步索引
      if (kind == 0) {
        const int k = (int)(idx / HV);
        const long long r2 = idx % HV;
        const int j = (int)(r2 / V);
        const int v = (int)(r2 % V);
        const double dzv =
            (double)dpay[((tn * 4) + (size_t)k) * H + j];
        acc += dzv * (double)cfg.x[tn * V + v];
      } else if (kind == 1) {
        const int k = (int)(idx / HP);
        const long long r2 = idx % HP;
        const int j = (int)(r2 / P);
        const int r = (int)(r2 % P);
        // h[t-1]：t==0 → hx（NULL → 0）；t≥1 → y[t-1]（实步保证 t-1 < len）。
        double hv;
        if (t == 0) {
          hv = cfg.hx ? (double)cfg.hx[(size_t)nn * P + r] : 0.0;
        } else {
          hv = (double)cfg.y[((size_t)(t - 1) * cfg.N + nn) * P + r];
        }
        const double dzv =
            (double)dpay[((tn * 4) + (size_t)k) * H + j];
        acc += dzv * hv;
      } else if (kind == 2) {
        const int p = (int)(idx / H);
        const int r = (int)(idx % H);
        // h̃ = o ⊙ tanh(c)（紧凑 reserve 重算）。
        const float* segO = rnn_resv_seg(pay, stepIdx, 3, H);
        const float* segC = rnn_resv_seg(pay, stepIdx, 4, H);
        const double ht = (double)segO[r] * tanh((double)segC[r]);
        const double gt =
            (double)dpay[dzRegionElems + tn * P + p];  // g_t 段。
        acc += gt * ht;
      } else {
        const int vec = (int)(idx / H);
        const int j = (int)(idx % H);
        const int g = (vec < 4) ? vec : vec - 4;  // 双侧同值（dwfit 钉死）。
        const double dzv =
            (double)dpay[((tn * 4) + (size_t)g) * H + j];
        acc += dzv;
      }
    }
    prefix += lenN;
  }

  // 目标地址（tile 解码偏移 —— weightSpace 同布局）。
  float* dst = nullptr;
  if (kind == 0) {
    const int k = (int)(idx / HV);
    const long long r2 = idx % HV;
    const int j = (int)(r2 / V);
    const int v = (int)(r2 % V);
    dst = cfg.dweight + L.tileOff[k] + (size_t)j * L.tileCols[k] + v;
  } else if (kind == 1) {
    const int k = (int)(idx / HP);
    const long long r2 = idx % HP;
    const int j = (int)(r2 / P);
    const int r = (int)(r2 % P);
    dst = cfg.dweight + L.tileOff[4 + k] + (size_t)j * L.tileCols[4 + k] + r;
  } else if (kind == 2) {
    const int p = (int)(idx / H);
    const int r = (int)(idx % H);
    dst = cfg.dweight + L.tileOff[8] + (size_t)p * L.tileCols[8] + r;
  } else {
    const int vec = (int)(idx / H);
    const int j = (int)(idx % H);
    dst = cfg.dweight + L.biasOff + (size_t)vec * H + j;
  }
  *dst += (float)acc;  // ADD 语义（dep⑤：累加进调用方缓冲）。
}

}  // namespace kernels
}  // namespace opencuda
