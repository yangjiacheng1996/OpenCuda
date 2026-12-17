// OpenCuda · 自写内核 · cuDNN persistent RNN 前向（SA-0151 · T-cudnn-v1-rnn-fwd）
//
// ── 这个文件里有什么 / 没有什么 ──────────────────────────────────────────────
//
// 有：**只有** `__global__` 内核（1 个：rnn_fwd_kernel）+ 设备侧 helper。
//     没有：任何 host 代码（在 rnn_fwd_launcher.cc，驱动 API）。
//
// 内核被编译成 **PTX**（nvcc -ptx，compute_80），运行时由 CUDA 驱动
// cuModuleLoadData 加载 —— 与 ctc_kernel.cu / mha_kernel.cu 同一套机制。
//
// ── 语义 grounding（SA-0151 探针全表见 docs/reports/surface/SA-0151.md）──────
//
//   投影 LSTM（公式/权重布局/padding/布局逐条探针钉死，见 rnn_fwd_launcher.h
//   文件头）。净室依据：cuDNN 公开文档 LSTM 方程 + 黑盒行为学（特征图案注入）。
//
// ── 数值 ─────────────────────────────────────────────────────────────────────
//
//   fp32 存储 + double 累加（点积/门控）；状态逐 step 舍回 fp32（Mimic 官方
//   fp32 状态管线）。vs 官方干净 fp32（NVIDIA_TF32_OVERRIDE=0）~1e-6。
//   ⚠️ 官方默认 TF32 → 默认环境差 ~1e-4..3e-4（申报；本核不复刻 TF32）。
//
// ── 并行化（blockDim = 256；block = 样本 n；每伪层一 launch）──────────────────
//
//   t 循环串行；t 内线程映射门行 j（4 门点积）+ 投影行 p。共享内存：
//   x_t[maxV] + hprev[P] + c[H] + ht[H] + hnew[P]，maxV = max(V, D·P)
//   ≤ (512 + 512 + 512 + 512 + 512)·4 = 10KB（caps 内；launcher 同公式）。
//   确定性：无 atomic、顺序循环 → 同输入 bitwise 可复现。
//
// ── 同步纪律 ─────────────────────────────────────────────────────────────────
//
//   所有 __syncthreads() 都在 block 一致路径上（n = blockIdx.x；len/t 分支
//   block 一致 —— pad 跳过路径不触共享内存，real 路径固定 4 次 sync）。

#include "kernels/rnn_fwd_launcher.h"

#include <cuda_runtime.h>

namespace opencuda {
namespace kernels {
namespace {

// σ / tanh（double —— 门控在 double 域计算，状态舍回 fp32）。
__device__ __forceinline__ double rnn_sig(double v) {
  return 1.0 / (1.0 + exp(-v));
}

}  // namespace

// ⚠️ __global__ 必须在匿名命名空间**外** + extern "C"（PTX 符号名 = 函数名 ——
// ctc_kernel.cu 同款；匿名命名空间内的 __global__ 不可被 cuModuleGetFunction
// 按名解析）。
extern "C" __global__ void rnn_fwd_kernel(RnnFwdConfig cfg, int pl) {
  extern __shared__ float sm[];
  // 共享内存布局：x_t[maxV] | hprev[P] | c[H] | ht[H] | hnew[P]
  const int maxV = cfg.V > cfg.D * cfg.P ? cfg.V : cfg.D * cfg.P;
  float* x_t = sm;
  float* hprev = x_t + maxV;
  float* c = hprev + cfg.P;
  float* ht = c + cfg.H;
  float* hnew = ht + cfg.H;

  const int n = blockIdx.x;
  const int tid = threadIdx.x;
  const RnnFwdPLayout& L = cfg.pl[pl];
  const int layer = pl / cfg.D;
  const int dir = pl % cfg.D;
  const int Vin = (layer == 0) ? cfg.V : cfg.D * cfg.P;
  const float* xpl = (layer == 0) ? cfg.x : cfg.y;
  const float* ws = cfg.weightSpace;

  // 权重 tile 行基址（元素指针）。
  const float* wi[4];
  const float* wh[4];
  const float* wp = nullptr;
  for (int k = 0; k < 4; ++k) {
    wi[k] = (L.tileOff[k] >= 0) ? ws + L.tileOff[k] : nullptr;
    wh[k] = (L.tileOff[4 + k] >= 0) ? ws + L.tileOff[4 + k] : nullptr;
  }
  if (cfg.hasProj && L.tileOff[8] >= 0) wp = ws + L.tileOff[8];
  const float* bias = (L.biasOff >= 0) ? ws + L.biasOff : nullptr;

  // 初始状态（hx/cx null → 零；hDesc/cDesc 布局 [numPL][N][P|H]）。
  for (int j = tid; j < cfg.H; j += blockDim.x) {
    c[j] = cfg.cx ? cfg.cx[((size_t)pl * cfg.N + n) * cfg.H + j] : 0.0f;
  }
  for (int p = tid; p < cfg.P; p += blockDim.x) {
    hprev[p] = cfg.hx ? cfg.hx[((size_t)pl * cfg.N + n) * cfg.P + p] : 0.0f;
  }
  __syncthreads();

  const int len = cfg.seqLen[n];
  float* yout = cfg.y + ((size_t)0 * cfg.N + n) * (cfg.D * cfg.P) + dir * cfg.P;
  const size_t yStep = (size_t)cfg.N * (cfg.D * cfg.P);

  for (int t = 0; t < cfg.T; ++t, yout += yStep) {
    if (t >= len) {
      // pad 步（pad 探针钉死）：状态不更新；y 写 paddingFill。
      for (int p = tid; p < cfg.D * cfg.P; p += blockDim.x) {
        yout[p] = cfg.padFill;
      }
      continue;  // block 一致分支；不触共享内存 → 无需 sync。
    }
    // 载入 x_t。
    const float* xt = xpl + ((size_t)t * cfg.N + n) * Vin;
    for (int v = tid; v < Vin; v += blockDim.x) {
      x_t[v] = xt[v];
    }
    __syncthreads();
    // 门控（线程映射门行 j；4 门点积 double 累加）。
    for (int j = tid; j < cfg.H; j += blockDim.x) {
      double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;  // i, f, g, o
      if (bias) {
        // bias 块 side-major [i,f,g,o][i,f,g,o]：侧 A = vec k，侧 B = vec 4+k。
        a0 = (double)bias[j] + (double)bias[4 * cfg.H + j];
        a1 = (double)bias[cfg.H + j] + (double)bias[5 * cfg.H + j];
        a2 = (double)bias[2 * cfg.H + j] + (double)bias[6 * cfg.H + j];
        a3 = (double)bias[3 * cfg.H + j] + (double)bias[7 * cfg.H + j];
      }
      for (int k = 0; k < 4; ++k) {
        const float* rwi = wi[k] ? wi[k] + (size_t)j * L.tileCols[k] : nullptr;
        const float* rwh = wh[k] ? wh[k] + (size_t)j * L.tileCols[4 + k] : nullptr;
        double accK = 0.0;
        if (rwi) {
          for (int v = 0; v < Vin; ++v) accK += (double)rwi[v] * (double)x_t[v];
        }
        if (rwh) {
          for (int p = 0; p < cfg.P; ++p) accK += (double)rwh[p] * (double)hprev[p];
        }
        if (k == 0) a0 += accK;
        else if (k == 1) a1 += accK;
        else if (k == 2) a2 += accK;
        else a3 += accK;
      }
      const double iV = rnn_sig(a0);
      const double fV = rnn_sig(a1);
      const double gV = tanh(a2);
      const double oV = rnn_sig(a3);
      c[j] = (float)(fV * (double)c[j] + iV * gV);
      ht[j] = (float)(oV * tanh((double)c[j]));
    }
    __syncthreads();
    // 投影（h = P·h̃；proj==hid → 恒等）。
    for (int p = tid; p < cfg.P; p += blockDim.x) {
      double acc = 0.0;
      if (!wp) {
        acc = (double)ht[p];
      } else {
        const float* row = wp + (size_t)p * cfg.H;
        for (int r = 0; r < cfg.H; ++r) {
          acc += (double)row[r] * (double)ht[r];
        }
      }
      hnew[p] = (float)acc;
    }
    __syncthreads();
    // 写 y + 滚动 hprev。
    for (int p = tid; p < cfg.P; p += blockDim.x) {
      yout[p] = hnew[p];
      hprev[p] = hnew[p];
    }
    __syncthreads();
  }

  // 末态（hy/cy 可 null → 丢弃）。
  if (cfg.hy) {
    float* hyo = cfg.hy + ((size_t)pl * cfg.N + n) * cfg.P;
    for (int p = tid; p < cfg.P; p += blockDim.x) {
      hyo[p] = hprev[p];
    }
  }
  if (cfg.cy) {
    float* cyo = cfg.cy + ((size_t)pl * cfg.N + n) * cfg.H;
    for (int j = tid; j < cfg.H; j += blockDim.x) {
      cyo[j] = c[j];
    }
  }
}

}  // namespace kernels
}  // namespace opencuda
