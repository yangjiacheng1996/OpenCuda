// OpenCuda · 自写内核 · 批 C2b 归一化族（SA-0144 · T-cudnn-v1-c2b-misc）
//
// ── 这个文件里有什么 / 没有什么 ──────────────────────────────────────────────
//
// 有：**只有** `__global__` 内核（3 个：LRN 前向 / LRN 反向 / DivNorm 前向）。
// 没有：任何 host 代码 —— host 代码在 c2b_norm_launcher.cc（CUDA 驱动 API）。
//
// 内核被编译成 **PTX**（nvcc -ptx，compute_80），运行时由 CUDA 驱动
// cuModuleLoadData 加载 —— 与 bn_training_kernel.cu 同一套机制。
//
// ── 语义 grounding（SA-0144 探针全表见 docs/reports/surface/SA-0144.md）──────
//
//   * LRN 前向（lrn_formula / lrn_bounds / lrn_ranks / lrn_dtypes 探针钉死）：
//       y[i] = α_o·x[i]·(k + (α_d/lrnN)·Σ_{j∈W(c)} x[j]²)^(−β_d) + β_o·y_old[i]
//     W(c) = [c−lb, c+la]∩[0,C)，lb = (lrnN−1)/2，la = lrnN−lb−1（官方头
//     cudnn_ops_v9.h 钉死）；归约轴 = **dim1（通道）**；越界裁剪；
//     α_d/β_d/k 经官方 getter cudnnGetLRNDescriptor 读（double；官方头
//     「double parameters are cast to the tensor data type」→ 准入面 cast
//     float 后入内核）；dtype 只 FLOAT（BF16 官方 3000；DOUBLE/HALF 官方
//     值级对但 v1 只 fp32 内核 → 转发）；rank 3/4/5 官方值级全对
//     （rank-2 官方 2000）→ 内核只关心 (N, C, HW)，rank 无关。
//   * LRN 反向（lrn_bwd / lrn_bwd_blend / lrn_bwd_n4 探针钉死）：
//       base_i = k + (α_d/lrnN)·Σ_{j∈W(i)} x[j]²；D_i = base_i^(−β_d)
//       T_j      = Σ_{i∈Wrev(j)} dy[i]·x[i]·base_i^(−β_d−1)
//       Wrev(j)  = [j−la, j+lb]∩[0,C)   ← **反向窗**（j∈W(i) ⟺ i∈Wrev(j)；
//                 偶数 lrnN 时 Wrev ≠ W —— lrn_bwd_n4 探针钉死：rev 窗
//                 mismatch=0）
//       dx[j] = α_o·(D_j·dy[j] − 2·(α_d/lrnN)·β_d·x[j]·T_j) + β_o·dx_old[j]
//     **y 不被消费**（y_garbage 探针：垃圾 y 与正确 y 的 dx 逐位一致 ——
//     官方从 x 重算一切）；全写语义（sentinels 探针：预填 777 → 0 残留）。
//   * DivNorm 前向（divn_solve / divn_sweep / divn_rank5 探针钉死；
//     **means=NULL 准入面**）：
//       y[i] = α_o·x[i]·(k + (α_d/lrnN^nd)·Σ_{j∈W(i)} x[j]²)^(−β_d) + β_o·y_old[i]
//     W = **空间窗**（最后 nd = rank−2 维，每维 lrnN extent，越界裁剪）——
//     与 LRN 的 dim1 通道窗**不同轴**（第 21 次预警之判别结论：同族不同轴 →
//     独立内核，不共模板；α 缩放 α/lrnN vs α/lrnN^nd 亦不同）；
//     **分子 = x**（divn_means_sentinel 反解钉死 —— 但 means≠NULL 官方本
//     平台行为不稳：host 指针 no-op / device 图案毒化上下文 → 准入面只放
//     means=NULL，内核无 means 分支）；
//     lrnN ∈ {1..5} 值级全对（divn_sweep）；rank 4/5 值级全对（divn_rank5）；
//     全写语义（sentinels 探针）。
//
// ── 数值 ─────────────────────────────────────────────────────────────────────
//
//   float 域计算（powf）；官方 vs host-double 参照差 ~1e-7（fp32 舍入级，
//   探针实测）→ 容差档 models.cudnn_conv.fp32（1e-5/1e-4）覆盖。
//   LRN 反向的 T 归约：每线程独立重算窗口成员的 base_i（O(lrnN²) powf，
//   lrnN ≤ 16 → ≤ 256 次/线程 —— v1 规模可接受）；无 scratch、无原子、
//   单内核全写 → 失败后转发安全（官方全量覆写，sentinels 钉死）。
//
// ── 布局与并行化 ────────────────────────────────────────────────────────────
//
//   x/y/dx/dy 均连续（准入面核对 stride）；每线程一个元素（准入面已核
//   total ≤ int32）；block = 256。

#include <cuda_runtime.h>

// LRN 前向：每线程一个输出元素（dim1 通道窗归约）。
extern "C" __global__ void c2b_lrn_forward_kernel(
    const float* __restrict__ x, float* __restrict__ y, int c_count,
    long long hw, int lrn_n, float a_eff, float beta, float k,
    float alpha_o, float beta_o, long long total) {
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const long long chw = (long long)c_count * hw;
  const long long nbase = (tid / chw) * chw;  // n·C·HW
  const int c = (int)((tid % chw) / hw);
  const int s = (int)(tid % hw);
  const int lb = (lrn_n - 1) / 2;
  const int la = lrn_n - lb - 1;
  int lo = c - lb;
  if (lo < 0) lo = 0;
  int hi = c + la;
  if (hi > c_count - 1) hi = c_count - 1;
  float S = 0.0f;
  for (int j = lo; j <= hi; ++j) {
    const float v = x[nbase + (long long)j * hw + s];
    S += v * v;
  }
  const float den = k + a_eff * S;
  const float old = y[tid];
  y[tid] = alpha_o * x[tid] * powf(den, -beta) + beta_o * old;
}

// LRN 反向：每线程一个 dx 元素（通道窗；T 用反向窗 Wrev）。
extern "C" __global__ void c2b_lrn_backward_kernel(
    const float* __restrict__ x, const float* __restrict__ dy,
    float* __restrict__ dx, int c_count, long long hw, int lrn_n,
    float a_eff, float beta, float k, float alpha_o, float beta_o,
    long long total) {
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const long long chw = (long long)c_count * hw;
  const long long nbase = (tid / chw) * chw;
  const int c = (int)((tid % chw) / hw);
  const int s = (int)(tid % hw);
  const int lb = (lrn_n - 1) / 2;
  const int la = lrn_n - lb - 1;
  // W(j) = [c−lb, c+la]（前向窗 —— D_j 的 base）。
  int lo = c - lb;
  if (lo < 0) lo = 0;
  int hi = c + la;
  if (hi > c_count - 1) hi = c_count - 1;
  float Sj = 0.0f;
  for (int j = lo; j <= hi; ++j) {
    const float v = x[nbase + (long long)j * hw + s];
    Sj += v * v;
  }
  const float base_j = k + a_eff * Sj;
  const float Dj = powf(base_j, -beta);
  // Wrev(j) = [c−la, c+lb]（反向窗 —— T 的求和域）。
  int rlo = c - la;
  if (rlo < 0) rlo = 0;
  int rhi = c + lb;
  if (rhi > c_count - 1) rhi = c_count - 1;
  float T = 0.0f;
  for (int i = rlo; i <= rhi; ++i) {
    const long long off = nbase + (long long)i * hw + s;
    // base_i 重算（窗口 W(i) = [i−lb, i+la]）。
    int ilo = i - lb;
    if (ilo < 0) ilo = 0;
    int ihi = i + la;
    if (ihi > c_count - 1) ihi = c_count - 1;
    float Si = 0.0f;
    for (int j = ilo; j <= ihi; ++j) {
      const float v = x[nbase + (long long)j * hw + s];
      Si += v * v;
    }
    const float base_i = k + a_eff * Si;
    T += dy[off] * x[off] * powf(base_i, -beta - 1.0f);
  }
  const float grad = Dj * dy[tid] - 2.0f * a_eff * beta * x[tid] * T;
  const float old = dx[tid];
  dx[tid] = alpha_o * grad + beta_o * old;
}

// DivNorm 前向：每线程一个输出元素（**空间窗**归约，nd = 2 或 3）。
// dims 为空间各维尺寸（d0..d2；nd=2 时 d2 不用）；连续布局。
// ⚠️ 通道偏移判例（SA-0144 build4 测试钉死）：窗读的是**本通道**的空间邻域
//    → 基址必须是 nbase + c·spatial = tid − s（首版漏 c·spatial → 3/4 通道
//    读错 → mismatch=72/96 —— 与探针「官方 vs 参照」全绿不矛盾：探针没跑
//    我们的内核）。
extern "C" __global__ void c2b_divnorm_forward_kernel(
    const float* __restrict__ x, float* __restrict__ y, int c_count,
    long long spatial, int nd, int d0, int d1, int d2, int lrn_n,
    float a_eff, float beta, float k, float alpha_o, float beta_o,
    long long total) {
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const int s = (int)(tid % spatial);
  const long long cbase = tid - s;          // n·C·spatial + c·spatial（本通道基址）
  const int lb = (lrn_n - 1) / 2;
  const int la = lrn_n - lb - 1;
  // 解码 s → (h, w[, d])（行优先：最后一维变化最快）。
  int w = s % d1;
  int h = (s / d1) % d0;
  int dd = 0;
  if (nd == 3) {
    dd = s / ((long long)d0 * d1);
  }
  int wlo = w - lb;
  if (wlo < 0) wlo = 0;
  int whi = w + la;
  if (whi > d1 - 1) whi = d1 - 1;
  int hlo = h - lb;
  if (hlo < 0) hlo = 0;
  int hhi = h + la;
  if (hhi > d0 - 1) hhi = d0 - 1;
  float S = 0.0f;
  if (nd == 2) {
    for (int hh = hlo; hh <= hhi; ++hh) {
      for (int ww = wlo; ww <= whi; ++ww) {
        const float v = x[cbase + (long long)hh * d1 + ww];
        S += v * v;
      }
    }
  } else {
    int dlo = dd - lb;
    if (dlo < 0) dlo = 0;
    int dhi = dd + la;
    if (dhi > d2 - 1) dhi = d2 - 1;
    for (int ddj = dlo; ddj <= dhi; ++ddj) {
      for (int hh = hlo; hh <= hhi; ++hh) {
        for (int ww = wlo; ww <= whi; ++ww) {
          const float v = x[cbase + ((long long)ddj * d0 + hh) * d1 + ww];
          S += v * v;
        }
      }
    }
  }
  const float den = k + a_eff * S;
  const float old = y[tid];
  y[tid] = alpha_o * x[tid] * powf(den, -beta) + beta_o * old;
}
