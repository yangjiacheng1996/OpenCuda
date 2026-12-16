// OpenCuda · 自写内核 · 批 C2b PoolingBackward（SA-0144 · T-cudnn-v1-c2b-misc）
//
// 有：**只有** `__global__` 内核（2 个：MAX 路由 / AVG 均匀 scatter）。
// host 代码在 c2b_pooling_bwd_launcher.cc。
//
// ── 语义 grounding（SA-0144 探针全表见 docs/reports/surface/SA-0144.md）──────
//
//   * MAX(0) / MAX_DETERMINISTIC(3)（pb_basic / pb_ties / pb_y_consumed /
//     pb_nan 探针钉死）：每个输出位的 dy **路由到窗口内 x 的首个 argmax**
//     （行优先扫描；平局 → 第一个 —— pb_ties：x=[5,5,1,1] dy=3 → dx=[3,0,0,0]）；
//     nan_opt=NOT_PROPAGATE(0)：NaN 跳过（梯度给非 NaN 的最大值）；
//     nan_opt=PROPAGATE(1)：**首个 NaN 获胜**（pb_nan：dx=[0,0,0,1]）；
//     越界（padding 区）不参与；**y 不被消费**（pb_y_consumed：垃圾 y 与
//     正确 y 的 dx 逐位一致 —— 官方从 x 重算 argmax）。
//   * AVG_COUNT_INCLUDE_PADDING(1)：dx[窗内在界位] += dy/Π(window)
//     （pb_basic mode1 + pb_dump 逐位核对）。
//   * AVG_COUNT_EXCLUDE_PADDING(2)：dx[窗内在界位] += dy/count(在界位)；
//     全 padding 窗 → 不 scatter（pb_basic mode2）。
//   * 重叠窗（stride < window）**累加**（+= 语义；原子实现 → 重叠处浮点
//     加法次序不定 = 官方同类非确定面的同款性质，申报在案）。
//   * 全写语义（sentinels 探针：dx 预填 777 → 0 残留）→ 启动器先
//     cuMemsetD8Async 清零 dx，再原子累加（α_o=1/β_o=0 准入面下等价于
//     官方全量覆写）。
//   * 只准入 **nd=2**（2D 空间）：1D 官方 3000（pb_accept）；3D 官方 rc=0
//     但 MAX 平局语义未钉死（pb_3d mode0 mismatch=7 —— 3D 窗内出现图案
//     重复值 → 平局路由与 2D「首个」判据不同）→ v1 转发（申报在案）。
//   * dtype 只 FLOAT（DOUBLE/HALF/BF16 官方值级全对 —— pb_dtype_vals，
//     但 v1 只 fp32 内核 → 转发）。
//
// ── 布局与并行化 ────────────────────────────────────────────────────────────
//
//   x/dy/dx 连续 NCHW（准入面核对）；每线程一个**输出**元素；grid = ytotal
//   （≤ int32，准入面已核）；block = 256；dx 写入用 atomicAdd（重叠安全）。

#include <cuda_runtime.h>

// MAX / MAX_DETERMINISTIC：dy → 首个 argmax（NaN 语义见文件头）。
extern "C" __global__ void c2b_pool_bwd_max_kernel(
    const float* __restrict__ x, float* __restrict__ dx,
    const float* __restrict__ dy, int c_count, int xh, int xw, int yh,
    int yw, int win_h, int win_w, int pad_h, int pad_w, int str_h,
    int str_w, int nan_opt, long long ytotal) {
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= ytotal) return;
  const long long ysp = (long long)yh * yw;
  const int nc = (int)(tid / ysp);
  const int s = (int)(tid % ysp);
  const int oy = s / yw;
  const int ox = s % yw;
  const int n = nc / c_count;
  const int c = nc % c_count;
  const long long xbase = ((long long)n * c_count + c) * ((long long)xh * xw);
  const float dvo = dy[tid];
  // 行优先扫窗：先找 NaN（PROPAGATE 语义），再找首个最大值。
  int nan_x = -1;
  float best = 0.0f;
  int best_x = -1;
  for (int wy = 0; wy < win_h; ++wy) {
    const int iy = oy * str_h + wy - pad_h;
    if (iy < 0 || iy >= xh) continue;
    for (int wx = 0; wx < win_w; ++wx) {
      const int ix = ox * str_w + wx - pad_w;
      if (ix < 0 || ix >= xw) continue;
      const long long xoff = xbase + (long long)iy * xw + ix;
      const float v = x[xoff];
      const bool is_nan = isnan(v);
      if (is_nan) {
        if (nan_opt == 1 && nan_x < 0) nan_x = (int)xoff;
        continue;  // NOT_PROPAGATE：NaN 跳过
      }
      if (best_x < 0 || v > best) {
        best = v;
        best_x = (int)xoff;
      }
    }
  }
  if (nan_opt == 1 && nan_x >= 0) {
    atomicAdd(&dx[nan_x], dvo);
  } else if (best_x >= 0) {
    atomicAdd(&dx[best_x], dvo);
  }
}

// AVG_COUNT_INCLUDE_PADDING(1) / AVG_COUNT_EXCLUDE_PADDING(2)：均匀 scatter。
extern "C" __global__ void c2b_pool_bwd_avg_kernel(
    float* __restrict__ dx, const float* __restrict__ dy, int c_count,
    int xh, int xw, int yh, int yw, int win_h, int win_w, int pad_h,
    int pad_w, int str_h, int str_w, int mode, long long ytotal) {
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= ytotal) return;
  const long long ysp = (long long)yh * yw;
  const int nc = (int)(tid / ysp);
  const int s = (int)(tid % ysp);
  const int oy = s / yw;
  const int ox = s % yw;
  const int n = nc / c_count;
  const int c = nc % c_count;
  const long long xbase = ((long long)n * c_count + c) * ((long long)xh * xw);
  const float dvo = dy[tid];
  // EXCLUDE：先数在界位（分母）；INCLUDE：分母 = Π(window)。
  long long cnt = (long long)win_h * win_w;
  if (mode == 2) {
    cnt = 0;
    for (int wy = 0; wy < win_h; ++wy) {
      const int iy = oy * str_h + wy - pad_h;
      if (iy < 0 || iy >= xh) continue;
      for (int wx = 0; wx < win_w; ++wx) {
        const int ix = ox * str_w + wx - pad_w;
        if (ix < 0 || ix >= xw) continue;
        ++cnt;
      }
    }
    if (cnt == 0) return;  // 全 padding 窗 → 不 scatter（探针钉死）。
  }
  const float contrib = dvo / (float)cnt;
  for (int wy = 0; wy < win_h; ++wy) {
    const int iy = oy * str_h + wy - pad_h;
    if (iy < 0 || iy >= xh) continue;
    for (int wx = 0; wx < win_w; ++wx) {
      const int ix = ox * str_w + wx - pad_w;
      if (ix < 0 || ix >= xw) continue;
      atomicAdd(&dx[xbase + (long long)iy * xw + ix], contrib);
    }
  }
}
