// OpenCuda · 自写内核 · SpatialTf 采样族（SA-0146 · T-cudnn-v1-spatialtf）
//
// ── 这个文件里有什么 / 没有什么 ──────────────────────────────────────────────
//
// 有：**只有** `__global__` 内核（1 个：Sampler 前向）。没有：任何 host
// 代码（在 stf_sampler_launcher.cc，CUDA 驱动 API）。
//
// 没有 GridGenerator 内核 —— 该对符号是 **EP → W 弱桩**（stDesc 无公开
//     getter，grid 形状/dtype/rank 唯一来源是 stDesc → 本地路径不可行；
//     证据链见 docs/reports/surface/SA-0146.md §EP）。
// 没有 SamplerBackward 内核 —— 该符号是 **诚实出口 → W 弱桩**：官方 bwd
//     存在 stDesc 验证门（**stDesc 空间维必须 == dyDesc 空间维**，否则
//     2000 —— probe3 c1–c6 钉死），而 stDesc **无公开 getter** → 本地
//     路径无法验证该门 → 无法保证「st≠dy 时官方 2000 透传」（会伪造成功，
//     §5.3 红线）→ 维持 W。计算语义本身已钉死（sb/sb2 探针 bit-exact）并
//     记录于 docs/reports/surface/SA-0146.md（若 PM 裁决改判可复活）。
//
// 内核被编译成 **PTX**（nvcc -ptx，compute_80），运行时由 CUDA 驱动
// cuModuleLoadData 加载 —— 与 c2b_norm_kernel.cu 同一套机制。
//
// ── 语义 grounding（SA-0146 探针全表见 docs/reports/surface/SA-0146.md）──────
//
//   * Sampler 前向（sf_identity / sf_formula / sf_boundary / sf_alpha_beta /
//     sf_shapes / sf_dtype 探针钉死）：
//       y[n,c,oh,ow] = α·bilinear(x[n,c], grid[n,oh,ow]) + β·y_old[n,c,oh,ow]
//       坐标映射（align_corners=true 逆变换；coord0 判据 —— coord1 maxad 2.2）：
//         x_pix = (gx+1)·(W−1)/2 ，y_pix = (gy+1)·(H−1)/2
//       floor 约定（floor0 判据；round1 mismatch 48–120 拒）；
//       **零填充边界**（bound0 判据 —— 全部 OOB 用例 mismatch=0，含 far_out
//       y=0 精确；clamp/reflection mismatch=120 拒）；
//       逐通道采样（参照即逐通道 → mismatch=0 证明无跨通道混合）；
//       输出形状由 **yDesc** 驱动（ydesc6x7_st4x5 探针：stDesc 空间维无关，
//       fwd 无 stDesc 验证门 —— 8+ 探针实证）；
//       grid 布局 [N,OH,OW,2]、通道序 (x,y)（gg_layout 探针）；
//       grid/x/y dtype = **张量 desc dtype**（stDesc.dataType 调用时死亡 ——
//       stFLOAT_xDOUBLE / stDOUBLE_xFLOAT 两个不匹配组合都按张量 dtype 走且
//       值级全对 → 本地路径无需读 stDesc）；
//       α/β = host 标量，类型随张量 dtype（FLOAT→float*；HALF→float*；
//       DOUBLE→double* —— sf_half_falpha / sf_double_falpha 探针；本内核
//       v1 只 FLOAT 准入 → float*）；blend 语义已实现（4 组 α/β 探针
//       mismatch=0 —— 与 c2b 不同，本族**不限** 1.0/0.0）；
//       全写语义（y 全量覆写 —— 但 β blend 读 y_old 是官方契约 in/out）。
//
// ── 数值 ─────────────────────────────────────────────────────────────────────
//
//   坐标/权重/累加走 **double**（grid 值 fp32 → 展宽），存储舍出 float；
//   与官方差 ~1e-7（fp32 舍入级）→ 容差档 models.cudnn_conv.fp32（1e-5/1e-4）
//   覆盖（与 c2b 同水位线）。
//
// ── 尖锐边（文档化，不探针钉死）──────────────────────────────────────────────
//
//   grid 坐标恰落像素整数边界时双线性权重连续（值无跳变）；NaN/Inf/超大
//   grid 值 → 全角点 OOB → 贡献 0（官方行为未定义区，文档化；CoordOk 护栏
//   同时避免整型转换 UB）。
//
// ── 布局与并行化 ────────────────────────────────────────────────────────────
//
//   x/y/grid 均连续（准入面核对 stride）；每线程一个输出元素（准入面已核
//   total ≤ int32）；block = 256。

#include <cuda_runtime.h>

namespace {

// 坐标合法性护栏：超出此范围的 xpix/ypix 视为全角点 OOB（零填充 → 贡献 0），
// 同时避免 (long long) 转换未定义行为（NaN/Inf/超大 grid 值）。
// ⚠️ 必须 __device__ 注记（nvcc 默认把 .cu 内非内核函数当 __host__ ——
// 匿名命名空间 + 无注记 → 设备调用报错，SA-0146 build1 实测）。
__device__ __forceinline__ bool CoordOk(double v) {
  return v > -1.0e9 && v < 1.0e9;
}

}  // namespace

// Sampler 前向：每线程一个输出元素（逐通道双线性采样，零填充）。
// y 是 in/out（β blend 读 y_old —— 官方契约；同址一读一写，每线程安全）。
extern "C" __global__ void stf_sampler_forward_kernel(
    const float* __restrict__ x, const float* __restrict__ grid,
    const float* __restrict__ y_old, float* __restrict__ y, int c_count,
    int h_in, int w_in, int oh_out, int ow_out, float alpha, float beta,
    long long total) {
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const long long spatial_out = (long long)oh_out * ow_out;
  const long long chw = (long long)c_count * spatial_out;
  const int n = (int)(tid / chw);
  const int c = (int)((tid % chw) / spatial_out);
  const int s = (int)(tid % spatial_out);
  const long long g = (long long)n * spatial_out + s;
  const double gx = (double)grid[g * 2];
  const double gy = (double)grid[g * 2 + 1];
  // align_corners=true 逆变换（探针钉死；double 域）。
  const double xpix = (gx + 1.0) * (0.5 * (double)(w_in - 1));
  const double ypix = (gy + 1.0) * (0.5 * (double)(h_in - 1));
  double acc = 0.0;
  if (CoordOk(xpix) && CoordOk(ypix)) {
    const double x0d = floor(xpix);
    const double y0d = floor(ypix);
    const double fx = xpix - x0d;
    const double fy = ypix - y0d;
    const long long x0 = (long long)x0d;
    const long long y0 = (long long)y0d;
    const long long xbase =
        ((long long)n * c_count + c) * (long long)h_in * w_in;
    for (int dy = 0; dy < 2; ++dy) {
      const long long iy = y0 + dy;
      if (iy < 0 || iy >= h_in) continue;  // 零填充
      const double wy = dy ? fy : (1.0 - fy);
      for (int dx = 0; dx < 2; ++dx) {
        const long long ix = x0 + dx;
        if (ix < 0 || ix >= w_in) continue;
        const double wx = dx ? fx : (1.0 - fx);
        acc += wx * wy * (double)x[xbase + iy * w_in + ix];
      }
    }
  }
  y[tid] = (float)((double)alpha * acc + (double)beta * (double)y_old[tid]);
}
