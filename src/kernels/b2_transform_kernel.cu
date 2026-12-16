// OpenCuda · 自写内核 · cuDNN 批 B2 transform 族（SA-0140 · T-cudnn-v1-b2-transform）
//
// ── 这个文件里有什么 / 没有什么 ──────────────────────────────────────────────
//
// 有：**只有** `__global__` 内核。没有：任何 host 代码 —— host 侧启动器在
// b2_transform_launcher.cc（驱动 API，与 b1_smallops_launcher.cc 同一套机制）。
//
// 内核被编译成 **PTX**（nvcc -ptx -arch=compute_80），运行时由 CUDA 驱动用
// cuModuleLoadData 加载 —— 与 b1_smallops_kernel.cu 同一套机制。
//
// ── 覆盖的 3 个官方符号（准入面见 src/libcudart/cudnn/cudnn_b2_*.cc）─────────
//
//   cudnnIm2Col            ：b2_im2col_legacy_kernel
//   cudnnTransformTensor   ：b2_transform_elem_kernel
//   cudnnTransformTensorEx ：b2_transform_elem_kernel（destFormat=NCHW，与
//                            TransformTensor 同式）+ b2_transform_nhwc_kernel
//                            （destFormat=NHWC，rank-4 专用）
//
// ── 第 17 次预警复核（SA-0138 im2col 复用判别）──────────────────────────────
//
//   SA-0138 的 im2col_kernel / im2col_nd_kernel 是 **backend conv 内部路径**：
//   col 布局 [J=C·R·S][P·Q]、**每 batch 一份**（batch_index 参数，col 由
//   AcquireIm2ColBuffer 按单 batch 尺寸给）。legacy cudnnIm2Col（公开符号）的
//   输出布局是 **[J][N·P·Q]、batch 在列内**（index = j·(N·P·Q) + n·P·Q + p·Q + q）
//   —— SA-0140 值级探针逐元素判别（~/sa0140/probe_out/im2col_run1.out：
//   H1 假设 A/B/C/G 全 0 mismatch）。两者**公式同源**（j = c·R·S + r·S + s、
//   越界→0 的 padding 约定一致）但**布局不同** → 不能直接复用既有内核
//   （改既有内核 = 任务书明令禁止）→ **新内核**（三选一之三），布局按
//   legacy 语义新写；公式与 SA-0138 逐字同源（本仓库自有代码）。
//
// ── 语义 grounding（官方公开头 + SA-0140 值级探针实测，证据链
//    ~/sa0140/probe_out/*.out + docs/reports/surface/SA-0140.md）──────────────
//
//   cudnnIm2Col(handle, xDesc, x, wDesc, convDesc, colBuffer)：
//     col 行主序 [J=C·R·S][N·P·Q]：index = ((c·R·S + r·S + s)·N·P·Q)
//          + n·P·Q + p·Q + q；源 = x[n, c, p·sh + r·dh − ph, q·sw + s·dw − pw]，
//     越界 → **写 0**（padding 清零，探针 case B 实证：写入范围 = 全矩阵，
//     padding 区为 0）；纯字节搬运（FLOAT/DOUBLE/HALF/BFLOAT16 逐位 = 源）；
//     mode=CROSS_CORRELATION（CONVOLUTION = 核翻转 r→R−1−r —— 探针 G 实证，
//     但准入只放 CROSS_CORRELATION）；3D/1D → 官方 3000；INT8/UINT8 → 3000。
//
//   cudnnTransformTensor(handle, α, xDesc, x, β, yDesc, y)：
//     y = α·x + β·y（x/y 同形同步长 —— 准入面；纯 elementwise，线性下标
//     同偏移）；FLOAT/HALF/BFLOAT16 = float 计算后舍出（探针逐位实证）；
//     DOUBLE = double 全程；α/β 类型规则：DOUBLE 张量 → double*，其余 → float*
//     （探针复核：FLOAT 张量给 double 缓冲 → 官方读低 32 位）；
//     NaN/Inf 原样传播（HALF 探针实证）。
//
//   cudnnTransformTensorEx(handle, transDesc, α, srcDesc, src, β, destDesc, dest)：
//     transDesc 承载 fold/pad/destFormat —— **准入面只放「恒等 fold + 零 pad」**：
//     此时 dest 几何 = src 几何，destFormat=NCHW → 纯 elementwise（与
//     TransformTensor 同式，α=2/β=0.5 探针实证）；destFormat=NHWC（rank-4）→
//     NCHW→NHWC 布局转换（探针 fold1_nhwc 解码实证：dest 物理序 =
//     ((n·H+h)·W+w)·C+c）。fold>1 / pad≠0 / dest≠src 几何 → 转发（官方行为
//     复杂且 getter 读不全 —— 第 3/4 轮探针钉死的窄面）。
//
// ── dtype 与计算类型 ──────────────────────────────────────────────────────────
//
//   dtype 标签（cudnnDataType_t）：0=FLOAT 1=DOUBLE 2=HALF 9=BFLOAT16。
//   f32 路径：FLOAT/HALF/BFLOAT16 —— 载入转 float、float 计算、舍出回 dtype；
//   f64 路径：DOUBLE —— double 全程。α/β 同时传 float/double 两份，内核按
//   dtype 选用（启动器保证与 host 侧读取规则一致）。
//
// ── 并行化 ────────────────────────────────────────────────────────────────────
//
//   三个内核全部一维 grid-stride loop、每线程一元素、无 shared、无冲突。
//   索引一律 64 位（J·N·P·Q 极端形状 int32 溢出防御 —— 与 SA-0138 同款理由）。

#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace {

// ── dtype 标签 → 载入/舍出 ───────────────────────────────────────────────────
// 0=FLOAT 1=DOUBLE 2=HALF 9=BFLOAT16（准入面只有这四个）。
// ⚠️ 全部 __device__（被 __global__ 内核调用 —— 缺标注 = nvcc 报
// 「calling a __host__ function from a __global__ function」，本批实测坑）。

__device__ __forceinline__ float LoadAsFloat(const unsigned char* p,
                                             int dtype) {
  switch (dtype) {
    case 0: { float v; __builtin_memcpy(&v, p, 4); return v; }
    case 2: { __half h; __builtin_memcpy(&h, p, 2); return __half2float(h); }
    default: { __nv_bfloat16 b; __builtin_memcpy(&b, p, 2);
               return __bfloat162float(b); }
  }
}

__device__ __forceinline__ double LoadAsDouble(const unsigned char* p,
                                               int dtype) {
  double v;
  __builtin_memcpy(&v, p, 8);
  return v;
}

__device__ __forceinline__ void StoreFromFloat(void* p, int dtype, float v) {
  switch (dtype) {
    case 0: __builtin_memcpy(p, &v, 4); break;
    case 2: { __half h = __float2half(v); __builtin_memcpy(p, &h, 2); break; }
    default: { __nv_bfloat16 b = __float2bfloat16(v);
               __builtin_memcpy(p, &b, 2); break; }
  }
}

__device__ __forceinline__ void StoreFromDouble(void* p, int dtype,
                                                double v) {
  __builtin_memcpy(p, &v, 8);
}

// elementwise 计算体：y = α·x + β·y（同偏移；x/y 不别名 —— 准入面保证）。
// f32 路径（FLOAT/HALF/BFLOAT16）：float 计算；f64 路径（DOUBLE）：double 计算。
template <bool kDouble>
__device__ __forceinline__ void TransformElemBody(
    const unsigned char* x, unsigned char* y, int dtype, double alpha,
    double beta) {
  if (kDouble) {
    const double xv = LoadAsDouble(x, dtype);
    const double yv = LoadAsDouble(y, dtype);
    StoreFromDouble(y, dtype, alpha * xv + beta * yv);
  } else {
    const float xv = LoadAsFloat(x, dtype);
    const float yv = LoadAsFloat(y, dtype);
    StoreFromFloat(y, dtype, (float)(alpha * xv + beta * yv));
  }
}

}  // namespace

// ── cudnnIm2Col · legacy 布局内核 ────────────────────────────────────────────
//
// col index = (j · npq + colidx)，j = c·R·S + r·S + s，colidx = n·P·Q + p·Q + q；
// 源越界 → 写 0（padding 清零）。element_size ∈ {2,4,8} 字节整体搬运
// （im2col 只做收集不做算术 —— 位模式原样搬运，与 SA-0138 nd 内核同款理由；
//  新增 8 字节路径服务 DOUBLE —— legacy 官方支持 DOUBLE，SA-0138 内核只有 2/4）。
extern "C" __global__ void b2_im2col_legacy_kernel(
    const void* x_ptr, void* col_ptr, int element_size, int c_count,
    int h_size, int w_size, int r_size, int s_size, int p_size, int q_size,
    int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h,
    int dilation_w, long long npq, long long total) {
  // total = J · npq；npq = N·P·Q。
  const long long grid_stride =
      static_cast<long long>(blockDim.x) * gridDim.x;
  const long long start =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

  const long long rs_count = static_cast<long long>(r_size) * s_size;
  const long long pq_count = static_cast<long long>(p_size) * q_size;

  const char* x_bytes = static_cast<const char*>(x_ptr);
  char* col_bytes = static_cast<char*>(col_ptr);

  for (long long index = start; index < total; index += grid_stride) {
    // index → (j, colidx)
    const long long j = index / npq;
    const long long colidx = index - j * npq;
    // colidx → (n, p, q)：colidx = n·P·Q + p·Q + q
    const long long n = colidx / pq_count;
    const long long rem = colidx - n * pq_count;
    const long long p = rem / q_size;
    const long long q = rem - p * q_size;
    // j → (c, r, s)：j = c·R·S + r·S + s
    const long long c = j / rs_count;
    const long long rs = j - c * rs_count;
    const long long r = rs / s_size;
    const long long s = rs - r * s_size;

    // 源坐标（越界 → 写 0，这就是 padding 的实现 —— 探针 case B 实证）。
    const long long ih = p * stride_h + r * dilation_h - pad_h;
    const long long iw = q * stride_w + s * dilation_w - pad_w;

    const long long out_offset = index * element_size;
    if (ih >= 0 && ih < h_size && iw >= 0 && iw < w_size) {
      const long long x_index =
          (((n * c_count + c) * h_size + ih) * w_size + iw) * element_size;
      if (element_size == 8) {
        unsigned long long value = 0;
        __builtin_memcpy(&value, x_bytes + x_index, 8);
        __builtin_memcpy(col_bytes + out_offset, &value, 8);
      } else if (element_size == 4) {
        unsigned int value = 0;
        __builtin_memcpy(&value, x_bytes + x_index, 4);
        __builtin_memcpy(col_bytes + out_offset, &value, 4);
      } else {
        unsigned short value = 0;
        __builtin_memcpy(&value, x_bytes + x_index, 2);
        __builtin_memcpy(col_bytes + out_offset, &value, 2);
      }
    } else {
      for (int b = 0; b < element_size; ++b) {
        col_bytes[out_offset + b] = 0;
      }
    }
  }
}

// ── cudnnTransformTensor / cudnnTransformTensorEx(NCHW) · elementwise 内核 ───
//
// y[k] = α·x[k] + β·y[k]（x/y 同形同步长 → 同线性下标同偏移；x≠y —— 准入面）。
// dtype：0=FLOAT 2=HALF 9=BFLOAT16 走 f32 路径；1=DOUBLE 走 f64 路径。
// α/β 传双份（float/double），内核按 dtype 选用 —— 与 host 侧读取规则一致
// （DOUBLE 张量 → double*，其余 → float*；探针复核）。
extern "C" __global__ void b2_transform_elem_kernel(
    const void* x_ptr, void* y_ptr, int dtype, float alpha_f, double alpha_d,
    float beta_f, double beta_d, long long total) {
  const long long grid_stride =
      static_cast<long long>(blockDim.x) * gridDim.x;
  const long long start =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const unsigned char* x = static_cast<const unsigned char*>(x_ptr);
  unsigned char* y = static_cast<unsigned char*>(y_ptr);
  const int es = (dtype == 1) ? 8 : ((dtype == 0) ? 4 : 2);
  for (long long index = start; index < total; index += grid_stride) {
    const long long offset = index * es;
    if (dtype == 1) {
      TransformElemBody</*kDouble=*/true>(x + offset, y + offset, dtype,
                                          alpha_d, beta_d);
    } else {
      TransformElemBody</*kDouble=*/false>(x + offset, y + offset, dtype,
                                           (double)alpha_f, (double)beta_f);
    }
  }
}

// ── cudnnTransformTensorEx(NHWC, rank-4) · 布局转换内核 ──────────────────────
//
// src 连续 NCHW（index_src = ((n·C+c)·H+h)·W+w）；dest NHWC 打包
// （index_dest = ((n·H+h)·W+w)·C+c）。y = α·x + β·y（同式）。
// 探针 fold1_nhwc 解码实证（out = 1 21 41 2 22 42 … = NCHW 源按 NHWC 物理序 gather）。
extern "C" __global__ void b2_transform_nhwc_kernel(
    const void* x_ptr, void* y_ptr, int dtype, float alpha_f, double alpha_d,
    float beta_f, double beta_d, int n_count, int c_count, int h_size,
    int w_size, long long total) {
  const long long grid_stride =
      static_cast<long long>(blockDim.x) * gridDim.x;
  const long long start =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const unsigned char* x = static_cast<const unsigned char*>(x_ptr);
  unsigned char* y = static_cast<unsigned char*>(y_ptr);
  const int es = (dtype == 1) ? 8 : ((dtype == 0) ? 4 : 2);

  for (long long index = start; index < total; index += grid_stride) {
    // dest 线性下标（NHWC 物理序）→ (n, h, w, c)
    long long rem = index;
    const long long c = rem % c_count;
    rem /= c_count;
    const long long w = rem % w_size;
    rem /= w_size;
    const long long h = rem % h_size;
    const long long n = rem / h_size;
    // src 线性下标（连续 NCHW）。
    const long long hw = static_cast<long long>(h_size) * w_size;
    const long long src_index = (n * c_count + c) * hw + h * w_size + w;
    const long long dst_offset = index * es;
    const long long src_offset = src_index * es;
    if (dtype == 1) {
      TransformElemBody</*kDouble=*/true>(x + src_offset, y + dst_offset,
                                          dtype, alpha_d, beta_d);
    } else {
      TransformElemBody</*kDouble=*/false>(x + src_offset, y + dst_offset,
                                           dtype, (double)alpha_f,
                                           (double)beta_f);
    }
  }
}