// OpenCuda · 自写内核 · cuDNN conv legacy 族 C1（SA-0141 · T-cudnn-v1-c1-convlegacy）
//
// ── 这个文件里有什么 / 没有什么 ──────────────────────────────────────────────
//
// 有：**只有** `__global__` 内核（4 个）。
// 没有：任何 host 代码 —— host 代码在 c1_conv_launcher.cc（CUDA 驱动 API）。
//
// 内核被编译成 **PTX**（nvcc -ptx -arch=compute_80），运行时由 CUDA 驱动
// cuModuleLoadData 加载 —— 与 b1_smallops_kernel.cu 同一套机制。
//
// ── 语义 grounding（官方公开头 cudnn_cnn.h 文档公式 + SA-0141 值级探针实测，
//     证据链 ~/sa0141/probe_out/ + docs/reports/surface/SA-0141.md）────────────
//
//   ① c1_biasgrad_kernel —— cudnnConvolutionBackwardBias：
//        db[c] = alpha · Σ_{n,t} dy[n,c,t] + beta · db_old[c]
//      dy 布局 NCHW 连续 [N,C,S]（S=空间积）；官方实测：FLOAT/DOUBLE rc=0 且
//      与 CPU double 参照逐位一致（dyadic 图案）；BFLOAT16 官方 3000；HALF 官方
//      rc=0 但累加精度未钉死 → 准入面只放 FLOAT/DOUBLE（本内核同）。
//      5D dy（3D conv）官方 2000 → 准入面只收 rank-4。
//
//   ② c1_dgrad_kernel —— cudnnConvolutionBackwardData（cross-correlation 前向的
//      数据梯度 = 转置卷积的 gather 形式）：
//        dx[n,c,h,w] = alpha · Σ_{k,r,s} dy[n,k,p,q] · w[k,c,r,s]
//      其中 p = (h + pad_h − r·dil_h) / stride_h 必须整除且 ∈ [0,P)（q 同）。
//      官方实测：ALGO_0/1 fp32 与 CPU double 参照**逐位一致**（dyadic），
//      stride/dilation 几何同样逐位一致；HALF/BF16 = fp32 累加 + RN 舍出档。
//
//   ③ c1_wgrad_kernel —— cudnnConvolutionBackwardFilter（权重梯度 = 外积累加）：
//        dw[k,c,r,s] = alpha · Σ_{n,p,q} x[n,c, p·sh+r·dh−ph, q·sw+s·dw−pw] · dy[n,k,p,q]
//      越界项跳过（padding 区无贡献）。官方实测：ALGO_0/1/3 fp32 与 CPU double
//      参照逐位一致；累加序 = 本内核的 (n,p,q) 嵌套（确定性）。
//
//   ④ c1_fused_epilogue_kernel —— cudnnConvolutionBiasActivationForward 的第二段：
//      第一段（own-conv，ExecuteOwnConv）已把 y = alpha1·conv(x,w) 写入 y；
//      本内核做 y = Act(y + alpha2·z + bias[c])。官方实测：**仅 RELU(1)/IDENTITY(5)
//      准入**（SIGMOID/TANH/CLIPPED/ELU/SWISH → 3000）；fused 与分离路径
//      （conv+add+add+conv-beta+act）逐位一致 → 两段式实现在容差内忠实。
//      nanopt=0（NOT_PROPAGATE_NAN）下 RELU 的 NaN → 0（v > 0 为假）。
//
// ── 累加精度（红线：不追求 bitwise，容差档 = tolerance.json models.cudnn_conv）──
//
//   FLOAT/DOUBLE 输入 → **double 累加**（近精确；官方 fp32/fp64 舍入差 ~1e-7
//   相对，档内）；HALF/BF16 输入 → **fp32 累加**（镜像官方 fp32-累加语义，
//   SA-0138 own-conv 同款）→ RN 舍出到元素类型。
//
// ── 并行化与确定性 ───────────────────────────────────────────────────────────
//
//   biasgrad：一 block 一通道（grid=C，block=256）；线程跨步累加 + shared
//   树规约（固定形状 → 逐运行确定性）。
//   dgrad/wgrad/epilogue：一线程一输出元素 + grid-stride（固定累加序 → 确定）。
//   索引一律 64 位（极端形状 int32 溢出防御；sm_80 代价可忽略）。
//   **不用 __restrict__**（dgrad/wgrad 的 dx/dw 可能与输入别名？—— 官方 API
//   未承诺；beta=0 准入下输出全量覆写，别名安全按「同下标先读后写」处理）。

#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace {

// dtype 标签（与 cudnnDataType_t 数值一致；准入面已核对）。
constexpr int kDtypeFloat = 0;
constexpr int kDtypeDouble = 1;
constexpr int kDtypeHalf = 2;
constexpr int kDtypeBf16 = 9;

// 按 dtype 加载一个元素到 double（HALF/BF16 → fp32 域再 widening）。
__device__ inline double LoadAsDouble(const void* ptr, int dtype,
                                      long long index) {
  switch (dtype) {
    case kDtypeDouble:
      return static_cast<const double*>(ptr)[index];
    case kDtypeHalf:
      return static_cast<double>(__half2float(static_cast<const __half*>(ptr)[index]));
    case kDtypeBf16:
      return static_cast<double>(
          __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[index]));
    default:  // FLOAT
      return static_cast<double>(static_cast<const float*>(ptr)[index]);
  }
}

// 按 dtype 加载一个元素到 float（累加器用：FLOAT/DOUBLE → double 域由调用方
// 处理；这里只服务 HALF/BF16 的 fp32 累加路径）。
__device__ inline float LoadAsFloat(const void* ptr, int dtype,
                                    long long index) {
  switch (dtype) {
    case kDtypeHalf:
      return __half2float(static_cast<const __half*>(ptr)[index]);
    case kDtypeBf16:
      return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[index]);
    case kDtypeDouble:
      return static_cast<float>(static_cast<const double*>(ptr)[index]);
    default:
      return static_cast<const float*>(ptr)[index];
  }
}

// 按 dtype 舍出存储（alpha·acc 之后）。
__device__ inline void StoreDtype(void* ptr, int dtype, long long index,
                                  double value) {
  switch (dtype) {
    case kDtypeDouble:
      static_cast<double*>(ptr)[index] = static_cast<double>(value);
      break;
    case kDtypeHalf:
      static_cast<__half*>(ptr)[index] = __float2half(static_cast<float>(value));
      break;
    case kDtypeBf16:
      static_cast<__nv_bfloat16*>(ptr)[index] =
          __float2bfloat16(static_cast<float>(value));
      break;
    default:
      static_cast<float*>(ptr)[index] = static_cast<float>(value);
      break;
  }
}

}  // namespace

// ── ① bias 梯度归约：db[c] = α·Σ_{n,t} dy[n,c,t] + β·db[c] ──────────────────
extern "C" __global__ void c1_biasgrad_kernel(const void* dy, void* db,
                                              int dtype, int n_count,
                                              int c_count, long long spatial,
                                              double alpha, double beta) {
  const int c = static_cast<int>(blockIdx.x);
  if (c >= c_count) return;

  const long long terms = static_cast<long long>(n_count) * spatial;
  const long long base = static_cast<long long>(c) * spatial;
  const long long stride_n =
      static_cast<long long>(c_count) * spatial;  // 一个 batch 的跨距

  double acc = 0.0;
  for (long long i = static_cast<long long>(threadIdx.x); i < terms;
       i += blockDim.x) {
    const long long n = i / spatial;
    const long long t = i - n * spatial;
    acc += LoadAsDouble(dy, dtype, n * stride_n + base + t);
  }

  // block 树规约（blockDim=256 固定；形状固定 → 确定性）。
  __shared__ double smem[256];
  smem[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      smem[threadIdx.x] += smem[threadIdx.x + s];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    const double old = LoadAsDouble(db, dtype, c);  // 先读后写（in-place 安全）
    StoreDtype(db, dtype, c, alpha * smem[0] + beta * old);
  }
}

// ── ② dgrad（gather 形式）：dx[n,c,h,w] = α·Σ_{k,r,s} dy[n,k,p,q]·w[k,c,r,s] ─
extern "C" __global__ void c1_dgrad_kernel(
    const void* w, const void* dy, void* dx, int dtype, int n_count,
    int c_count, int h_size, int w_size, int k_count, int r_size, int s_size,
    int p_size, int q_size, int pad_h, int pad_w, int stride_h, int stride_w,
    int dil_h, int dil_w, double alpha, long long total) {
  const long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
  for (long long index = static_cast<long long>(blockIdx.x) * blockDim.x +
                           threadIdx.x;
       index < total; index += stride) {
    // NCHW 解码：index = ((n·C + c)·H + h)·W + w
    long long rem = index;
    const long long ww = rem % w_size;
    rem /= w_size;
    const long long hh = rem % h_size;
    rem /= h_size;
    const long long cc = rem % c_count;
    const long long nn = rem / c_count;

    double acc_d = 0.0;   // FLOAT/DOUBLE 累加器
    float acc_f = 0.0f;   // HALF/BF16 累加器（fp32，镜像官方）
    const bool use_double = (dtype == kDtypeFloat || dtype == kDtypeDouble);

    for (int kk = 0; kk < k_count; ++kk) {
      for (int rr = 0; rr < r_size; ++rr) {
        const long long th = hh + pad_h - static_cast<long long>(rr) * dil_h;
        if (th < 0 || th % stride_h != 0) continue;
        const long long pp = th / stride_h;
        if (pp < 0 || pp >= p_size) continue;
        for (int ss = 0; ss < s_size; ++ss) {
          const long long tw = ww + pad_w - static_cast<long long>(ss) * dil_w;
          if (tw < 0 || tw % stride_w != 0) continue;
          const long long qq = tw / stride_w;
          if (qq < 0 || qq >= q_size) continue;
          const long long dy_index =
              ((nn * k_count + kk) * p_size + pp) * q_size + qq;
          const long long w_index =
              ((kk * c_count + cc) * r_size + rr) * s_size + ss;
          if (use_double) {
            acc_d += LoadAsDouble(dy, dtype, dy_index) *
                     LoadAsDouble(w, dtype, w_index);
          } else {
            acc_f += LoadAsFloat(dy, dtype, dy_index) *
                     LoadAsFloat(w, dtype, w_index);
          }
        }
      }
    }
    StoreDtype(dx, dtype, index,
               use_double ? alpha * acc_d : static_cast<double>(alpha) * acc_f);
  }
}

// ── ③ wgrad（外积累加）：dw[k,c,r,s] = α·Σ_{n,p,q} x[...]·dy[n,k,p,q] ────────
extern "C" __global__ void c1_wgrad_kernel(
    const void* x, const void* dy, void* dw, int dtype, int n_count,
    int c_count, int h_size, int w_size, int k_count, int p_size, int q_size,
    int r_size, int s_size, int pad_h, int pad_w, int stride_h, int stride_w,
    int dil_h, int dil_w, double alpha, long long total) {
  const long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
  for (long long index = static_cast<long long>(blockIdx.x) * blockDim.x +
                           threadIdx.x;
       index < total; index += stride) {
    // KCRS 解码：index = ((k·C + c)·R + r)·S + s
    long long rem = index;
    const long long ss = rem % s_size;
    rem /= s_size;
    const long long rr = rem % r_size;
    rem /= r_size;
    const long long cc = rem % c_count;
    const long long kk = rem / c_count;

    double acc_d = 0.0;
    float acc_f = 0.0f;
    const bool use_double = (dtype == kDtypeFloat || dtype == kDtypeDouble);

    for (int nn = 0; nn < n_count; ++nn) {
      for (int pp = 0; pp < p_size; ++pp) {
        const long long ih =
            static_cast<long long>(pp) * stride_h + rr * dil_h - pad_h;
        if (ih < 0 || ih >= h_size) continue;
        for (int qq = 0; qq < q_size; ++qq) {
          const long long iw =
              static_cast<long long>(qq) * stride_w + ss * dil_w - pad_w;
          if (iw < 0 || iw >= w_size) continue;
          const long long x_index =
              ((nn * c_count + cc) * h_size + ih) * w_size + iw;
          const long long dy_index =
              ((nn * k_count + kk) * p_size + pp) * q_size + qq;
          if (use_double) {
            acc_d += LoadAsDouble(x, dtype, x_index) *
                     LoadAsDouble(dy, dtype, dy_index);
          } else {
            acc_f += LoadAsFloat(x, dtype, x_index) *
                     LoadAsFloat(dy, dtype, dy_index);
          }
        }
      }
    }
    StoreDtype(dw, dtype, index,
               use_double ? alpha * acc_d : static_cast<double>(alpha) * acc_f);
  }
}

// ── ④ fused epilogue：y = Act(y + alpha2·z + bias[c])（fp32；RELU/IDENTITY）──
extern "C" __global__ void c1_fused_epilogue_kernel(void* y, const void* z,
                                                    const void* bias,
                                                    int mode, float alpha2,
                                                    int pq_size, int k_count,
                                                    long long total) {
  const long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
  for (long long index = static_cast<long long>(blockIdx.x) * blockDim.x +
                           threadIdx.x;
       index < total; index += stride) {
    // y 布局 [N,K,P,Q] → 通道 = (index / (P·Q)) % K。
    const long long ch = (index / pq_size) % k_count;
    float v = static_cast<const float*>(y)[index] +
              alpha2 * static_cast<const float*>(z)[index] +
              static_cast<const float*>(bias)[ch];
    if (mode == 1) {  // RELU（nanopt=0：NaN > 0 为假 → 0 = 不传播）
      v = v > 0.0f ? v : 0.0f;
    }
    // mode == 5（IDENTITY）→ v 原样。
    static_cast<float*>(y)[index] = v;
  }
}
