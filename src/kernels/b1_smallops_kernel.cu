// OpenCuda · 自写内核 · cuDNN 批 B1 小算子（SA-0139 · T-cudnn-v1-b1-smallops）
//
// ── 这个文件里有什么 / 没有什么 ──────────────────────────────────────────────
//
// 有：**只有** `__global__` 内核（+ 其 device 辅助 + 模板计算体）。
// 没有：任何 host 代码 —— host 侧启动器在 b1_smallops_launcher.cc。
//
// 内核被编译成 **PTX**（nvcc -ptx -arch=compute_80），运行时由 CUDA 驱动用
// cuModuleLoadData 加载 —— 与 bn_inference_kernel.cu 同一套机制。
//
// ── 覆盖的 8 个官方符号（准入面见 src/libcudart/cudnn/cudnn_b1_*.cc）──────────
//
//   softmax 前向/反向   ：b1_softmax_forward_f32/f64 · b1_softmax_backward_f32/f64
//   activation 前向/反向：b1_activation_forward_f32/f64 · b1_activation_backward_f32/f64
//   optensor            ：b1_optensor_f32/f64
//   reducetensor        ：b1_reducetensor_f32/f64
//   addtensor           ：b1_addtensor_f32/f64
//   scaletensor         ：b1_scaletensor_f32/f64
//
// f32 = FLOAT/HALF/BFLOAT16（float 计算，half/bf16 输入舍入入、输出舍出）；
// f64 = DOUBLE（double 计算）。**每 op 两个 extern "C" 包装**（符号名稳定，
// cuModuleGetFunction 按名取）；计算体是模板 device 函数（去重）。
//
// ── 语义 grounding（官方公开头 cudnn_ops.h + SA-0139 值级探针实测，证据链
//    ~/sa0139/probe_out/*.out + docs/reports/surface/SA-0139.md）──────────────
//
//   softmax（y = α·softmax(x) + β·y_old；准入只放 α=1,β=0）：
//     FAST(0)    ：朴素 exp/Σexp（**不减 max** —— 大值溢出→NaN，探针实证）；
//     ACCURATE(1)：减 max；LOG(2)：(x−max) − log(Σexp(x−max))；
//     mode INSTANCE(0)：每 n 一组（C·H·W）；CHANNEL(1)：每 (n,空间位) 一组（C）；
//     backward：FAST/ACCURATE → dx = p·(dy − Σp·dy)；LOG → dx = dy − exp(y)·Σdy；
//     只准入 FLOAT/DOUBLE（HALF/BF16 累加序在 half 精度下钉不死 → 转发）。
//
//   activation（y = α·f(x) + β·y；准入 α=1,β=0；mode 5 IDENTITY 官方拒绝）：
//     SIGMOID 1/(1+e^-x) · RELU max(0,x) · TANH · CLIPPED_RELU min(max(0,x),coef)
//     · ELU x≥0?x:coef(e^x−1) · SWISH x·σ(βx)（β 默认 1）；
//     nanOpt 仅作用 RELU/CLIPPED（NOT_PROPAGATE→nan 映射 0；PROPAGATE→nan）；
//     backward dx = α·dy·f'(x) + β·dx：RELU/CLIPPED x=0 导数=0；CLIPPED x=coef
//     导数=1（上界含）；ELU x=0 导数=1（x≥0 支）—— 全探针钉死。
//
//   optensor（C = op(α1·A, α2·B) + β·C；准入 α1=α2=1,β=0 → C = op(A,B)）：
//     ADD · MUL · MIN · MAX · SQRT sqrt(A)（B 忽略但须非空）· **NOT = 1 − A**
//     （探针钉死 —— 不是逻辑非！）；MIN/MAX nanOpt：NOT_PROPAGATE 单 nan 取另
//     一操作数、双 nan→nan；PROPAGATE 任一 nan→nan；ADD/SQRT/NOT nan 自然传播。
//
//   reducetensor（C = α·reduce(A) + β·C；准入 α=1,β=0 → C = reduce(A)）：
//     轴规则：cDesc 与 aDesc 同 rank；逐维 c==1→归约、c==a→保留；至少一维归约；
//     ADD Σ · MUL Π(含零) · MIN · MAX · AMAX max|x| · AVG Σ/count · NORM1 Σ|x| ·
//     NORM2 sqrt(Σx²) · MUL_NO_ZEROS Π(非零；全零组=1 空积)；
//     nan（探针钉死）：ADD/MUL/AVG/NORM/MUL_NO_ZEROS 自然传播（nan→nan）；
//     MIN/MAX/AMAX nanOpt=NOT_PROPAGATE → 比较跳过 nan（init FLT_MAX/−FLT_MAX/0，
//     全 nan 组 → init 值）；PROPAGATE → 任一 nan→nan；
//     workspace 强制（准入面查尺寸）；indices 只准入 NO_INDICES。
//
//   addtensor（C = α·A + β·C，A 广播到 C；准入 α=1,β=0 → C = A广播）：
//     广播：与 C 同 rank；逐维 a==1（广播）或 a==c；否则官方 2000。
//
//   scaletensor（y = α·y；准入**任意 α**）：
//     α==0（含 -0.0）→ **写 0 不读 y**（探针钉死）；否则 y = α·y
//     （HALF/BF16 逐位 = float 乘后舍入；FLOAT ≤1 ulp）。
//
// ── dtype 与计算类型 ──────────────────────────────────────────────────────────
//
//   dtype 标签（cudnnDataType_t）：0=FLOAT 1=DOUBLE 2=HALF 9=BFLOAT16。
//   f32 内核：FLOAT/HALF/BFLOAT16 —— 载入转 float、float 计算、舍出回 dtype
//            （RELU/ADD/SCALE 已探针逐位实证「float 计算后舍入」= 官方）；
//   f64 内核：DOUBLE —— double 全程（vs libm ≤1 ulp）。
//
// ── 并行化 ────────────────────────────────────────────────────────────────────
//
//   elementwise（activation/optensor/add/scale）：一维 grid-stride，每线程一元素。
//   softmax（fwd/bwd）：**一线程块一组**（块内三次遍历：max/sum/写；块归约用
//   shared + warp shuffle）—— 组尺寸任意（循环覆盖），无 shared 容量上限。
//   reducetensor：**一线程一输出元素**，内层循环遍历归约维组合（rank≤5 定长）。
//   索引一律 64 位（极端形状 int32 溢出防御）。

#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cmath>

#include "kernels/b1_smallops_geom.h"

namespace {

// ── dtype 标签 ────────────────────────────────────────────────────────────────
constexpr int kDtFloat = 0;
constexpr int kDtDouble = 1;
constexpr int kDtHalf = 2;
constexpr int kDtBf16 = 9;

// ── dtype 感知载入/舍出（T = 计算类型 float 或 double）───────────────────────
template <typename T>
__device__ __forceinline__ T b1_load(const void* p, int dt, long long i) {
  switch (dt) {
    case kDtFloat:
      return (T)((const float*)p)[i];
    case kDtDouble:
      return (T)((const double*)p)[i];
    case kDtHalf:
      return (T)__half2float(((const __half*)p)[i]);
    case kDtBf16:
      return (T)__bfloat162float(((const __nv_bfloat16*)p)[i]);
    default:
      return (T)0;
  }
}

template <typename T>
__device__ __forceinline__ void b1_store(void* p, int dt, long long i, T v) {
  switch (dt) {
    case kDtFloat:
      ((float*)p)[i] = (float)v;
      break;
    case kDtDouble:
      ((double*)p)[i] = (double)v;
      break;
    case kDtHalf:
      ((__half*)p)[i] = __float2half((float)v);
      break;
    case kDtBf16:
      ((__nv_bfloat16*)p)[i] = __float2bfloat16((float)v);
      break;
    default:
      break;
  }
}

// ── 计算类型感知的初等函数 / 极值 ─────────────────────────────────────────────
template <typename T>
__device__ __forceinline__ T b1_exp(T x) {
  return sizeof(T) == 4 ? expf(x) : exp(x);
}
template <typename T>
__device__ __forceinline__ T b1_tanh(T x) {
  return sizeof(T) == 4 ? tanhf(x) : tanh(x);
}
template <typename T>
__device__ __forceinline__ T b1_sqrt(T x) {
  return sizeof(T) == 4 ? sqrtf(x) : sqrt(x);
}
template <typename T>
__device__ __forceinline__ T b1_log(T x) {
  return sizeof(T) == 4 ? logf(x) : log(x);
}
template <typename T>
__device__ __forceinline__ T b1_abs(T x) {
  return sizeof(T) == 4 ? fabsf(x) : fabs(x);
}
template <typename T>
__device__ __forceinline__ T b1_max(T a, T b) {
  return a > b ? a : b;
}
template <typename T>
__device__ __forceinline__ T b1_min(T a, T b) {
  return a < b ? a : b;
}
template <typename T>
__device__ __forceinline__ bool b1_isnan(T x) {
  return x != x;
}
template <typename T>
__device__ __forceinline__ T b1_neginf() {
  return sizeof(T) == 4 ? __int_as_float(0xFF800000)
                        : __longlong_as_double(0xFFF0000000000000LL);
}
// MIN/MAX/AMAX 的 NOT_PROPAGATE 累加初值（探针：全 nan 组 → 这些值）。
// ⚠️ 不用 std::numeric_limits（constexpr __host__ 函数，device 不可调 ——
// nvcc 报错）；直接用 IEEE-754 位模式：FLT_MAX/DBL_MAX、-FLT_MAX/-DBL_MAX。
template <typename T>
__device__ __forceinline__ T b1_min_init() {  // 正最大（FLT_MAX / DBL_MAX）
  return sizeof(T) == 4 ? __int_as_float(0x7F7FFFFF)
                        : __longlong_as_double(0x7FEFFFFFFFFFFFFFLL);
}
template <typename T>
__device__ __forceinline__ T b1_max_init() {  // 负最大（-FLT_MAX / -DBL_MAX）
  return sizeof(T) == 4 ? __int_as_float(0xFF7FFFFF)
                        : __longlong_as_double(0xFFEFFFFFFFFFFFFFLL);
}
template <typename T>
__device__ __forceinline__ T b1_nan() {  //  quiet NaN（0x7FC00000 / 默认 NaN）
  return sizeof(T) == 4 ? __int_as_float(0x7FC00000)
                        : __longlong_as_double(0x7FF8000000000000LL);
}

// ── 块归约（max / sum）：shared + warp shuffle ───────────────────────────────
template <typename T>
__device__ T b1_block_reduce(T* shared, T val, bool is_max, int block_x) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  // warp 内归约。
  for (int off = 16; off > 0; off >>= 1) {
    const T other = __shfl_down_sync(0xffffffffu, val, off);
    val = is_max ? b1_max(val, other) : (T)(val + other);
  }
  if (lane == 0) shared[wid] = val;
  __syncthreads();
  // 第一 warp 归约各 warp 结果。
  const int nw = (block_x + 31) >> 5;
  if (wid == 0) {
    val = (lane < nw) ? shared[lane]
                      : (is_max ? b1_neginf<T>() : (T)0);
    for (int off = 16; off > 0; off >>= 1) {
      const T other = __shfl_down_sync(0xffffffffu, val, off);
      val = is_max ? b1_max(val, other) : (T)(val + other);
    }
    if (lane == 0) shared[0] = val;
  }
  __syncthreads();
  return shared[0];
}

// ── activation 前向公式（mode 见文件头；nanopt 仅 RELU/CLIPPED）──────────────
template <typename T>
__device__ __forceinline__ T b1_act_fwd(int mode, T v, T coef, T sbeta,
                                        int nanopt) {
  switch (mode) {
    case 0:  // SIGMOID
      return (T)1 / ((T)1 + b1_exp<T>((T)(-v)));
    case 1:  // RELU
      if (b1_isnan(v)) return nanopt == 1 ? v : (T)0;
      return v > (T)0 ? v : (T)0;
    case 2:  // TANH
      return b1_tanh<T>(v);
    case 3:  // CLIPPED_RELU
      if (b1_isnan(v)) return nanopt == 1 ? v : (T)0;
      return b1_min(b1_max(v, (T)0), coef);
    case 4:  // ELU
      return v >= (T)0 ? v : coef * (b1_exp<T>(v) - (T)1);
    case 6: {  // SWISH：x·σ(βx)
      const T s = (T)1 / ((T)1 + b1_exp<T>((T)(-sbeta * v)));
      return v * s;
    }
    default:
      return (T)0;  // IDENTITY(5) 准入面已拒；防御。
  }
}

// ── activation 反向导数（x 域；RELU/CLIPPED x=0→0；CLIPPED x=coef→1；ELU x=0→1）─
template <typename T>
__device__ __forceinline__ T b1_act_deriv(int mode, T x, T coef, T sbeta) {
  switch (mode) {
    case 0: {  // SIGMOID：s(1-s)
      const T s = (T)1 / ((T)1 + b1_exp<T>((T)(-x)));
      return s * ((T)1 - s);
    }
    case 1:  // RELU：x>0 ? 1 : 0（x=0→0，探针）
      return x > (T)0 ? (T)1 : (T)0;
    case 2: {  // TANH：1-t²
      const T t = b1_tanh<T>(x);
      return (T)1 - t * t;
    }
    case 3:  // CLIPPED：0<x≤coef ? 1 : 0（x=coef→1，探针；x=0→0）
      return (x > (T)0 && x <= coef) ? (T)1 : (T)0;
    case 4:  // ELU：x≥0 ? 1 : coef·e^x（x=0→1，探针）
      return x >= (T)0 ? (T)1 : coef * b1_exp<T>(x);
    case 6: {  // SWISH：s + βx·s(1-s)
      const T s = (T)1 / ((T)1 + b1_exp<T>((T)(-sbeta * x)));
      return s + sbeta * x * s * ((T)1 - s);
    }
    default:
      return (T)0;
  }
}

// ── softmax 分组参数（INSTANCE/CHANNEL）──────────────────────────────────────
__device__ __forceinline__ void b1_softmax_group(int g, int N, int C,
                                                 long long HW, int mode,
                                                 long long* base, int* stride,
                                                 long long* count) {
  if (mode == 0) {  // INSTANCE：每 n 一组（C·H·W 连续）
    *base = (long long)g * C * HW;
    *stride = 1;
    *count = (long long)C * HW;
  } else {  // CHANNEL：每 (n, 空间位) 一组（C 个，跨步 HW）
    const int n = (int)((long long)g / HW);
    const int p = (int)((long long)g % HW);
    *base = (long long)n * C * HW + p;
    *stride = (int)HW;
    *count = C;
  }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// softmax 前向
// ════════════════════════════════════════════════════════════════════════════
namespace {
template <typename T>
__device__ __forceinline__ void b1_softmax_fwd_body(
    const void* x, void* y, int dtype, int N, int C, long long HW, int mode,
    int algo, int num_groups) {
  __shared__ T red[256];
  for (int g = blockIdx.x; g < num_groups; g += gridDim.x) {
    long long base, count;
    int stride;
    b1_softmax_group(g, N, C, HW, mode, &base, &stride, &count);

    // pass 1：max（FAST 不减 max → m=0）。
    T m = (T)0;
    if (algo != 0) {
      m = b1_neginf<T>();
      for (long long j = threadIdx.x; j < count; j += blockDim.x) {
        m = b1_max(m, b1_load<T>(x, dtype, base + j * stride));
      }
      m = b1_block_reduce<T>(red, m, true, blockDim.x);
    }
    // pass 2：sum exp(v − m)。
    T s = (T)0;
    for (long long j = threadIdx.x; j < count; j += blockDim.x) {
      const T v = b1_load<T>(x, dtype, base + j * stride);
      s = (T)(s + b1_exp<T>((T)(v - m)));
    }
    s = b1_block_reduce<T>(red, s, false, blockDim.x);

    // pass 3：写。
    const T logsum = (algo == 2) ? b1_log<T>(s) : (T)0;
    for (long long j = threadIdx.x; j < count; j += blockDim.x) {
      const long long idx = base + j * stride;
      const T v = b1_load<T>(x, dtype, idx);
      T out;
      if (algo == 2) {
        out = (T)((v - m) - logsum);           // LOG
      } else if (algo == 0) {
        out = (T)(b1_exp<T>(v) / s);           // FAST（不减 max）
      } else {
        out = (T)(b1_exp<T>((T)(v - m)) / s);  // ACCURATE
      }
      b1_store<T>(y, dtype, idx, out);
    }
    __syncthreads();  // 下一组前同步（shared 复用）。
  }
}
}  // namespace

extern "C" __global__ void b1_softmax_forward_f32(
    const void* x, void* y, int dtype, int N, int C, long long HW, int mode,
    int algo, int num_groups) {
  b1_softmax_fwd_body<float>(x, y, dtype, N, C, HW, mode, algo, num_groups);
}
extern "C" __global__ void b1_softmax_forward_f64(
    const void* x, void* y, int dtype, int N, int C, long long HW, int mode,
    int algo, int num_groups) {
  b1_softmax_fwd_body<double>(x, y, dtype, N, C, HW, mode, algo, num_groups);
}

// ════════════════════════════════════════════════════════════════════════════
// softmax 反向
// ════════════════════════════════════════════════════════════════════════════
namespace {
template <typename T>
__device__ __forceinline__ void b1_softmax_bwd_body(
    const void* y, const void* dy, void* dx, int dtype, int N, int C,
    long long HW, int mode, int algo, int num_groups) {
  __shared__ T red[256];
  for (int g = blockIdx.x; g < num_groups; g += gridDim.x) {
    long long base, count;
    int stride;
    b1_softmax_group(g, N, C, HW, mode, &base, &stride, &count);

    // pass 1：FAST/ACCURATE → s = Σ p·dy（p=y）；LOG → s = Σ dy。
    T s = (T)0;
    for (long long j = threadIdx.x; j < count; j += blockDim.x) {
      const long long idx = base + j * stride;
      const T d = b1_load<T>(dy, dtype, idx);
      if (algo == 2) {
        s = (T)(s + d);               // LOG：Σ dy
      } else {
        const T p = b1_load<T>(y, dtype, idx);
        s = (T)(s + p * d);           // Σ p·dy
      }
    }
    s = b1_block_reduce<T>(red, s, false, blockDim.x);

    // pass 2：写 dx（α=1,β=0 → dx = grad）。
    for (long long j = threadIdx.x; j < count; j += blockDim.x) {
      const long long idx = base + j * stride;
      const T d = b1_load<T>(dy, dtype, idx);
      const T p = b1_load<T>(y, dtype, idx);
      T out;
      if (algo == 2) {
        out = (T)(d - b1_exp<T>(p) * s);  // LOG：dy − exp(y)·Σdy
      } else {
        out = (T)(p * (d - s));           // FAST/ACCURATE：p·(dy − Σp·dy)
      }
      b1_store<T>(dx, dtype, idx, out);
    }
    __syncthreads();
  }
}
}  // namespace

extern "C" __global__ void b1_softmax_backward_f32(
    const void* y, const void* dy, void* dx, int dtype, int N, int C,
    long long HW, int mode, int algo, int num_groups) {
  b1_softmax_bwd_body<float>(y, dy, dx, dtype, N, C, HW, mode, algo,
                             num_groups);
}
extern "C" __global__ void b1_softmax_backward_f64(
    const void* y, const void* dy, void* dx, int dtype, int N, int C,
    long long HW, int mode, int algo, int num_groups) {
  b1_softmax_bwd_body<double>(y, dy, dx, dtype, N, C, HW, mode, algo,
                              num_groups);
}

// ════════════════════════════════════════════════════════════════════════════
// activation 前向 / 反向（elementwise）
// ════════════════════════════════════════════════════════════════════════════
namespace {
template <typename T>
__device__ __forceinline__ void b1_act_fwd_body(const void* x, void* y,
                                                int dtype, int mode,
                                                int nanopt, T coef, T sbeta,
                                                long long total) {
  const long long stride = (long long)blockDim.x * gridDim.x;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    const T v = b1_load<T>(x, dtype, i);
    b1_store<T>(y, dtype, i, b1_act_fwd<T>(mode, v, coef, sbeta, nanopt));
  }
}
template <typename T>
__device__ __forceinline__ void b1_act_bwd_body(const void* dy, const void* x,
                                                void* dx, int dtype, int mode,
                                                T coef, T sbeta,
                                                long long total) {
  const long long stride = (long long)blockDim.x * gridDim.x;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    const T xv = b1_load<T>(x, dtype, i);
    const T d = b1_load<T>(dy, dtype, i);
    b1_store<T>(dx, dtype, i, (T)(d * b1_act_deriv<T>(mode, xv, coef, sbeta)));
  }
}
}  // namespace

extern "C" __global__ void b1_activation_forward_f32(
    const void* x, void* y, int dtype, int mode, int nanopt, float coef,
    float sbeta, long long total) {
  b1_act_fwd_body<float>(x, y, dtype, mode, nanopt, coef, sbeta, total);
}
extern "C" __global__ void b1_activation_forward_f64(
    const void* x, void* y, int dtype, int mode, int nanopt, double coef,
    double sbeta, long long total) {
  b1_act_fwd_body<double>(x, y, dtype, mode, nanopt, coef, sbeta, total);
}
extern "C" __global__ void b1_activation_backward_f32(
    const void* dy, const void* x, void* dx, int dtype, int mode, float coef,
    float sbeta, long long total) {
  b1_act_bwd_body<float>(dy, x, dx, dtype, mode, coef, sbeta, total);
}
extern "C" __global__ void b1_activation_backward_f64(
    const void* dy, const void* x, void* dx, int dtype, int mode, double coef,
    double sbeta, long long total) {
  b1_act_bwd_body<double>(dy, x, dx, dtype, mode, coef, sbeta, total);
}

// ════════════════════════════════════════════════════════════════════════════
// optensor（elementwise；C = op(A,B)；准入 α1=α2=1,β=0）
// ════════════════════════════════════════════════════════════════════════════
namespace {
template <typename T>
__device__ __forceinline__ void b1_optensor_body(const void* A, const void* B,
                                                 void* C, int dtype, int op,
                                                 int nanopt, long long total) {
  const long long stride = (long long)blockDim.x * gridDim.x;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    const T a = b1_load<T>(A, dtype, i);
    const T b = b1_load<T>(B, dtype, i);
    T r;
    switch (op) {
      case 0:  // ADD（nan 自然传播 —— nanOpt 不改，探针）
        r = (T)(a + b);
        break;
      case 1:  // MUL
        r = (T)(a * b);
        break;
      case 2:  // MIN
      case 3: {  // MAX
        const bool is_max = (op == 3);
        const T an = a, bn = b;
        if (b1_isnan(an) && b1_isnan(bn)) {
          r = an;  // 双 nan → nan（探针）
        } else if (nanopt == 1) {
          r = (b1_isnan(an) || b1_isnan(bn)) ? (b1_isnan(an) ? an : bn)
                                             : (is_max ? b1_max(an, bn)
                                                        : b1_min(an, bn));
        } else {
          r = b1_isnan(an) ? bn
                           : (b1_isnan(bn) ? an
                                            : (is_max ? b1_max(an, bn)
                                                       : b1_min(an, bn)));
        }
        break;
      }
      case 4:  // SQRT（B 忽略；sqrt(负)=nan，sqrt(-0)=-0 IEEE）
        r = b1_sqrt<T>(a);
        break;
      case 5:  // NOT = 1 − A（探针钉死 —— 不是逻辑非！）
        r = (T)((T)1 - a);
        break;
      default:
        r = (T)0;
        break;
    }
    b1_store<T>(C, dtype, i, r);
  }
}
}  // namespace

extern "C" __global__ void b1_optensor_f32(const void* A, const void* B,
                                           void* C, int dtype, int op,
                                           int nanopt, long long total) {
  b1_optensor_body<float>(A, B, C, dtype, op, nanopt, total);
}
extern "C" __global__ void b1_optensor_f64(const void* A, const void* B,
                                           void* C, int dtype, int op,
                                           int nanopt, long long total) {
  b1_optensor_body<double>(A, B, C, dtype, op, nanopt, total);
}

// ════════════════════════════════════════════════════════════════════════════
// reducetensor（一线程一输出元素；内层遍历归约维组合；rank≤5）
//
// 轴规则（准入面已核对）：cDesc 与 aDesc 同 rank；逐维 c==1→归约、c==a→保留；
// 至少一维归约。输出 o 按 cDesc 连续布局分解出保留维坐标；归约维遍历全部组合
// （混合 radix，最后归约维最快）；累加序 = 组合计数序（与官方可能不同 →
// 容差档覆盖，见 tolerance.json cudnnReduceTensor 档）。
// ════════════════════════════════════════════════════════════════════════════
namespace {
template <typename T>
__device__ __forceinline__ void b1_reducetensor_body(
    const void* A, void* C, int dtype, int op, int nanopt,
    const opencuda::kernels::b1::B1ReduceGeom& geom, long long total_out) {
  const int rank = geom.rank;
  const long long stride = (long long)blockDim.x * gridDim.x;
  for (long long o = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       o < total_out; o += stride) {
    // ① o 按 cDesc 连续布局分解出各维坐标（归约维 c==1 → 坐标恒 0）。
    int coords[5];
    long long oo = o;
    for (int d = rank - 1; d >= 0; --d) {
      coords[d] = (int)(oo % geom.c_dims[d]);
      oo /= geom.c_dims[d];
    }
    // ② 保留维的输入基偏移（归约维 coords==0 → 不贡献）。
    long long keep_off = 0;
    for (int d = 0; d < rank; ++d) {
      keep_off += (long long)coords[d] * geom.a_strides[d];
    }
    // ③ 遍历归约维组合并归约。
    const long long recount = geom.recount;
    T acc;
    bool any_nan = false;
    switch (op) {
      case 0:  // ADD
      case 5:  // AVG（先 Σ）
      case 6:  // NORM1（先 Σ|x|）
      case 7:  // NORM2（先 Σx²）
        acc = (T)0;
        break;
      case 1:  // MUL
      case 8:  // MUL_NO_ZEROS
        acc = (T)1;
        break;
      case 2:  // MIN
        acc = b1_min_init<T>();
        break;
      case 3:  // MAX
      case 4:  // AMAX
        acc = (op == 3) ? b1_max_init<T>() : (T)0;
        break;
      default:
        acc = (T)0;
        break;
    }
    for (long long m = 0; m < recount; ++m) {
      // m 分解到归约维（混合 radix，reduced_dims 顺序，最后维最快）。
      long long red_off = 0;
      long long mm = m;
      for (int ri = 0; ri < geom.num_reduced; ++ri) {
        const int d = geom.reduced_dims[ri];
        const int cr = (int)(mm % geom.a_dims[d]);
        mm /= geom.a_dims[d];
        red_off += (long long)cr * geom.a_strides[d];
      }
      const T v = b1_load<T>(A, dtype, keep_off + red_off);
      switch (op) {
        case 0:  // ADD
          acc = (T)(acc + v);
          if (b1_isnan(v)) any_nan = true;
          break;
        case 1:  // MUL（含零）
          acc = (T)(acc * v);
          if (b1_isnan(v)) any_nan = true;
          break;
        case 2:  // MIN
          if (nanopt == 1) {
            if (b1_isnan(v)) any_nan = true;
            else if (v < acc) acc = v;  // NOT_PROPAGATE 语义下也保序无害
          } else {
            if (v < acc) acc = v;  // nan < x 为 false → 跳过（探针：比较跳过）
          }
          break;
        case 3:  // MAX
          if (nanopt == 1) {
            if (b1_isnan(v)) any_nan = true;
            else if (v > acc) acc = v;
          } else {
            if (v > acc) acc = v;
          }
          break;
        case 4:  // AMAX：max|x|
          if (nanopt == 1) {
            if (b1_isnan(v)) any_nan = true;
            else {
              const T av = b1_abs<T>(v);
              if (av > acc) acc = av;
            }
          } else {
            const T av = b1_abs<T>(v);
            if (av > acc) acc = av;
          }
          break;
        case 5:  // AVG（Σ）
          acc = (T)(acc + v);
          if (b1_isnan(v)) any_nan = true;
          break;
        case 6:  // NORM1（Σ|x|）
          acc = (T)(acc + b1_abs<T>(v));
          if (b1_isnan(v)) any_nan = true;
          break;
        case 7:  // NORM2（Σx²）
          acc = (T)(acc + v * v);
          if (b1_isnan(v)) any_nan = true;
          break;
        case 8:  // MUL_NO_ZEROS（非零积；全零→1 空积；nan≠0 → 入积→nan）
          if (v != (T)0) acc = (T)(acc * v);
          if (b1_isnan(v)) any_nan = true;
          break;
        default:
          break;
      }
    }
    // ④ finalize。
    T out;
    const bool min_max_amax = (op == 2 || op == 3 || op == 4);
    if (min_max_amax && nanopt == 1 && any_nan) {
      out = b1_nan<T>();  // PROPAGATE：任一 nan→nan
    } else {
      switch (op) {
        case 5:  // AVG = Σ / count
          out = (T)(acc / (T)recount);
          break;
        case 7:  // NORM2 = sqrt(Σx²)
          out = b1_sqrt<T>(acc);
          break;
        default:
          out = acc;
          break;
      }
    }
    b1_store<T>(C, dtype, o, out);
  }
}
}  // namespace

extern "C" __global__ void b1_reducetensor_f32(
    const void* A, void* C, int dtype, int op, int nanopt,
    opencuda::kernels::b1::B1ReduceGeom geom, long long total_out) {
  b1_reducetensor_body<float>(A, C, dtype, op, nanopt, geom, total_out);
}
extern "C" __global__ void b1_reducetensor_f64(
    const void* A, void* C, int dtype, int op, int nanopt,
    opencuda::kernels::b1::B1ReduceGeom geom, long long total_out) {
  b1_reducetensor_body<double>(A, C, dtype, op, nanopt, geom, total_out);
}

// ════════════════════════════════════════════════════════════════════════════
// addtensor（elementwise + 广播；C = A广播；准入 α=1,β=0）
// ════════════════════════════════════════════════════════════════════════════
namespace {
template <typename T>
__device__ __forceinline__ void b1_addtensor_body(
    const void* A, void* C, int dtype,
    const opencuda::kernels::b1::B1AddGeom& geom, long long total_out) {
  const int rank = geom.rank;
  const long long stride = (long long)blockDim.x * gridDim.x;
  for (long long o = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       o < total_out; o += stride) {
    // o 按 cDesc 连续布局分解坐标。
    int coords[5];
    long long oo = o;
    for (int d = rank - 1; d >= 0; --d) {
      coords[d] = (int)(oo % geom.c_dims[d]);
      oo /= geom.c_dims[d];
    }
    // A 偏移：a==1 的维广播（坐标 0），否则用 C 坐标。
    long long a_off = 0;
    for (int d = 0; d < rank; ++d) {
      const int ac = (geom.a_dims[d] == 1) ? 0 : coords[d];
      a_off += (long long)ac * geom.a_strides[d];
    }
    b1_store<T>(C, dtype, o, b1_load<T>(A, dtype, a_off));
  }
}
}  // namespace

extern "C" __global__ void b1_addtensor_f32(
    const void* A, void* C, int dtype,
    opencuda::kernels::b1::B1AddGeom geom, long long total_out) {
  b1_addtensor_body<float>(A, C, dtype, geom, total_out);
}
extern "C" __global__ void b1_addtensor_f64(
    const void* A, void* C, int dtype,
    opencuda::kernels::b1::B1AddGeom geom, long long total_out) {
  b1_addtensor_body<double>(A, C, dtype, geom, total_out);
}

// ════════════════════════════════════════════════════════════════════════════
// scaletensor（in-place；y = α·y；α==0 → 写 0 不读 —— 探针钉死）
// ════════════════════════════════════════════════════════════════════════════
namespace {
template <typename T>
__device__ __forceinline__ void b1_scaletensor_body(void* y, int dtype,
                                                    T alpha, long long total) {
  const long long stride = (long long)blockDim.x * gridDim.x;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    if (alpha == (T)0) {
      b1_store<T>(y, dtype, i, (T)0);  // 跳过读（α=0/-0.0 → 写 0）。
    } else {
      b1_store<T>(y, dtype, i, (T)(alpha * b1_load<T>(y, dtype, i)));
    }
  }
}
}  // namespace

extern "C" __global__ void b1_scaletensor_f32(void* y, int dtype, float alpha,
                                              long long total) {
  b1_scaletensor_body<float>(y, dtype, alpha, total);
}
extern "C" __global__ void b1_scaletensor_f64(void* y, int dtype, double alpha,
                                              long long total) {
  b1_scaletensor_body<double>(y, dtype, alpha, total);
}
