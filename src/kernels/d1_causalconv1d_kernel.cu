// OpenCuda · 自写内核 · cuDNN 批 D1 CausalConv1d 族（SA-0142 · T-cudnn-v1-d1-causalconv1d）
//
// ── 这个文件里有什么 / 没有什么 ──────────────────────────────────────────────
//
// 有：**只有** `__global__` 内核（9 个：基础族 fwd/dx/dw/db + B2B fwd + B2B
// 反向 dx/dwp/dwm/dsb）。
// 没有：任何 host 代码 —— host 代码在 d1_causalconv1d_launcher.cc（驱动 API）。
//
// 内核被编译成 **PTX**（nvcc -ptx -arch=compute_80），运行时由 CUDA 驱动
// cuModuleLoadData 加载 —— 与 c1_conv_kernel.cu 同一套机制。
//
// ── 语义 grounding（官方公开头 cudnn_subquadratic_ops.h 文档 + SA-0142 值级
//     探针实测，证据链 ~/sa0142/probe_out/ + docs/reports/surface/SA-0142.md）──
//
//   ① d1_causal_fwd_kernel —— cudnnCausalConv1dForward / NwhForward：
//        y[n,c,t] = Act( Σ_{k=0}^{K-1} x[n,c,t-K+1+k]·w[c,k] + bias[c] )
//      **因果左 pad K-1**（脉冲响应探针：支撑域从 t0 精确开始，右侧截断无回绕；
//      K=2/4/8 × 3 通道 × 边界脉冲全部与 CPU double 参照**逐位一致**）。
//      **depthwise**：每通道独立滤波（通道间零串扰 —— 脉冲探针实证）。
//      核序 = **交叉相关**（y[t0+j] = amp·w[K-1-j] —— 脉冲探针钉死；与
//      PyTorch Conv1d 同约定）。Act：0=IDENTITY / 1=SiLU（z·sigmoid(z)，
//      稳定 sigmoid；biasact 探针：与 double 参照差 ~3e-7 = fp32 舍入档，
//      饱和端 silu(±50) 逐值吻合）。
//      布局：layout=0 → NCL（x[n][c][t]）；layout=1 → NWL（x[n][t][c]）。
//
//   ② d1_causal_bwd_dx_kernel —— cudnnCausalConv1dBackward / NwhBackward 的 dx：
//        dconv[n,c,t] = dy[n,c,t]·Act'(z[n,c,t])（z 从 x 重算 —— API 收 x 的
//          原因；SiLU' = s·(1+z·(1-s))，s=sigmoid(z)）
//        dx[n,c,τ] = Σ_k w[c,k]·dconv[n,c,τ+K-1-k]（界内；前向的转置）
//      bwd_fp32 探针：与 CPU double 参照**逐位一致**（IDENTITY/SiLU 双路）。
//
//   ③ d1_causal_bwd_dw_kernel / ④ d1_causal_bwd_db_kernel —— dweight / dbias：
//        dweight[c,k] += Σ_{n,t} x[n,c,t-K+1+k]·dconv[n,c,t]
//        dbias[c]     += Σ_{n,t} dconv[n,c,t]
//      **累加到已有值**（官方 atomicAdd 语义 —— bwd_acc 探针：预填图案 + Σ
//      逐位一致）；我们用**确定性**累加（固定 (n,t) 序；官方逐运行也确定 ——
//      bwd_det 探针 byte_diff=0；我们与官方的差在末位档，容差内）。
//      dw/db 输出 dtype = FLOAT（dwDataType 只收 FLOAT —— dtypes 探针钉死）。
//
//   ⑤ d1_b2b_fwd_kernel —— cudnnB2BCausalConv1dForward（语义钉死；34 case
//      电池 + B6 残差逐位分析，见报告 §1.5）：
//        proj[d][s][t] = Σ_k wp[d][s][k]·x[d][s][t-Kp+1+k]   （s∈{0,1,2}）
//        g[d][t]       = proj[d][1][t]·proj[d][2][t]          （逐元素门控）
//        mix[d][t]     = Σ_k wm[d][k]·g[d][t-Km+1+k]          （mixer 因果卷积）
//        y[d][t]       = mix[d][t] + sb[d]·g[d][t]            （skip = sb·g，
//                      绕过 mixer —— B0/B4 探针：proj=0 时 y=0 即使 sb≠0，
//                      排除任何加法注入；B6 残差 = sb·g **逐位一致**）
//        yGated[d][t]  = proj[d][0][t]·y[d][t]                （sub0 × 最终 y；
//                      B6 残差 = sb·p0·g 逐位一致 → yGated 含 skip 项）
//      头文件文档逐句吻合：「fused projection convolution, elementwise gating,
//      and mixer convolution」「y: mixer plus skip」「yGated: post-gated」。
//
//   ⑥ d1_b2b_bwd_*_kernel —— cudnnB2BCausalConv1dBackward（⑤ 的精确链式法则；
//      b2bbwd 探针 vs CPU 解析参照钉死，见报告 §1.5）：
//        dproj0 = dy·y；dL/dy = dy·proj0
//        dsb[d] += Σ_t dL/dy·g
//        dg = sb·dL/dy + Σ_k wm[k]·dL/dy[t+Km-1-k]（mixer 转置，界内）
//        dproj1 = dg·proj2；dproj2 = dg·proj1
//        dwp[d][s][k] += Σ_t x[d][s][t-Kp+1+k]·dproj[s][t]
//        dwm[d][k]    += Σ_t g[d][t-Km+1+k]·dL/dy[d][t]
//        dx[d][s][τ] = Σ_k wp[d][s][k]·dproj[s][τ+Kp-1-k]（界内）
//      dw 系累加语义同③（官方 atomicAdd / 我们确定性）。
//
// ── 累加精度（红线：不追求 bitwise，容差档 = tolerance.json models.cudnn_conv）──
//
//   **全部 double 累加**（载入即 widening；存出 RN 到元素类型）。理由：
//   acc 探针实证官方 fp32 输入 = **fp32 累加**（K=256 富尾数 max_abs 2.6e-4
//   ≈ K·eps·max|term|）；fp16/bf16 = fp32 累加 + RN（max_rel ~ 输出舍入档）。
//   我们 double 累加 = 近精确 → 与官方的差 = 官方自身的累加误差（末位档，
//   容差内）；且 dyadic 图案下与官方**逐位一致**（bwd_fp32/fwd 探针实证）。
//
// ── 并行化与确定性 ───────────────────────────────────────────────────────────
//
//   fwd/dx/b2b_fwd/b2b_bwd_dx：一线程一输出元素 + grid-stride（固定累加序 →
//   确定）。dw/db/dwp/dwm/dsb：一线程一累加目标（(c,k) / c / (d,s,k) / (d,k) /
//   d），内层 (n,t) 固定序 → 确定（官方 atomicAdd 逐运行也确定 —— bwd_det）。
//   索引一律 64 位。**不用 __restrict__**（C1 同款：API 未承诺不别名）。
//   ⚠️ 性能已知限制：bwd dx/dw 与 B2B 反向为「重算 z/dproj」的直接实现
//   （O(K²) / O(Kp·(Km+Kp))），大 K/大 Km 下慢 —— 本族 observed=0（legacy
//   覆盖率爬坡），正确性优先；优化另立项。

#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace {

// dtype 标签（与 cudnnDataType_t 数值一致；准入面已核对）。
constexpr int kDtypeFloat = 0;
constexpr int kDtypeDouble = 1;
constexpr int kDtypeHalf = 2;
constexpr int kDtypeBf16 = 9;

// activation 标签（cudnnCausalConv1dActivation_t；IDENTITY=0 隐式，判据只用
// kActSilu —— act != kActSilu 即 IDENTITY 路径）。
constexpr int kActSilu = 1;

// 按 dtype 加载一个元素到 double（HALF/BF16 → fp32 域再 widening）。
__device__ inline double LoadAsDouble(const void* ptr, int dtype,
                                      long long index) {
  switch (dtype) {
    case kDtypeDouble:
      return static_cast<const double*>(ptr)[index];
    case kDtypeHalf:
      return static_cast<double>(
          __half2float(static_cast<const __half*>(ptr)[index]));
    case kDtypeBf16:
      return static_cast<double>(
          __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[index]));
    default:  // FLOAT
      return static_cast<double>(static_cast<const float*>(ptr)[index]);
  }
}

// 按 dtype 舍出存储（double → 元素类型，RN）。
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

// 稳定 sigmoid（double）：z≥0 → 1/(1+e^-z)；z<0 → e^z/(1+e^z)（防溢出）。
__device__ inline double SigmoidD(double z) {
  if (z >= 0.0) {
    const double e = exp(-z);
    return 1.0 / (1.0 + e);
  }
  const double e = exp(z);
  return e / (1.0 + e);
}

// SiLU（double）：z·sigmoid(z)。
__device__ inline double SiluD(double z) { return z * SigmoidD(z); }

// 激活（double 域）：0=IDENTITY / 1=SiLU。
__device__ inline double ActD(int act, double z) {
  return act == kActSilu ? SiluD(z) : z;
}

// 激活导数（double 域）：IDENTITY → 1；SiLU → s·(1+z·(1-s))。
__device__ inline double ActPrimeD(int act, double z) {
  if (act != kActSilu) return 1.0;
  const double s = SigmoidD(z);
  return s * (1.0 + z * (1.0 - s));
}

// 布局索引：layout=0 → NCL [n][c][t]；layout=1 → NWL [n][t][c]。
__device__ inline long long TensorIndex(int layout, long long n, long long c,
                                        long long t, long long seq_len,
                                        long long c_count) {
  if (layout == 0) {
    return (n * c_count + c) * seq_len + t;
  }
  return (n * seq_len + t) * c_count + c;
}

// 反向索引解码（与 TensorIndex 互逆）：给定线性 index → (n, c, t)。
__device__ inline void DecodeIndex(int layout, long long index, long long seq_len,
                                   long long c_count, long long* n,
                                   long long* c, long long* t) {
  if (layout == 0) {
    // index = (n·C + c)·L + t
    *t = index % seq_len;
    const long long rest = index / seq_len;
    *c = rest % c_count;
    *n = rest / c_count;
  } else {
    // index = (n·L + t)·C + c
    *c = index % c_count;
    const long long rest = index / c_count;
    *t = rest % seq_len;
    *n = rest / seq_len;
  }
}

}  // namespace

// ── ① 前向：y = Act(conv_causal(x, w) + bias)（NCL/NWL 双布局）───────────────
//
// weight_major：权重索引映射 —— 0 = C-major（mem[c·K+k]，头文件宣称，NCHW 变体
// 实测吻合）；1 = K-major（mem[k·dim+c]，**Nwh 变体官方实测行为** —— nwhdbg
// 探针：官方 Nwh 把 (dim,K) 权重当 (K,dim) 读，与头文件 "layouts unchanged"
// 矛盾；nwhwmap 非方矩阵钉死。我们**与官方行为一致**（bug-compatible），
// 差异在报告与代码注释双处申报，PM 裁决叙事）。
extern "C" __global__ void d1_causal_fwd_kernel(const void* x, const void* w,
                                                const void* bias, void* y,
                                                int dtype, int act, int layout,
                                                int weight_major, int n_count,
                                                int c_count, int seq_len,
                                                int k_size, long long total) {
  const long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
  for (long long index = static_cast<long long>(blockIdx.x) * blockDim.x +
                         threadIdx.x;
       index < total; index += stride) {
    long long nn, cc, tt;
    DecodeIndex(layout, index, seq_len, c_count, &nn, &cc, &tt);
    const long long base = TensorIndex(layout, nn, cc, 0, seq_len, c_count);
    // base 是 t=0 处的线性索引；t 方向步长：NCL=1，NWL=c_count（c 是最快维）。
    const long long tstride = (layout == 0) ? 1 : static_cast<long long>(c_count);
    double acc = 0.0;
    for (int k = 0; k < k_size; ++k) {
      const long long src = tt - k_size + 1 + k;
      if (src < 0 || src >= seq_len) continue;  // 因果左 pad = 0
      const long long widx = (weight_major == 0) ? (cc * k_size + k)
                                                 : (static_cast<long long>(k) * c_count + cc);
      acc += LoadAsDouble(x, dtype, base + src * tstride) *
             LoadAsDouble(w, dtype, widx);
    }
    const double z = acc + LoadAsDouble(bias, dtype, cc);
    StoreDtype(y, dtype, index, ActD(act, z));
  }
}

// ── ② 反向 dx：dx[τ] = Σ_k w[k]·dconv[τ+K-1-k]（dconv 含激活导数重算）───────
extern "C" __global__ void d1_causal_bwd_dx_kernel(const void* x, const void* w,
                                                   const void* bias,
                                                   const void* dy, void* dx,
                                                   int dtype, int act,
                                                   int layout, int weight_major,
                                                   int n_count, int c_count,
                                                   int seq_len, int k_size,
                                                   long long total) {
  const long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
  for (long long index = static_cast<long long>(blockIdx.x) * blockDim.x +
                         threadIdx.x;
       index < total; index += stride) {
    long long nn, cc, tt;
    DecodeIndex(layout, index, seq_len, c_count, &nn, &cc, &tt);
    const long long base = TensorIndex(layout, nn, cc, 0, seq_len, c_count);
    const long long tstride = (layout == 0) ? 1 : static_cast<long long>(c_count);
    const double bias_c = LoadAsDouble(bias, dtype, cc);
    double acc = 0.0;
    for (int k = 0; k < k_size; ++k) {
      // dconv 的位置 src = τ + K-1-k（前向窗口 src → 输出 τ 的转置）。
      const long long src = tt + k_size - 1 - k;
      if (src < 0 || src >= seq_len) continue;
      const long long widx_k =
          (weight_major == 0) ? (cc * k_size + k)
                              : (static_cast<long long>(k) * c_count + cc);
      // 重算 z[src]（激活前的卷积值）。
      double zacc = 0.0;
      for (int j = 0; j < k_size; ++j) {
        const long long xsrc = src - k_size + 1 + j;
        if (xsrc < 0 || xsrc >= seq_len) continue;
        const long long widx_j =
            (weight_major == 0) ? (cc * k_size + j)
                                : (static_cast<long long>(j) * c_count + cc);
        zacc += LoadAsDouble(x, dtype, base + xsrc * tstride) *
                LoadAsDouble(w, dtype, widx_j);
      }
      const double dconv =
          LoadAsDouble(dy, dtype, base + src * tstride) *
          ActPrimeD(act, zacc + bias_c);
      acc += LoadAsDouble(w, dtype, widx_k) * dconv;
    }
    StoreDtype(dx, dtype, index, acc);
  }
}

// ── ③ 反向 dweight（累加到已有值；一线程一 (c,k)）────────────────────────────
extern "C" __global__ void d1_causal_bwd_dw_kernel(const void* x,
                                                   const void* dy,
                                                   const void* w,
                                                   const void* bias,
                                                   void* dweight, int dtype,
                                                   int act, int layout,
                                                   int weight_major,
                                                   int n_count, int c_count,
                                                   int seq_len, int k_size) {
  // index = c·K + k（grid = c_count·k_size）。
  const long long index =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long total = static_cast<long long>(c_count) * k_size;
  if (index >= total) return;
  const long long cc = index / k_size;
  const long long kk = index - cc * k_size;
  const double bias_c = LoadAsDouble(bias, dtype, cc);

  double acc = 0.0;
  for (int nn = 0; nn < n_count; ++nn) {
    const long long base = TensorIndex(layout, nn, cc, 0, seq_len, c_count);
    const long long tstride =
        (layout == 0) ? 1 : static_cast<long long>(c_count);
    for (long long t = 0; t < seq_len; ++t) {
      // 重算 z[t] → dconv[t]。
      double zacc = 0.0;
      for (int j = 0; j < k_size; ++j) {
        const long long xsrc = t - k_size + 1 + j;
        if (xsrc < 0 || xsrc >= seq_len) continue;
        const long long widx_j =
            (weight_major == 0) ? (cc * k_size + j)
                                : (static_cast<long long>(j) * c_count + cc);
        zacc += LoadAsDouble(x, dtype, base + xsrc * tstride) *
                LoadAsDouble(w, dtype, widx_j);
      }
      const double dconv =
          LoadAsDouble(dy, dtype, base + t * tstride) *
          ActPrimeD(act, zacc + bias_c);
      const long long xsrc = t - k_size + 1 + static_cast<long long>(kk);
      if (xsrc < 0 || xsrc >= seq_len) continue;
      acc += LoadAsDouble(x, dtype, base + xsrc * tstride) * dconv;
    }
  }
  // 累加语义：读旧值 + Σ → 写回（确定性；官方 atomicAdd 同语义）。
  // ⚠️ Nwh（weight_major=1）：官方 Nwh bwd 的 dw **写出**也是 K-major
  //    （nwhequiv 探针：3×3 dw 逐位比较 6/9 不符 = 转置差异的非对角数 ——
  //    Nwh 把权重缓冲全程当 (K,dim)；nwh_bwd 单元差分最终钉死）。
  const long long dw_index =
      (weight_major == 0) ? index : (kk * c_count + cc);
  const double old = LoadAsDouble(dweight, kDtypeFloat, dw_index);
  StoreDtype(dweight, kDtypeFloat, dw_index, old + acc);
}

// ── ④ 反向 dbias（累加到已有值；一线程一 c）──────────────────────────────────
extern "C" __global__ void d1_causal_bwd_db_kernel(const void* x,
                                                   const void* dy,
                                                   const void* w,
                                                   const void* bias,
                                                   void* dbias, int dtype,
                                                   int act, int layout,
                                                   int weight_major,
                                                   int n_count, int c_count,
                                                   int seq_len, int k_size) {
  const long long cc =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (cc >= c_count) return;
  const double bias_c = LoadAsDouble(bias, dtype, cc);

  double acc = 0.0;
  for (int nn = 0; nn < n_count; ++nn) {
    const long long base = TensorIndex(layout, nn, cc, 0, seq_len, c_count);
    const long long tstride =
        (layout == 0) ? 1 : static_cast<long long>(c_count);
    for (long long t = 0; t < seq_len; ++t) {
      double zacc = 0.0;
      for (int j = 0; j < k_size; ++j) {
        const long long xsrc = t - k_size + 1 + j;
        if (xsrc < 0 || xsrc >= seq_len) continue;
        const long long widx_j =
            (weight_major == 0) ? (cc * k_size + j)
                                : (static_cast<long long>(j) * c_count + cc);
        zacc += LoadAsDouble(x, dtype, base + xsrc * tstride) *
                LoadAsDouble(w, dtype, widx_j);
      }
      acc += LoadAsDouble(dy, dtype, base + t * tstride) *
             ActPrimeD(act, zacc + bias_c);
    }
  }
  const double old = LoadAsDouble(dbias, kDtypeFloat, cc);
  StoreDtype(dbias, kDtypeFloat, cc, old + acc);
}

// ── ⑤ B2B 前向（语义钉死见文件头⑤）：一线程一 (b,d,t) ───────────────────────
//
// x 布局 (b, d, 3, L)：x[(b·D + d)·3·L + s·L + t]；y/yGated (b, d, L)：
// y[(b·D + d)·L + t]；wp (d, 3, Kp)：wp[(d·3 + s)·Kp + k]；wm (d, Km)：
// wm[d·Km + k]；sb (d,)。
extern "C" __global__ void d1_b2b_fwd_kernel(const void* x, const void* wp,
                                             const void* wm, const void* sb,
                                             void* y, void* ygated, int dtype,
                                             int b_count, int d_count,
                                             int seq_len, int kp, int km,
                                             long long total) {
  const long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
  for (long long index = static_cast<long long>(blockIdx.x) * blockDim.x +
                         threadIdx.x;
       index < total; index += stride) {
    // index = (b·D + d)·L + t
    const long long tt = index % seq_len;
    const long long rest = index / seq_len;
    const long long dd = rest % d_count;
    const long long bb = rest / d_count;
    const long long x_bd = (bb * d_count + dd) * 3 * seq_len;  // x 的 (b,d) 基
    // 输出 y/yGated 布局 (b,d,L)：线性 index 恰 = (bb·D+dd)·L + tt，直接用作
    // 写出下标（无需单独的 y_bd 基址）。
    const long long wp_d = dd * 3 * kp;
    const long long wm_d = dd * km;

    // mix = Σ_j wm[j]·g[t-Km+1+j]；g[u] = p1[u]·p2[u]。
    // 每个 g[u] 需要 p1[u]/p2[u]（各 Kp 窗）→ 直接内联重算（Km 次）。
    double mix = 0.0;
    for (int j = 0; j < km; ++j) {
      const long long u = tt - km + 1 + j;
      if (u < 0 || u >= seq_len) continue;
      double p1 = 0.0, p2 = 0.0;
      for (int k = 0; k < kp; ++k) {
        const long long src = u - kp + 1 + k;
        if (src < 0 || src >= seq_len) continue;
        p1 += LoadAsDouble(x, dtype, x_bd + seq_len + src) *
              LoadAsDouble(wp, dtype, wp_d + kp + k);
        p2 += LoadAsDouble(x, dtype, x_bd + 2 * seq_len + src) *
              LoadAsDouble(wp, dtype, wp_d + 2 * kp + k);
      }
      mix += LoadAsDouble(wm, dtype, wm_d + j) * (p1 * p2);
    }
    // g[t]（skip 用）。
    double p1t = 0.0, p2t = 0.0;
    for (int k = 0; k < kp; ++k) {
      const long long src = tt - kp + 1 + k;
      if (src < 0 || src >= seq_len) continue;
      p1t += LoadAsDouble(x, dtype, x_bd + seq_len + src) *
             LoadAsDouble(wp, dtype, wp_d + kp + k);
      p2t += LoadAsDouble(x, dtype, x_bd + 2 * seq_len + src) *
             LoadAsDouble(wp, dtype, wp_d + 2 * kp + k);
    }
    const double g_t = p1t * p2t;
    const double y_val = mix + LoadAsDouble(sb, dtype, dd) * g_t;
    // p0[t]（yGated 用）。
    double p0t = 0.0;
    for (int k = 0; k < kp; ++k) {
      const long long src = tt - kp + 1 + k;
      if (src < 0 || src >= seq_len) continue;
      p0t += LoadAsDouble(x, dtype, x_bd + src) *
             LoadAsDouble(wp, dtype, wp_d + k);
    }
    StoreDtype(y, dtype, index, y_val);
    StoreDtype(ygated, dtype, index, p0t * y_val);
  }
}

// ── ⑥ B2B 反向 dx（一线程一 (b,d,s,τ)）───────────────────────────────────────
//
// dx[b,d,s,τ] = Σ_k wp[d,s,k]·dproj[s][τ+Kp-1-k]（界内）。
// dproj[0][u] = dy[u]·y[u]；dproj[1][u] = dg[u]·p2[u]；dproj[2][u] = dg[u]·p1[u]。
// dg[u] = sb·dY[u] + Σ_j wm[j]·dY[u+Km-1-j]；dY[u] = dy[u]·p0[u]。
extern "C" __global__ void d1_b2b_bwd_dx_kernel(const void* x, const void* wp,
                                                const void* wm,
                                                const void* sb, const void* y,
                                                const void* dy, void* dx,
                                                int dtype, int b_count,
                                                int d_count, int seq_len,
                                                int kp, int km, long long total) {
  const long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
  for (long long index = static_cast<long long>(blockIdx.x) * blockDim.x +
                         threadIdx.x;
       index < total; index += stride) {
    // index = ((b·D + d)·3 + s)·L + τ
    const long long tt = index % seq_len;
    const long long rest = index / seq_len;
    const long long ss = rest % 3;
    const long long rest2 = rest / 3;
    const long long dd = rest2 % d_count;
    const long long bb = rest2 / d_count;
    const long long x_bd = (bb * d_count + dd) * 3 * seq_len;
    const long long y_bd = (bb * d_count + dd) * seq_len;
    const long long wp_d = dd * 3 * kp;
    const long long wm_d = dd * km;
    const double sb_d = LoadAsDouble(sb, dtype, dd);

    double acc = 0.0;
    for (int k = 0; k < kp; ++k) {
      const long long u = tt + kp - 1 - k;  // dproj 的位置
      if (u < 0 || u >= seq_len) continue;
      // 重算 p0/p1/p2 at u（dY/dg 与 dproj1/2 都要）。
      double p0 = 0.0, p1 = 0.0, p2 = 0.0;
      for (int j = 0; j < kp; ++j) {
        const long long src = u - kp + 1 + j;
        if (src < 0 || src >= seq_len) continue;
        p0 += LoadAsDouble(x, dtype, x_bd + src) *
              LoadAsDouble(wp, dtype, wp_d + j);
        p1 += LoadAsDouble(x, dtype, x_bd + seq_len + src) *
              LoadAsDouble(wp, dtype, wp_d + kp + j);
        p2 += LoadAsDouble(x, dtype, x_bd + 2 * seq_len + src) *
              LoadAsDouble(wp, dtype, wp_d + 2 * kp + j);
      }
      const double dy_u = LoadAsDouble(dy, dtype, y_bd + u);
      const double dY_u = dy_u * p0;
      // dg[u] = sb·dY[u] + Σ_j wm[j]·dY[u+Km-1-j]。
      double dg_u = sb_d * dY_u;
      for (int j = 0; j < km; ++j) {
        const long long v = u + km - 1 - j;
        if (v < 0 || v >= seq_len) continue;
        // dY[v] = dy[v]·p0[v] —— p0[v] 重算。
        double p0v = 0.0;
        for (int m = 0; m < kp; ++m) {
          const long long src = v - kp + 1 + m;
          if (src < 0 || src >= seq_len) continue;
          p0v += LoadAsDouble(x, dtype, x_bd + src) *
                 LoadAsDouble(wp, dtype, wp_d + m);
        }
        dg_u += LoadAsDouble(wm, dtype, wm_d + j) *
                (LoadAsDouble(dy, dtype, y_bd + v) * p0v);
      }
      const double y_u = LoadAsDouble(y, dtype, y_bd + u);
      double dproj = 0.0;
      if (ss == 0) {
        dproj = dy_u * y_u;          // dproj0 = dy·y
      } else if (ss == 1) {
        dproj = dg_u * p2;           // dproj1 = dg·p2
      } else {
        dproj = dg_u * p1;           // dproj2 = dg·p1
      }
      acc += LoadAsDouble(wp, dtype, wp_d + ss * kp + k) * dproj;
    }
    StoreDtype(dx, dtype, index, acc);
  }
}

// ── ⑦ B2B 反向 dweightsProj（累加；一线程一 (d,s,k)）─────────────────────────
//
// dwp[d,s,k] += Σ_{b,t} x[b,d,s,t-Kp+1+k]·dproj[s][t]。
extern "C" __global__ void d1_b2b_bwd_dwp_kernel(const void* x, const void* wp,
                                                 const void* wm,
                                                 const void* sb, const void* y,
                                                 const void* dy, void* dwp,
                                                 int dtype, int b_count,
                                                 int d_count, int seq_len,
                                                 int kp, int km) {
  const long long index =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long total = static_cast<long long>(d_count) * 3 * kp;
  if (index >= total) return;
  const long long kk = index % kp;
  const long long rest = index / kp;
  const long long ss = rest % 3;
  const long long dd = rest / 3;
  const long long wp_d = dd * 3 * kp;
  const long long wm_d = dd * km;
  const double sb_d = LoadAsDouble(sb, dtype, dd);

  double acc = 0.0;
  for (int bb = 0; bb < b_count; ++bb) {
    const long long x_bd = (bb * d_count + dd) * 3 * seq_len;
    const long long y_bd = (bb * d_count + dd) * seq_len;
    for (long long t = 0; t < seq_len; ++t) {
      // 重算 p0/p1/p2 at t。
      double p0 = 0.0, p1 = 0.0, p2 = 0.0;
      for (int j = 0; j < kp; ++j) {
        const long long src = t - kp + 1 + j;
        if (src < 0 || src >= seq_len) continue;
        p0 += LoadAsDouble(x, dtype, x_bd + src) *
              LoadAsDouble(wp, dtype, wp_d + j);
        p1 += LoadAsDouble(x, dtype, x_bd + seq_len + src) *
              LoadAsDouble(wp, dtype, wp_d + kp + j);
        p2 += LoadAsDouble(x, dtype, x_bd + 2 * seq_len + src) *
              LoadAsDouble(wp, dtype, wp_d + 2 * kp + j);
      }
      const double dy_t = LoadAsDouble(dy, dtype, y_bd + t);
      const double dY_t = dy_t * p0;
      double dg_t = sb_d * dY_t;
      for (int j = 0; j < km; ++j) {
        const long long v = t + km - 1 - j;
        if (v < 0 || v >= seq_len) continue;
        double p0v = 0.0;
        for (int m = 0; m < kp; ++m) {
          const long long src = v - kp + 1 + m;
          if (src < 0 || src >= seq_len) continue;
          p0v += LoadAsDouble(x, dtype, x_bd + src) *
                 LoadAsDouble(wp, dtype, wp_d + m);
        }
        dg_t += LoadAsDouble(wm, dtype, wm_d + j) *
                (LoadAsDouble(dy, dtype, y_bd + v) * p0v);
      }
      const double y_t = LoadAsDouble(y, dtype, y_bd + t);
      double dproj = 0.0;
      if (ss == 0) {
        dproj = dy_t * y_t;
      } else if (ss == 1) {
        dproj = dg_t * p2;
      } else {
        dproj = dg_t * p1;
      }
      const long long xsrc = t - kp + 1 + kk;
      if (xsrc < 0 || xsrc >= seq_len) continue;
      acc += LoadAsDouble(x, dtype, x_bd + ss * seq_len + xsrc) * dproj;
    }
  }
  const double old = LoadAsDouble(dwp, kDtypeFloat, index);
  StoreDtype(dwp, kDtypeFloat, index, old + acc);
}

// ── ⑧ B2B 反向 dweightsMixer（累加；一线程一 (d,k)）──────────────────────────
//
// dwm[d,k] += Σ_{b,t} g[b,d,t-Km+1+k]·dY[b,d,t]；dY = dy·p0。
extern "C" __global__ void d1_b2b_bwd_dwm_kernel(const void* x, const void* wp,
                                                 const void* wm,
                                                 const void* sb, const void* y,
                                                 const void* dy, void* dwm,
                                                 int dtype, int b_count,
                                                 int d_count, int seq_len,
                                                 int kp, int km) {
  const long long index =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long total = static_cast<long long>(d_count) * km;
  if (index >= total) return;
  const long long kk = index % km;
  const long long dd = index / km;
  const long long wp_d = dd * 3 * kp;

  double acc = 0.0;
  for (int bb = 0; bb < b_count; ++bb) {
    const long long x_bd = (bb * d_count + dd) * 3 * seq_len;
    const long long y_bd = (bb * d_count + dd) * seq_len;
    for (long long t = 0; t < seq_len; ++t) {
      // dY[t] = dy[t]·p0[t]。
      double p0 = 0.0;
      for (int j = 0; j < kp; ++j) {
        const long long src = t - kp + 1 + j;
        if (src < 0 || src >= seq_len) continue;
        p0 += LoadAsDouble(x, dtype, x_bd + src) *
              LoadAsDouble(wp, dtype, wp_d + j);
      }
      const double dY_t = LoadAsDouble(dy, dtype, y_bd + t) * p0;
      // g[t-Km+1+kk] = p1[u]·p2[u]，u = t-Km+1+kk。
      const long long u = t - km + 1 + kk;
      if (u < 0 || u >= seq_len) continue;
      double p1 = 0.0, p2 = 0.0;
      for (int j = 0; j < kp; ++j) {
        const long long src = u - kp + 1 + j;
        if (src < 0 || src >= seq_len) continue;
        p1 += LoadAsDouble(x, dtype, x_bd + seq_len + src) *
              LoadAsDouble(wp, dtype, wp_d + kp + j);
        p2 += LoadAsDouble(x, dtype, x_bd + 2 * seq_len + src) *
              LoadAsDouble(wp, dtype, wp_d + 2 * kp + j);
      }
      acc += (p1 * p2) * dY_t;
    }
  }
  const double old = LoadAsDouble(dwm, kDtypeFloat, index);
  StoreDtype(dwm, kDtypeFloat, index, old + acc);
}

// ── ⑨ B2B 反向 dskipBias（累加；一线程一 d）──────────────────────────────────
//
// dsb[d] += Σ_{b,t} dY[b,d,t]·g[b,d,t]。
extern "C" __global__ void d1_b2b_bwd_dsb_kernel(const void* x, const void* wp,
                                                 const void* wm,
                                                 const void* sb, const void* y,
                                                 const void* dy, void* dsb,
                                                 int dtype, int b_count,
                                                 int d_count, int seq_len,
                                                 int kp, int km) {
  const long long dd =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (dd >= d_count) return;
  const long long wp_d = dd * 3 * kp;

  double acc = 0.0;
  for (int bb = 0; bb < b_count; ++bb) {
    const long long x_bd = (bb * d_count + dd) * 3 * seq_len;
    const long long y_bd = (bb * d_count + dd) * seq_len;
    for (long long t = 0; t < seq_len; ++t) {
      double p0 = 0.0, p1 = 0.0, p2 = 0.0;
      for (int j = 0; j < kp; ++j) {
        const long long src = t - kp + 1 + j;
        if (src < 0 || src >= seq_len) continue;
        p0 += LoadAsDouble(x, dtype, x_bd + src) *
              LoadAsDouble(wp, dtype, wp_d + j);
        p1 += LoadAsDouble(x, dtype, x_bd + seq_len + src) *
              LoadAsDouble(wp, dtype, wp_d + kp + j);
        p2 += LoadAsDouble(x, dtype, x_bd + 2 * seq_len + src) *
              LoadAsDouble(wp, dtype, wp_d + 2 * kp + j);
      }
      const double dY_t = LoadAsDouble(dy, dtype, y_bd + t) * p0;
      acc += dY_t * (p1 * p2);
    }
  }
  const double old = LoadAsDouble(dsb, kDtypeFloat, dd);
  StoreDtype(dsb, kDtypeFloat, dd, old + acc);
}
