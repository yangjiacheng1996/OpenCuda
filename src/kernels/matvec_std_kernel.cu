// OpenCuda · 自写内核 · matvec 标准格式族（symv 对称 / trmv 三角无标量 / gbmv 带状）
//
// 任务：T-cublas-v1-l2-matvec-std · SA-0120（阶段 1 批次 1/3：V1 L2 matvec 标准 34 符号）
//
// ── 语义（全部 SA-0120 探针钉死，2026-12-10，~/sa0120/probe/ + out/；
//    cuBLAS 13.x 文档 §2.6.1/§2.6.8/§2.6.15 + 值级三重锚定）──────────────────────
//
//   symv（uplo, n, alpha, A lda, x, beta, y）：
//     y[i] = alpha·Σ_j S(i,j)·x[j] + beta·y[i]；S(i,j) = 存储的三角元素：
//       uplo=L → A[max(i,j) + min(i,j)*lda]；uplo=U → A[min(i,j) + max(i,j)*lda]。
//     A 是 n×n 列主序（lda ≥ n），只用一个三角（另一三角 NaN 毒化探针 nan_free=1）。
//     **复数无共轭**（symv = 对称 A=A^T，非 Hermitian —— C 族双解释对照 e_noj=0）。
//
//   trmv（uplo, trans, diag, n, A lda, x）—— **无 alpha/beta**：
//     y := op(A)·x（trans N: A(i,j)；T: A(j,i)；C: conj(A(j,i)) —— 本地只 N/T，
//     C 转发）；A(a,b) 只用三角内（L: a≥b；U: a≤b）；diag=UNIT → 对角系数 1
//     （不读存储 —— NaN 对角探针干净）；diag=NON_UNIT → 读存储。
//     **x 既读既写（in-place 是固有模式）→ 内核经 scratch 两阶段**（见下）。
//
//   gbmv（trans, m, n, kl, ku, alpha, A lda, x, beta, y）：
//     **A 恒 m×n 列主序带状**（cuBLAS 文档 §2.6.1「A is an array of dimension
//     lda x n」+ 非方形脉冲探针 imp_gbmv_tns 实证 —— **不是** netlib 的 trans 换维）：
//       A(i,j) 存 slot = ku + (i-j) + j*lda；band i-j ∈ [-ku, kl]（i∈[0,m), j∈[0,n)）；
//       lda ≥ kl+ku+1；带外不引用（NaN 毒化探针 nan_free=1）。
//     trans=N：y（长 m）= alpha·A·x（长 n）+ beta·y。
//     trans=T：y（长 n）= alpha·A^T·x（长 m）+ beta·y → y[q] = alpha·Σ_i A(i,q)x[i] + beta·y[q]。
//     trans=C：共轭 A（imp_gbmv_ccplx 虚部 +1→-1 钉死）—— 本地只 N/T，C 转发。
//
// ── 状态机（逐族探针钉死 —— **三族互不相同，且都 ≠ gemv/hpmv**；§7 坑级发现）──
//
//   symv（sm_symv S 全矩阵 16 + C 16）：
//     **alpha==0 也恒读 A/x**（a0b0_anan/a0b1_anan → NaN 传播 —— 0·NaN = NaN）；
//     beta==0 不读 y（a1b0_ynan 干净）；a0b0（clean）→ y = 0·acc = 0。
//     → 内核：acc 恒计算；epilogue = alpha*acc + (beta≠0 ? beta*y[i] : 0)。
//   gbmv（sm_gbmv S 全矩阵 16 + C 关键格）：
//     **(alpha==0 ∧ beta≠0) → 不读 A/x**（a0b1_anan/a0b1_xnan → beta·y 干净）；
//     其余组合恒读 A/x（a0b0_anan → 0·acc NaN 传播）；beta≠0 才读 y。
//     → 内核：need_acc = (alpha≠0 || beta==0)；total = need_acc ? acc : 0；
//       epilogue = alpha*total + (beta≠0 ? beta*y[o] : 0)。
//   trmv：无标量 → 无状态机；全量覆写（y 只写不读）。
//
// ── trmv in-place 与 scratch（本文件唯一的非平凡机制）──────────────────────────
//
//   trmv 只有一个向量（x 既读既写）—— block-per-output 内核若直接读 x 写 x：
//   block k 写 x[k] 时 block i 可能还在读 x[k] → **竞态**。官方正确支持 in-place
//   （sem_trmv 8 组合 + inplace 探针全 PASS）→ 本地必须忠实。方案：
//     ① copy 内核：x → g_matvec_scratch（模块内 __device__ 固定缓冲，4 MB）；
//     ② compute 内核：读 scratch、写 x。两内核同流定序 → 正确。
//   全异步（无主机同步 / 无驱动分配）；流捕获安全（纯内核启动）。
//   限制：n > kMatvecScratchElems（262144）→ 准入转发（dim_too_large）；
//   同上下文多流并发 trmv 共享 scratch → 竞态（诚实标注 §8；观测面 0 调用）。
//
// ── 并行与确定性 ──────────────────────────────────────────────────────────────
//
//   一个 block 一个输出（grid = 输出长度），256 线程切归约维；固定树归约
//   （warp shuffle → 8 warp → 首 warp 树）→ 顺序固定 → 跨运行逐位自洽
//   （gemv_mixed_kernel.cu 同款同源）。复数：re/im 各一棵树（分量序固定）。
//   累加：S/C = fp32（朴素；探针裕量 ≥15×« rtol=1e-5）；D/Z = fp64（裕量 »1e-10）。
//
// ── 形参顺序 = 启动器 matvec_std_launcher.cc 的 kernel_params 顺序（逐字一致）──
//   extern "C" 必须（PTX 里是 C 名，cuModuleGetFunction 按 C 名找）。
//   注释风格：只用 // 行注释。

#include <cuComplex.h>  // cuComplex（=float2）/ cuDoubleComplex（=double2）
#include <type_traits>

#include "kernels/matvec_std_launcher.h"  // kMatvecTrmvScratchElems（scratch 容量单一来源）

namespace opencuda {
namespace kernels {
namespace matvec_std_detail {

// 与启动器一致（matvec_std_launcher.cc 的 kMatvecBlockThreads）。
constexpr int kMatvecBlockThreads = 256;
constexpr int kMatvecWarps = kMatvecBlockThreads / 32;

// trmv scratch（模块内固定设备缓冲）：kMatvecTrmvScratchElems 元素 × 16 B
// （最大元素类型）= 4 MB。以 long long 数组声明（8 B 对齐 ≥ 所有元素类型；
// cuComplex 8 B 对齐 ✓）；内核内按 T* 重解释（同一模块内直接引用 —— 无需 extern）。
__device__ long long g_matvec_scratch[opencuda::kernels::kMatvecTrmvScratchElems * 2];

// ── 固定树归约（gemv_mixed_kernel.cu 的 BlockReduceSum256 同源）────────────────
__device__ __forceinline__ float MatvecBlockReduceF(float value, float* scratch) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    scratch[warp] = value;
  }
  __syncthreads();
  if (warp == 0) {
    float partial = (lane < kMatvecWarps) ? scratch[lane] : 0.0f;
#pragma unroll
    for (int offset = kMatvecWarps / 2; offset > 0; offset >>= 1) {
      partial += __shfl_down_sync(0xffffffffu, partial, offset);
    }
    if (lane == 0) {
      scratch[0] = partial;
    }
  }
  __syncthreads();
  return scratch[0];
}

__device__ __forceinline__ double MatvecBlockReduceD(double value, double* scratch) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    scratch[warp] = value;
  }
  __syncthreads();
  if (warp == 0) {
    double partial = (lane < kMatvecWarps) ? scratch[lane] : 0.0;
#pragma unroll
    for (int offset = kMatvecWarps / 2; offset > 0; offset >>= 1) {
      partial += __shfl_down_sync(0xffffffffu, partial, offset);
    }
    if (lane == 0) {
      scratch[0] = partial;
    }
  }
  __syncthreads();
  return scratch[0];
}

// ── 标量运算 traits（T = float / double / cuComplex / cuDoubleComplex）──────────
// 复数 = 分量运算（IEEE：0·NaN = NaN 传播 ✓ 状态机依赖）。

template <typename T>
__device__ __forceinline__ T MatvecZero() {
  return static_cast<T>(0);
}
template <>
__device__ __forceinline__ cuComplex MatvecZero<cuComplex>() {
  cuComplex z;
  z.x = 0.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex MatvecZero<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 0.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T MatvecMul(T a, T b) {
  return static_cast<T>(a * b);
}
template <>
__device__ __forceinline__ cuComplex MatvecMul<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex MatvecMul<cuDoubleComplex>(cuDoubleComplex a,
                                                                       cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}

template <typename T>
__device__ __forceinline__ T MatvecAdd(T a, T b) {
  return static_cast<T>(a + b);
}
template <>
__device__ __forceinline__ cuComplex MatvecAdd<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex MatvecAdd<cuDoubleComplex>(cuDoubleComplex a,
                                                                       cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}

// 标量非零判定（复数：任一分量非零 → 非零）。
template <typename T>
__device__ __forceinline__ bool MatvecNonZero(T v) {
  return v != static_cast<T>(0);
}
template <>
__device__ __forceinline__ bool MatvecNonZero<cuComplex>(cuComplex v) {
  return v.x != 0.0f || v.y != 0.0f;
}
template <>
__device__ __forceinline__ bool MatvecNonZero<cuDoubleComplex>(cuDoubleComplex v) {
  return v.x != 0.0 || v.y != 0.0;
}

// ── symv 主体 ─────────────────────────────────────────────────────────────────
// block-per-output：blockIdx.x = i ∈ [0,n)。归约维 j ∈ [0,n) 全行（三角索引）。
// 状态机：acc 恒计算（alpha==0 也读 A/x）；epilogue = alpha*acc + (beta≠0 ? beta*y[i] : 0)。
template <typename T>
__device__ __forceinline__ void MatvecSymvBody(const T* a, const T* x, T* y, int n, int lda,
                                               int uplo, T alpha, T beta) {
  const int i = static_cast<int>(blockIdx.x);
  if (i >= n) {
    return;
  }
  const int tid = threadIdx.x;
  T acc = MatvecZero<T>();
  for (int j = tid; j < n; j += kMatvecBlockThreads) {
    // S(i,j)：uplo=L → 存储 (max(i,j), min(i,j))；uplo=U → 存储 (min(i,j), max(i,j))。
    const int r = (i >= j) ? i : j;
    const int c = (i >= j) ? j : i;
    const int rr = (uplo == 0) ? r : c;
    const int cc = (uplo == 0) ? c : r;
    acc = MatvecAdd<T>(acc, MatvecMul<T>(a[(size_t)rr + (size_t)cc * lda], x[j]));
  }
  // 归约（复数 = re/im 各一棵树；分量序固定 → 确定性）+ epilogue。
  if constexpr (std::is_same<T, cuComplex>::value) {
    __shared__ float scratch_re[kMatvecWarps];
    __shared__ float scratch_im[kMatvecWarps];
    const float total_re = MatvecBlockReduceF(acc.x, scratch_re);
    const float total_im = MatvecBlockReduceF(acc.y, scratch_im);
    if (tid == 0) {
      cuComplex total;
      total.x = total_re;
      total.y = total_im;
      cuComplex value = MatvecMul<cuComplex>(alpha, total);
      if (MatvecNonZero<cuComplex>(beta)) {
        value = MatvecAdd<cuComplex>(value, MatvecMul<cuComplex>(beta, y[i]));
      }
      y[i] = value;
    }
  } else if constexpr (std::is_same<T, cuDoubleComplex>::value) {
    __shared__ double scratch_re[kMatvecWarps];
    __shared__ double scratch_im[kMatvecWarps];
    const double total_re = MatvecBlockReduceD(acc.x, scratch_re);
    const double total_im = MatvecBlockReduceD(acc.y, scratch_im);
    if (tid == 0) {
      cuDoubleComplex total;
      total.x = total_re;
      total.y = total_im;
      cuDoubleComplex value = MatvecMul<cuDoubleComplex>(alpha, total);
      if (MatvecNonZero<cuDoubleComplex>(beta)) {
        value = MatvecAdd<cuDoubleComplex>(value, MatvecMul<cuDoubleComplex>(beta, y[i]));
      }
      y[i] = value;
    }
  } else if constexpr (std::is_same<T, float>::value) {
    __shared__ float scratch[kMatvecWarps];
    const float total = MatvecBlockReduceF(acc, scratch);
    if (tid == 0) {
      T value = MatvecMul<T>(alpha, total);
      if (MatvecNonZero<T>(beta)) {
        value = MatvecAdd<T>(value, MatvecMul<T>(beta, y[i]));
      }
      y[i] = value;
    }
  } else {
    __shared__ double scratch[kMatvecWarps];
    const double total = MatvecBlockReduceD(acc, scratch);
    if (tid == 0) {
      T value = MatvecMul<T>(alpha, total);
      if (MatvecNonZero<T>(beta)) {
        value = MatvecAdd<T>(value, MatvecMul<T>(beta, y[i]));
      }
      y[i] = value;
    }
  }
}

// ── trmv 主体（compute 阶段：读模块内 scratch、写 y=x —— in-place 安全）────────
// block-per-output：blockIdx.x = i ∈ [0,n)。归约维 j ∈ [0,n)（三角内才有项）。
// trans：0 = N（M(i,j)=A(i,j)）；1 = T（M(i,j)=A(j,i)）。本地不支持 C（转发）。
// diag：0 = NON_UNIT（对角读存储）；1 = UNIT（对角系数 1，不读存储）。
// ⚠ 读源 = g_matvec_scratch（模块内固定缓冲 —— copy 阶段已把 x 拷进去；
//   主机侧不传地址，内核直接引用 → 无 cuModuleGetGlobal 簿记）。
template <typename T>
__device__ __forceinline__ void MatvecTrmvBody(const T* a, T* y, int n, int lda, int uplo,
                                               int trans, int diag) {
  const int i = static_cast<int>(blockIdx.x);
  if (i >= n) {
    return;
  }
  const int tid = threadIdx.x;
  const T* xin = reinterpret_cast<const T*>(g_matvec_scratch);
  T acc = MatvecZero<T>();
  for (int j = tid; j < n; j += kMatvecBlockThreads) {
    // op(A)(i,j) 的存储元素 (aa,bb)：N → (i,j)；T → (j,i)。
    const int aa = (trans == 1) ? j : i;
    const int bb = (trans == 1) ? i : j;
    const bool in_tri = (uplo == 0) ? (aa >= bb) : (aa <= bb);
    if (!in_tri) {
      continue;
    }
    if (aa == bb && diag == 1) {
      // UNIT：对角系数 1（不读存储 —— NaN 对角探针干净）。
      acc = MatvecAdd<T>(acc, xin[j]);
      continue;
    }
    acc = MatvecAdd<T>(acc, MatvecMul<T>(a[(size_t)aa + (size_t)bb * lda], xin[j]));
  }
  // 归约 + 全量覆写（无标量；y 只写不读）。
  if constexpr (std::is_same<T, cuComplex>::value) {
    __shared__ float scratch_re[kMatvecWarps];
    __shared__ float scratch_im[kMatvecWarps];
    const float total_re = MatvecBlockReduceF(acc.x, scratch_re);
    const float total_im = MatvecBlockReduceF(acc.y, scratch_im);
    if (tid == 0) {
      cuComplex total;
      total.x = total_re;
      total.y = total_im;
      y[i] = total;
    }
  } else if constexpr (std::is_same<T, cuDoubleComplex>::value) {
    __shared__ double scratch_re[kMatvecWarps];
    __shared__ double scratch_im[kMatvecWarps];
    const double total_re = MatvecBlockReduceD(acc.x, scratch_re);
    const double total_im = MatvecBlockReduceD(acc.y, scratch_im);
    if (tid == 0) {
      cuDoubleComplex total;
      total.x = total_re;
      total.y = total_im;
      y[i] = total;
    }
  } else if constexpr (std::is_same<T, float>::value) {
    __shared__ float scratch[kMatvecWarps];
    const float total = MatvecBlockReduceF(acc, scratch);
    if (tid == 0) {
      y[i] = static_cast<T>(total);
    }
  } else {
    __shared__ double scratch[kMatvecWarps];
    const double total = MatvecBlockReduceD(acc, scratch);
    if (tid == 0) {
      y[i] = static_cast<T>(total);
    }
  }
}

// ── trmv copy 阶段（x → scratch；in-place 安全的第一半；grid-stride）───────────
template <typename T>
__device__ __forceinline__ void MatvecTrmvCopyBody(const T* x, int n) {
  T* scratch = reinterpret_cast<T*>(g_matvec_scratch);
  const int stride = gridDim.x * kMatvecBlockThreads;
  for (int idx = blockIdx.x * kMatvecBlockThreads + threadIdx.x; idx < n; idx += stride) {
    scratch[idx] = x[idx];
  }
}

// ── gbmv 主体 ─────────────────────────────────────────────────────────────────
// trans=N：o = i ∈ [0,m)；归约 j ∈ [max(0,i-ku), min(n,i+kl+1))；slot = ku+(i-j)+j*lda。
// trans=T：o = q ∈ [0,n)；归约 r ∈ [max(0,q-ku), min(m,q+kl+1))；slot = ku+(r-q)+q*lda；
//          x 下标 = r（x 长 m）。
// 状态机：need_acc = (alpha≠0 || beta==0)；total = need_acc ? acc : 0；
//         epilogue = alpha*total + (beta≠0 ? beta*y[o] : 0)。
template <typename T>
__device__ __forceinline__ void MatvecGbmvBody(const T* a, const T* x, T* y, int m, int n, int kl,
                                               int ku, int lda, int trans, T alpha, T beta) {
  const int o = static_cast<int>(blockIdx.x);
  const int out_len = (trans == 0) ? m : n;
  if (o >= out_len) {
    return;
  }
  const int tid = threadIdx.x;
  const bool alpha_nonzero = MatvecNonZero<T>(alpha);
  const bool beta_nonzero = MatvecNonZero<T>(beta);
  const bool need_acc = alpha_nonzero || !beta_nonzero;  // 状态机（gbmv 约定）。
  T acc = MatvecZero<T>();
  if (need_acc) {
    if (trans == 0) {
      // trans=N：y[o] = Σ_j A(o,j)x[j]；band o-j ∈ [-ku, kl] → j ∈ [o-kl, o+ku]。
      const int j_lo = (o - kl > 0) ? (o - kl) : 0;
      const int j_hi = (o + ku + 1 < n) ? (o + ku + 1) : n;
      for (int j = j_lo + tid; j < j_hi; j += kMatvecBlockThreads) {
        const int d = o - j;  // ∈ [-ku, kl]
        acc = MatvecAdd<T>(acc, MatvecMul<T>(a[(size_t)(ku + d) + (size_t)j * lda], x[j]));
      }
    } else {
      // trans=T：y[o] = Σ_r A(r,o)x[r]；band r-o ∈ [-ku, kl] → r ∈ [o-ku, o+kl]。
      const int r_lo = (o - ku > 0) ? (o - ku) : 0;
      const int r_hi = (o + kl + 1 < m) ? (o + kl + 1) : m;
      for (int r = r_lo + tid; r < r_hi; r += kMatvecBlockThreads) {
        const int d = r - o;  // ∈ [-ku, kl]
        acc = MatvecAdd<T>(acc, MatvecMul<T>(a[(size_t)(ku + d) + (size_t)o * lda], x[r]));
      }
    }
  }
  // 归约 + epilogue（alpha*total：total=0 当 !need_acc → 0 项干净；acc NaN 当
  // need_acc∧alpha==0 → 0·NaN 传播 ✓ gbmv a0b0 约定）。
  if constexpr (std::is_same<T, cuComplex>::value) {
    __shared__ float scratch_re[kMatvecWarps];
    __shared__ float scratch_im[kMatvecWarps];
    const float total_re = MatvecBlockReduceF(acc.x, scratch_re);
    const float total_im = MatvecBlockReduceF(acc.y, scratch_im);
    if (tid == 0) {
      cuComplex total;
      total.x = total_re;
      total.y = total_im;
      cuComplex value = MatvecMul<cuComplex>(alpha, total);
      if (beta_nonzero) {
        value = MatvecAdd<cuComplex>(value, MatvecMul<cuComplex>(beta, y[o]));
      }
      y[o] = value;
    }
  } else if constexpr (std::is_same<T, cuDoubleComplex>::value) {
    __shared__ double scratch_re[kMatvecWarps];
    __shared__ double scratch_im[kMatvecWarps];
    const double total_re = MatvecBlockReduceD(acc.x, scratch_re);
    const double total_im = MatvecBlockReduceD(acc.y, scratch_im);
    if (tid == 0) {
      cuDoubleComplex total;
      total.x = total_re;
      total.y = total_im;
      cuDoubleComplex value = MatvecMul<cuDoubleComplex>(alpha, total);
      if (beta_nonzero) {
        value = MatvecAdd<cuDoubleComplex>(value, MatvecMul<cuDoubleComplex>(beta, y[o]));
      }
      y[o] = value;
    }
  } else if constexpr (std::is_same<T, float>::value) {
    __shared__ float scratch[kMatvecWarps];
    const float total = MatvecBlockReduceF(acc, scratch);
    if (tid == 0) {
      T value = MatvecMul<T>(alpha, total);
      if (beta_nonzero) {
        value = MatvecAdd<T>(value, MatvecMul<T>(beta, y[o]));
      }
      y[o] = value;
    }
  } else {
    __shared__ double scratch[kMatvecWarps];
    const double total = MatvecBlockReduceD(acc, scratch);
    if (tid == 0) {
      T value = MatvecMul<T>(alpha, total);
      if (beta_nonzero) {
        value = MatvecAdd<T>(value, MatvecMul<T>(beta, y[o]));
      }
      y[o] = value;
    }
  }
}

}  // namespace matvec_std_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（12 个 = 3 族 × 4 类型）。形参顺序 = 启动器 kernel_params。
// grid：symv/trmv = n；gbmv = (trans==N ? m : n)。block = 256。
// copy 入口（4 个）：grid-stride（grid = ceil(n/256)）。
// ════════════════════════════════════════════════════════════════════════════

// ── symv（8 形参：a, x, y, n, lda, uplo, alpha, beta）──
extern "C" __global__ __launch_bounds__(256) void
matvec_symv_f32(const float* a, const float* x, float* y, int n, int lda, int uplo, float alpha,
                float beta) {
  opencuda::kernels::matvec_std_detail::MatvecSymvBody<float>(a, x, y, n, lda, uplo, alpha, beta);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_symv_f64(const double* a, const double* x, double* y, int n, int lda, int uplo, double alpha,
                double beta) {
  opencuda::kernels::matvec_std_detail::MatvecSymvBody<double>(a, x, y, n, lda, uplo, alpha, beta);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_symv_c32(const cuComplex* a, const cuComplex* x, cuComplex* y, int n, int lda, int uplo,
                cuComplex alpha, cuComplex beta) {
  opencuda::kernels::matvec_std_detail::MatvecSymvBody<cuComplex>(a, x, y, n, lda, uplo, alpha, beta);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_symv_z64(const cuDoubleComplex* a, const cuDoubleComplex* x, cuDoubleComplex* y, int n,
                int lda, int uplo, cuDoubleComplex alpha, cuDoubleComplex beta) {
  opencuda::kernels::matvec_std_detail::MatvecSymvBody<cuDoubleComplex>(a, x, y, n, lda, uplo, alpha,
                                                                        beta);
}

// ── trmv copy（3 形参：x, scratch_dst_unused —— scratch 在模块内；形参 = x, n）──
// 形参：(x, n)。grid = ceil(n/256)，block = 256，grid-stride。
extern "C" __global__ __launch_bounds__(256) void
matvec_trmv_copy_f32(const float* x, int n) {
  opencuda::kernels::matvec_std_detail::MatvecTrmvCopyBody<float>(x, n);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_trmv_copy_f64(const double* x, int n) {
  opencuda::kernels::matvec_std_detail::MatvecTrmvCopyBody<double>(x, n);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_trmv_copy_c32(const cuComplex* x, int n) {
  opencuda::kernels::matvec_std_detail::MatvecTrmvCopyBody<cuComplex>(x, n);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_trmv_copy_z64(const cuDoubleComplex* x, int n) {
  opencuda::kernels::matvec_std_detail::MatvecTrmvCopyBody<cuDoubleComplex>(x, n);
}

// ── trmv compute（7 形参：a, y(=x), n, lda, uplo, trans, diag；读源 = 模块内
// scratch —— 主机侧不传地址）──
extern "C" __global__ __launch_bounds__(256) void
matvec_trmv_f32(const float* a, float* y, int n, int lda, int uplo, int trans, int diag) {
  opencuda::kernels::matvec_std_detail::MatvecTrmvBody<float>(a, y, n, lda, uplo, trans, diag);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_trmv_f64(const double* a, double* y, int n, int lda, int uplo, int trans, int diag) {
  opencuda::kernels::matvec_std_detail::MatvecTrmvBody<double>(a, y, n, lda, uplo, trans, diag);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_trmv_c32(const cuComplex* a, cuComplex* y, int n, int lda, int uplo, int trans, int diag) {
  opencuda::kernels::matvec_std_detail::MatvecTrmvBody<cuComplex>(a, y, n, lda, uplo, trans, diag);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_trmv_z64(const cuDoubleComplex* a, cuDoubleComplex* y, int n, int lda, int uplo, int trans,
                int diag) {
  opencuda::kernels::matvec_std_detail::MatvecTrmvBody<cuDoubleComplex>(a, y, n, lda, uplo, trans,
                                                                        diag);
}

// ── gbmv（11 形参：a, x, y, m, n, kl, ku, lda, trans, alpha, beta）──
extern "C" __global__ __launch_bounds__(256) void
matvec_gbmv_f32(const float* a, const float* x, float* y, int m, int n, int kl, int ku, int lda,
                int trans, float alpha, float beta) {
  opencuda::kernels::matvec_std_detail::MatvecGbmvBody<float>(a, x, y, m, n, kl, ku, lda, trans,
                                                              alpha, beta);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_gbmv_f64(const double* a, const double* x, double* y, int m, int n, int kl, int ku, int lda,
                int trans, double alpha, double beta) {
  opencuda::kernels::matvec_std_detail::MatvecGbmvBody<double>(a, x, y, m, n, kl, ku, lda, trans,
                                                               alpha, beta);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_gbmv_c32(const cuComplex* a, const cuComplex* x, cuComplex* y, int m, int n, int kl, int ku,
                int lda, int trans, cuComplex alpha, cuComplex beta) {
  opencuda::kernels::matvec_std_detail::MatvecGbmvBody<cuComplex>(a, x, y, m, n, kl, ku, lda, trans,
                                                                  alpha, beta);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_gbmv_z64(const cuDoubleComplex* a, const cuDoubleComplex* x, cuDoubleComplex* y, int m,
                int n, int kl, int ku, int lda, int trans, cuDoubleComplex alpha,
                cuDoubleComplex beta) {
  opencuda::kernels::matvec_std_detail::MatvecGbmvBody<cuDoubleComplex>(a, x, y, m, n, kl, ku, lda,
                                                                        trans, alpha, beta);
}