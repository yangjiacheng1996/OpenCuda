// OpenCuda · 自写内核 · matvec packed/banded 族（tbmv 三角 band / tpmv packed 三角 /
// sbmv 对称 band / hbmv Hermitian band / hemv Hermitian 满矩阵）
//
// 任务：T-cublas-v1-l2-matvec-packed · SA-0122（阶段 1 收官批：V1 L2 matvec packed/banded 42 符号）
//
// ── 语义（全部 SA-0122 探针钉死，2026-12-10，~/sa0122/probe/ + out/；
//    cuBLAS 13.x 文档 §2.6.4/§2.6.11/§2.6.13/§2.6.17/§2.6.18 + 脉冲探针 + 值级三重锚定）──
//
//   **布局（⚠ 任务书「packed」标签复核：只有 tpmv 是真 packed；其余是 band/满矩阵）**：
//
//   tbmv（uplo, trans, diag, n, k, A lda≥k+1, x, incx）—— **无 alpha/beta**：
//     x := op(A)·x（**in-place 固有** → 内核经 scratch 两阶段，同 SA-0120 trmv）。
//     band 存储（文档 §2.6.11 + 脉冲探针 imp 4/4）：
//       uplo=L：A(i,j) 存 slot = (i-j) + j*lda；band 0 ≤ i-j ≤ k（主对角在行 0）；
//       uplo=U：A(i,j) 存 slot = k + (i-j) + j*lda；band -k ≤ i-j ≤ 0（主对角在行 k）。
//     trans N: op(A)=A；T: op(A)=A^T；C: 共轭（**本地只 N/T，C 转发** —— 沿 SA-0120）。
//     diag UNIT → 对角系数 1 不读存储。带外不引用（NaN 毒化 nan_free=1）。
//
//   tpmv（uplo, trans, diag, n, AP, x, incx）—— **无 alpha/beta**，in-place：
//     packed 存储 = LAPACK 0-based（文档 §2.6.13 公式有乱码 → **脉冲探针金标准** 60/60）：
//       uplo=L：slot = i + j*(2n-j-1)/2（i ≥ j）；uplo=U：slot = j*(j+1)/2 + i（i ≤ j）。
//     trans/diag 同 tbmv。
//
//   sbmv（uplo, n, k, alpha, A lda≥k+1, x, beta, y）—— 对称 band：
//     band 布局同 tbmv；**对称无共轭**：A(i,j) = 带内存储 / 带外镜像 stored(j,i)
//     （镜像区 NaN 毒化 NAN_FREE=1 → 镜像读存储、带外不引用）。
//     y = alpha·A·x + beta·y。
//
//   hbmv（uplo, n, k, alpha, A lda≥k+1, x, beta, y；C/Z）—— Hermitian band：
//     band 布局同 sbmv；**Hermitian**：带外 = **conj**(stored(j,i))；
//     **对角虚部强制 0**（存储对角虚部=7 → 输出按 0 —— 4 假设模型对照钉死，
//     conj_mirror=1 ∧ diag_zero=1 唯一命中 maxerr≈1e-7/1e-12，其余 ≈4-11）。
//     y = alpha·A·x + beta·y。
//
//   hemv（uplo, n, alpha, A **lda≥max(1,n)** 满矩阵, x, beta, y；C/Z）—— **非 packed/band**！
//     文档 §2.6.17「array of dimension lda x n, lda >= max(1,n)」+ 头文件实核（无 k 参数）。
//     只读 uplo 三角；三角外 = **conj**(stored(j,i))；**对角虚部强制 0**（同 hbmv 钉死）。
//     y = alpha·A·x + beta·y。
//
// ── 状态机（逐族探针钉死 —— sbmv/hbmv/hemv 三族一致 = **symv 风格**）──────────────
//
//   sm_sbmv S 全矩阵 16 + sm_hbmv/sm_hemv C 关键格：
//     **alpha==0 也恒读 A/x**（0·NaN 传播 —— a0b0_anan/a0b1_anan → NaN）；
//     beta==0 不读 y（a0b0_ynan/a1b0_ynan 干净）；a0b0（clean）→ y = 0·acc = 0。
//     **与 gbmv（a0∧b1 不读 A/x）不同！与 symv（SA-0120）相同！**
//     tbmv/tpmv：无标量 → 无状态机（全量覆写 x）。
//   → 内核：acc 恒计算；epilogue = alpha*acc + (beta≠0 ? beta*y[i] : 0)。
//
// ── in-place 与 scratch（tbmv/tpmv —— 同 SA-0120 trmv 机制）──────────────────────
//
//   x 既读既写 → copy x→g_matvec_pb_scratch（模块内 4 MB __device__）+ compute 读
//   scratch 写 x（同流定序，全异步、流捕获安全）。n > kMatvecPbScratchElems → 准入转发。
//
// ── 并行与确定性 ──────────────────────────────────────────────────────────────
//
//   一个 block 一个输出（grid = n），256 线程切归约维；固定树归约 → 跨运行逐位自洽
//   （det ×5 族 5/5 进程逐位稳定 —— 探针实证）。复数：re/im 各一棵树。
//   累加：S/C = fp32（探针裕量 » rtol=1e-5）；D/Z = fp64（探针 err=0 » 1e-10）。
//
// ── 形参顺序 = 启动器 matvec_packed_launcher.cc 的 kernel_params 顺序（逐字一致）──
//   extern "C" 必须（PTX 里是 C 名，cuModuleGetFunction 按 C 名找）。
//   注释风格：只用 // 行注释。

#include <cuComplex.h>  // cuComplex（=float2）/ cuDoubleComplex（=double2）
#include <type_traits>

#include "kernels/matvec_packed_launcher.h"  // kMatvecPbScratchElems

namespace opencuda {
namespace kernels {
namespace matvec_packed_detail {

// 与启动器一致（matvec_packed_launcher.cc 的 kMatvecPbBlockThreads）。
constexpr int kMatvecPbBlockThreads = 256;
constexpr int kMatvecPbWarps = kMatvecPbBlockThreads / 32;

// tbmv/tpmv scratch（模块内固定设备缓冲）：kMatvecPbScratchElems 元素 × 16 B = 4 MB。
// long long 数组（8 B 对齐 ≥ 所有元素类型）；内核内按 T* 重解释。
__device__ long long g_matvec_pb_scratch[opencuda::kernels::kMatvecPbScratchElems * 2];

// ── 固定树归约（matvec_std_kernel.cu 同款）──────────────────────────────────────
__device__ __forceinline__ float MatvecPbReduceF(float value, float* scratch) {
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
    float partial = (lane < kMatvecPbWarps) ? scratch[lane] : 0.0f;
#pragma unroll
    for (int offset = kMatvecPbWarps / 2; offset > 0; offset >>= 1) {
      partial += __shfl_down_sync(0xffffffffu, partial, offset);
    }
    if (lane == 0) {
      scratch[0] = partial;
    }
  }
  __syncthreads();
  return scratch[0];
}

__device__ __forceinline__ double MatvecPbReduceD(double value, double* scratch) {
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
    double partial = (lane < kMatvecPbWarps) ? scratch[lane] : 0.0;
#pragma unroll
    for (int offset = kMatvecPbWarps / 2; offset > 0; offset >>= 1) {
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

template <typename T>
__device__ __forceinline__ T MatvecPbZero() {
  return static_cast<T>(0);
}
template <>
__device__ __forceinline__ cuComplex MatvecPbZero<cuComplex>() {
  cuComplex z;
  z.x = 0.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex MatvecPbZero<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 0.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T MatvecPbMul(T a, T b) {
  return static_cast<T>(a * b);
}
template <>
__device__ __forceinline__ cuComplex MatvecPbMul<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex MatvecPbMul<cuDoubleComplex>(cuDoubleComplex a,
                                                                        cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}

template <typename T>
__device__ __forceinline__ T MatvecPbAdd(T a, T b) {
  return static_cast<T>(a + b);
}
template <>
__device__ __forceinline__ cuComplex MatvecPbAdd<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex MatvecPbAdd<cuDoubleComplex>(cuDoubleComplex a,
                                                                        cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}

// 标量非零判定（复数：任一分量非零 → 非零）。
template <typename T>
__device__ __forceinline__ bool MatvecPbNonZero(T v) {
  return v != static_cast<T>(0);
}
template <>
__device__ __forceinline__ bool MatvecPbNonZero<cuComplex>(cuComplex v) {
  return v.x != 0.0f || v.y != 0.0f;
}
template <>
__device__ __forceinline__ bool MatvecPbNonZero<cuDoubleComplex>(cuDoubleComplex v) {
  return v.x != 0.0 || v.y != 0.0;
}

// 标量 == 0 判定（复数：两分量皆 0）。
template <typename T>
__device__ __forceinline__ bool MatvecPbIsZero(T v) {
  return v == static_cast<T>(0);
}
template <>
__device__ __forceinline__ bool MatvecPbIsZero<cuComplex>(cuComplex v) {
  return v.x == 0.0f && v.y == 0.0f;
}
template <>
__device__ __forceinline__ bool MatvecPbIsZero<cuDoubleComplex>(cuDoubleComplex v) {
  return v.x == 0.0 && v.y == 0.0;
}

// 标量 == 1 判定（复数：re==1 ∧ im==0 —— beta 扫描钉死：精确 1.0/(1,0) 才触发
// 纯拷贝特例；0.5/2/1e±30/(0.5,0)/(2,0) 都读 A）。
template <typename T>
__device__ __forceinline__ bool MatvecPbIsOne(T v) {
  return v == static_cast<T>(1);
}
template <>
__device__ __forceinline__ bool MatvecPbIsOne<cuComplex>(cuComplex v) {
  return v.x == 1.0f && v.y == 0.0f;
}
template <>
__device__ __forceinline__ bool MatvecPbIsOne<cuDoubleComplex>(cuDoubleComplex v) {
  return v.x == 1.0 && v.y == 0.0;
}

// 共轭（仅复数实例化；实数族不调用 —— 恒等由调用侧 if constexpr 保证）。
template <typename T>
__device__ __forceinline__ T MatvecPbConj(T v) {
  return v;
}
template <>
__device__ __forceinline__ cuComplex MatvecPbConj<cuComplex>(cuComplex v) {
  cuComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex MatvecPbConj<cuDoubleComplex>(cuDoubleComplex v) {
  cuDoubleComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}

// 对角虚部强制 0（Hermitian；实数族恒等）。
template <typename T>
__device__ __forceinline__ T MatvecPbDiagReal(T v) {
  return v;
}
template <>
__device__ __forceinline__ cuComplex MatvecPbDiagReal<cuComplex>(cuComplex v) {
  cuComplex r;
  r.x = v.x;
  r.y = 0.0f;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex MatvecPbDiagReal<cuDoubleComplex>(cuDoubleComplex v) {
  cuDoubleComplex r;
  r.x = v.x;
  r.y = 0.0;
  return r;
}

// ── tbmv/tpmv 主体（compute 阶段：读模块内 scratch、写 x —— in-place 安全）──────
// block-per-output：blockIdx.x = i ∈ [0,n)。归约维 j ∈ [0,n)（三角/带内才有项）。
// trans：0 = N（M(i,j)=A(i,j)）；1 = T（M(i,j)=A(j,i)）。本地不支持 C（转发）。
// diag：0 = NON_UNIT；1 = UNIT（对角系数 1 不读存储）。
// packed：0 = band（tbmv）；1 = packed（tpmv）。
template <typename T>
__device__ __forceinline__ void MatvecPbTriBody(const T* a, T* x, int n, int k, int lda, int uplo,
                                                int trans, int diag, int packed) {
  const int i = static_cast<int>(blockIdx.x);
  if (i >= n) {
    return;
  }
  const int tid = threadIdx.x;
  const T* xin = reinterpret_cast<const T*>(g_matvec_pb_scratch);
  T acc = MatvecPbZero<T>();
  for (int j = tid; j < n; j += kMatvecPbBlockThreads) {
    // op(A)(i,j) 的存储元素 (aa,bb)：N → (i,j)；T → (j,i)。
    const int aa = (trans == 1) ? j : i;
    const int bb = (trans == 1) ? i : j;
    const int d = aa - bb;
    bool in;
    if (packed == 0) {
      // band：uplo=L → 0≤d≤k；uplo=U → -k≤d≤0。
      in = (uplo == 0) ? (d >= 0 && d <= k) : (d >= -k && d <= 0);
    } else {
      // packed：uplo=L → aa≥bb；uplo=U → aa≤bb。
      in = (uplo == 0) ? (d >= 0) : (d <= 0);
    }
    if (!in) {
      continue;
    }
    if (aa == bb && diag == 1) {
      // UNIT：对角系数 1（不读存储 —— NaN 对角探针 NAN_CNT=0）。
      acc = MatvecPbAdd<T>(acc, xin[j]);
      continue;
    }
    int slot;
    if (packed == 0) {
      // band：uplo=L → 行 = d；uplo=U → 行 = k+d；列 = bb。
      const int row = (uplo == 0) ? d : (k + d);
      slot = row + bb * lda;
    } else {
      // packed（LAPACK 0-based；脉冲探针 60/60）：L → aa + bb*(2n-bb-1)/2；U → bb*(bb+1)/2 + aa。
      slot = (uplo == 0) ? (aa + bb * (2 * n - bb - 1) / 2) : (bb * (bb + 1) / 2 + aa);
    }
    acc = MatvecPbAdd<T>(acc, MatvecPbMul<T>(a[slot], xin[j]));
  }
  // 归约 + 全量覆写（无标量；x 只写不读 —— 读的是 scratch）。
  if constexpr (std::is_same<T, cuComplex>::value) {
    __shared__ float scratch_re[kMatvecPbWarps];
    __shared__ float scratch_im[kMatvecPbWarps];
    const float total_re = MatvecPbReduceF(acc.x, scratch_re);
    const float total_im = MatvecPbReduceF(acc.y, scratch_im);
    if (tid == 0) {
      cuComplex total;
      total.x = total_re;
      total.y = total_im;
      x[i] = total;
    }
  } else if constexpr (std::is_same<T, cuDoubleComplex>::value) {
    __shared__ double scratch_re[kMatvecPbWarps];
    __shared__ double scratch_im[kMatvecPbWarps];
    const double total_re = MatvecPbReduceD(acc.x, scratch_re);
    const double total_im = MatvecPbReduceD(acc.y, scratch_im);
    if (tid == 0) {
      cuDoubleComplex total;
      total.x = total_re;
      total.y = total_im;
      x[i] = total;
    }
  } else if constexpr (std::is_same<T, float>::value) {
    __shared__ float scratch[kMatvecPbWarps];
    const float total = MatvecPbReduceF(acc, scratch);
    if (tid == 0) {
      x[i] = static_cast<T>(total);
    }
  } else {
    __shared__ double scratch[kMatvecPbWarps];
    const double total = MatvecPbReduceD(acc, scratch);
    if (tid == 0) {
      x[i] = static_cast<T>(total);
    }
  }
}

// ── tbmv/tpmv copy 阶段（x → scratch；grid-stride）──────────────────────────────
template <typename T>
__device__ __forceinline__ void MatvecPbCopyBody(const T* x, int n) {
  T* scratch = reinterpret_cast<T*>(g_matvec_pb_scratch);
  const int stride = gridDim.x * kMatvecPbBlockThreads;
  for (int idx = blockIdx.x * kMatvecPbBlockThreads + threadIdx.x; idx < n; idx += stride) {
    scratch[idx] = x[idx];
  }
}

// ── band 元素访问（sbmv/hbmv 共用；0-based；钉死布局）───────────────────────────
// 返回 true → *out = A(i,j)（带内存储或镜像）；false → 带外（不引用）。
// uplo=L：带内 0≤i-j≤k 行=d；镜像 -k≤i-j<0 → stored(j,i) 行=-d 列=i。
// uplo=U：带内 -k≤i-j≤0 行=k+d；镜像 0<i-j≤k → stored(j,i) 行=k-d 列=i。
template <typename T>
__device__ __forceinline__ bool MatvecPbBandGet(const T* a, int lda, int k, int uplo, int i, int j,
                                                 T* out) {
  const int d = i - j;
  if (uplo == 0) {
    if (d >= 0 && d <= k) {
      *out = a[d + j * lda];
      return true;
    }
    if (d < 0 && -d <= k) {
      *out = a[(-d) + i * lda];
      return true;
    }
    return false;
  }
  if (d >= -k && d <= 0) {
    *out = a[(k + d) + j * lda];
    return true;
  }
  if (d > 0 && d <= k) {
    *out = a[(k - d) + i * lda];
    return true;
  }
  return false;
}

// ── sbmv 主体（对称 band；对称无共轭）───────────────────────────────────────────
// 状态机（symv 风格）：acc 恒计算（alpha==0 也读 A/x）；
// epilogue = alpha*acc + (beta≠0 ? beta*y[i] : 0)。
template <typename T>
__device__ __forceinline__ void MatvecPbSbmvBody(const T* a, const T* x, T* y, int n, int k,
                                                 int lda, int uplo, T alpha, T beta) {
  const int i = static_cast<int>(blockIdx.x);
  if (i >= n) {
    return;
  }
  // 特例（SA-0122 beta 扫描钉死）：alpha==0 ∧ beta==1.0 → y = y0（纯拷贝，
  // **不读 A/x/y** —— 官方对此角的优化；y 已持有 y0，block-per-output 不写 y
  // 与官方观测一致）。其余组合恒读 A/x（symv 风格状态机）。
  if (MatvecPbIsZero<T>(alpha) && MatvecPbIsOne<T>(beta)) {
    return;
  }
  const int tid = threadIdx.x;
  const bool beta_nonzero = MatvecPbNonZero<T>(beta);
  T acc = MatvecPbZero<T>();
  for (int j = tid; j < n; j += kMatvecPbBlockThreads) {
    T v;
    if (MatvecPbBandGet<T>(a, lda, k, uplo, i, j, &v)) {
      acc = MatvecPbAdd<T>(acc, MatvecPbMul<T>(v, x[j]));
    }
  }
  if constexpr (std::is_same<T, float>::value) {
    __shared__ float scratch[kMatvecPbWarps];
    const float total = MatvecPbReduceF(acc, scratch);
    if (tid == 0) {
      T value = MatvecPbMul<T>(alpha, total);
      if (beta_nonzero) {
        value = MatvecPbAdd<T>(value, MatvecPbMul<T>(beta, y[i]));
      }
      y[i] = value;
    }
  } else {
    __shared__ double scratch[kMatvecPbWarps];
    const double total = MatvecPbReduceD(acc, scratch);
    if (tid == 0) {
      T value = MatvecPbMul<T>(alpha, total);
      if (beta_nonzero) {
        value = MatvecPbAdd<T>(value, MatvecPbMul<T>(beta, y[i]));
      }
      y[i] = value;
    }
  }
}

// ── hbmv 主体（Hermitian band；共轭镜像 + 对角虚部 0）───────────────────────────
// 状态机同 sbmv（symv 风格）。带内原样；镜像 = conj(stored)；对角虚部强制 0。
template <typename T>
__device__ __forceinline__ void MatvecPbHbmvBody(const T* a, const T* x, T* y, int n, int k,
                                                 int lda, int uplo, T alpha, T beta) {
  const int i = static_cast<int>(blockIdx.x);
  if (i >= n) {
    return;
  }
  // 特例（SA-0122 beta 扫描钉死，复数同规则）：alpha==0 ∧ beta==(1,0) → y = y0
  // （纯拷贝，不读 A/x/y）。
  if (MatvecPbIsZero<T>(alpha) && MatvecPbIsOne<T>(beta)) {
    return;
  }
  const int tid = threadIdx.x;
  const bool beta_nonzero = MatvecPbNonZero<T>(beta);
  T acc = MatvecPbZero<T>();
  for (int j = tid; j < n; j += kMatvecPbBlockThreads) {
    const int d = i - j;
    T v;
    bool have;
    if (i == j) {
      // 对角：必在带内（d=0）；虚部强制 0（探针钉死）。
      const int row = (uplo == 0) ? 0 : k;
      v = MatvecPbDiagReal<T>(a[row + j * lda]);
      have = true;
    } else if (uplo == 0) {
      if (d > 0 && d <= k) {
        v = a[d + j * lda];  // 带内（下带）。
        have = true;
      } else if (d < 0 && -d <= k) {
        v = MatvecPbConj<T>(a[(-d) + i * lda]);  // 镜像 = conj(stored(j,i))。
        have = true;
      } else {
        have = false;
      }
    } else {
      if (d < 0 && -d <= k) {
        v = a[(k + d) + j * lda];  // 带内（上带）。
        have = true;
      } else if (d > 0 && d <= k) {
        v = MatvecPbConj<T>(a[(k - d) + i * lda]);
        have = true;
      } else {
        have = false;
      }
    }
    if (have) {
      acc = MatvecPbAdd<T>(acc, MatvecPbMul<T>(v, x[j]));
    }
  }
  if constexpr (std::is_same<T, cuComplex>::value) {
    __shared__ float scratch_re[kMatvecPbWarps];
    __shared__ float scratch_im[kMatvecPbWarps];
    const float total_re = MatvecPbReduceF(acc.x, scratch_re);
    const float total_im = MatvecPbReduceF(acc.y, scratch_im);
    if (tid == 0) {
      cuComplex total;
      total.x = total_re;
      total.y = total_im;
      cuComplex value = MatvecPbMul<cuComplex>(alpha, total);
      if (beta_nonzero) {
        value = MatvecPbAdd<cuComplex>(value, MatvecPbMul<cuComplex>(beta, y[i]));
      }
      y[i] = value;
    }
  } else {
    __shared__ double scratch_re[kMatvecPbWarps];
    __shared__ double scratch_im[kMatvecPbWarps];
    const double total_re = MatvecPbReduceD(acc.x, scratch_re);
    const double total_im = MatvecPbReduceD(acc.y, scratch_im);
    if (tid == 0) {
      cuDoubleComplex total;
      total.x = total_re;
      total.y = total_im;
      cuDoubleComplex value = MatvecPbMul<cuDoubleComplex>(alpha, total);
      if (beta_nonzero) {
        value = MatvecPbAdd<cuDoubleComplex>(value, MatvecPbMul<cuDoubleComplex>(beta, y[i]));
      }
      y[i] = value;
    }
  }
}

// ── hemv 主体（Hermitian 满矩阵 lda≥n；共轭镜像 + 对角虚部 0）──────────────────
// 状态机同 sbmv。只读 uplo 三角；三角外 = conj(stored(j,i))。
template <typename T>
__device__ __forceinline__ void MatvecPbHemvBody(const T* a, const T* x, T* y, int n, int lda,
                                                 int uplo, T alpha, T beta) {
  const int i = static_cast<int>(blockIdx.x);
  if (i >= n) {
    return;
  }
  // 特例（SA-0122 beta 扫描钉死，复数同规则）：alpha==0 ∧ beta==(1,0) → y = y0
  // （纯拷贝，不读 A/x/y）。
  if (MatvecPbIsZero<T>(alpha) && MatvecPbIsOne<T>(beta)) {
    return;
  }
  const int tid = threadIdx.x;
  const bool beta_nonzero = MatvecPbNonZero<T>(beta);
  T acc = MatvecPbZero<T>();
  for (int j = tid; j < n; j += kMatvecPbBlockThreads) {
    const bool in_tri = (uplo == 0) ? (i >= j) : (i <= j);
    T v;
    if (in_tri) {
      v = (i == j) ? MatvecPbDiagReal<T>(a[i + j * lda]) : a[i + j * lda];
    } else {
      v = MatvecPbConj<T>(a[j + i * lda]);  // 三角外 = conj(stored(j,i))。
    }
    acc = MatvecPbAdd<T>(acc, MatvecPbMul<T>(v, x[j]));
  }
  if constexpr (std::is_same<T, cuComplex>::value) {
    __shared__ float scratch_re[kMatvecPbWarps];
    __shared__ float scratch_im[kMatvecPbWarps];
    const float total_re = MatvecPbReduceF(acc.x, scratch_re);
    const float total_im = MatvecPbReduceF(acc.y, scratch_im);
    if (tid == 0) {
      cuComplex total;
      total.x = total_re;
      total.y = total_im;
      cuComplex value = MatvecPbMul<cuComplex>(alpha, total);
      if (beta_nonzero) {
        value = MatvecPbAdd<cuComplex>(value, MatvecPbMul<cuComplex>(beta, y[i]));
      }
      y[i] = value;
    }
  } else {
    __shared__ double scratch_re[kMatvecPbWarps];
    __shared__ double scratch_im[kMatvecPbWarps];
    const double total_re = MatvecPbReduceD(acc.x, scratch_re);
    const double total_im = MatvecPbReduceD(acc.y, scratch_im);
    if (tid == 0) {
      cuDoubleComplex total;
      total.x = total_re;
      total.y = total_im;
      cuDoubleComplex value = MatvecPbMul<cuDoubleComplex>(alpha, total);
      if (beta_nonzero) {
        value = MatvecPbAdd<cuDoubleComplex>(value, MatvecPbMul<cuDoubleComplex>(beta, y[i]));
      }
      y[i] = value;
    }
  }
}

}  // namespace matvec_packed_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（18 个 = copy ×4 + tbmv ×4 + tpmv ×4 + sbmv ×2 + hbmv ×2 + hemv ×2）。
// grid：copy = ceil(n/256)（grid-stride）；其余 = n。block = 256。
// ════════════════════════════════════════════════════════════════════════════

// ── copy（2 形参：x, n）──
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_copy_f32(const float* x, int n) {
  opencuda::kernels::matvec_packed_detail::MatvecPbCopyBody<float>(x, n);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_copy_f64(const double* x, int n) {
  opencuda::kernels::matvec_packed_detail::MatvecPbCopyBody<double>(x, n);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_copy_c32(const cuComplex* x, int n) {
  opencuda::kernels::matvec_packed_detail::MatvecPbCopyBody<cuComplex>(x, n);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_copy_z64(const cuDoubleComplex* x, int n) {
  opencuda::kernels::matvec_packed_detail::MatvecPbCopyBody<cuDoubleComplex>(x, n);
}

// ── tbmv compute（8 形参：a, x, n, k, lda, uplo, trans, diag, packed=0）──
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_tbmv_f32(const float* a, float* x, int n, int k, int lda, int uplo, int trans,
                   int diag) {
  opencuda::kernels::matvec_packed_detail::MatvecPbTriBody<float>(a, x, n, k, lda, uplo, trans,
                                                                  diag, 0);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_tbmv_f64(const double* a, double* x, int n, int k, int lda, int uplo, int trans,
                   int diag) {
  opencuda::kernels::matvec_packed_detail::MatvecPbTriBody<double>(a, x, n, k, lda, uplo, trans,
                                                                   diag, 0);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_tbmv_c32(const cuComplex* a, cuComplex* x, int n, int k, int lda, int uplo, int trans,
                   int diag) {
  opencuda::kernels::matvec_packed_detail::MatvecPbTriBody<cuComplex>(a, x, n, k, lda, uplo, trans,
                                                                      diag, 0);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_tbmv_z64(const cuDoubleComplex* a, cuDoubleComplex* x, int n, int k, int lda, int uplo,
                   int trans, int diag) {
  opencuda::kernels::matvec_packed_detail::MatvecPbTriBody<cuDoubleComplex>(
      a, x, n, k, lda, uplo, trans, diag, 0);
}

// ── tpmv compute（8 形参：同上，packed=1）──
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_tpmv_f32(const float* a, float* x, int n, int uplo, int trans, int diag) {
  opencuda::kernels::matvec_packed_detail::MatvecPbTriBody<float>(a, x, n, 0, 0, uplo, trans, diag,
                                                                  1);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_tpmv_f64(const double* a, double* x, int n, int uplo, int trans, int diag) {
  opencuda::kernels::matvec_packed_detail::MatvecPbTriBody<double>(a, x, n, 0, 0, uplo, trans,
                                                                   diag, 1);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_tpmv_c32(const cuComplex* a, cuComplex* x, int n, int uplo, int trans, int diag) {
  opencuda::kernels::matvec_packed_detail::MatvecPbTriBody<cuComplex>(a, x, n, 0, 0, uplo, trans,
                                                                      diag, 1);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_tpmv_z64(const cuDoubleComplex* a, cuDoubleComplex* x, int n, int uplo, int trans,
                   int diag) {
  opencuda::kernels::matvec_packed_detail::MatvecPbTriBody<cuDoubleComplex>(
      a, x, n, 0, 0, uplo, trans, diag, 1);
}

// ── sbmv（9 形参：a, x, y, n, k, lda, uplo, alpha, beta）──
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_sbmv_f32(const float* a, const float* x, float* y, int n, int k, int lda, int uplo,
                   float alpha, float beta) {
  opencuda::kernels::matvec_packed_detail::MatvecPbSbmvBody<float>(a, x, y, n, k, lda, uplo, alpha,
                                                                   beta);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_sbmv_f64(const double* a, const double* x, double* y, int n, int k, int lda, int uplo,
                   double alpha, double beta) {
  opencuda::kernels::matvec_packed_detail::MatvecPbSbmvBody<double>(a, x, y, n, k, lda, uplo,
                                                                    alpha, beta);
}

// ── hbmv（9 形参：同上）──
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_hbmv_c32(const cuComplex* a, const cuComplex* x, cuComplex* y, int n, int k, int lda,
                   int uplo, cuComplex alpha, cuComplex beta) {
  opencuda::kernels::matvec_packed_detail::MatvecPbHbmvBody<cuComplex>(a, x, y, n, k, lda, uplo,
                                                                       alpha, beta);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_hbmv_z64(const cuDoubleComplex* a, const cuDoubleComplex* x, cuDoubleComplex* y, int n,
                   int k, int lda, int uplo, cuDoubleComplex alpha, cuDoubleComplex beta) {
  opencuda::kernels::matvec_packed_detail::MatvecPbHbmvBody<cuDoubleComplex>(a, x, y, n, k, lda,
                                                                             uplo, alpha, beta);
}

// ── hemv（8 形参：a, x, y, n, lda, uplo, alpha, beta —— 无 k）──
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_hemv_c32(const cuComplex* a, const cuComplex* x, cuComplex* y, int n, int lda, int uplo,
                   cuComplex alpha, cuComplex beta) {
  opencuda::kernels::matvec_packed_detail::MatvecPbHemvBody<cuComplex>(a, x, y, n, lda, uplo,
                                                                       alpha, beta);
}
extern "C" __global__ __launch_bounds__(256) void
matvec_pb_hemv_z64(const cuDoubleComplex* a, const cuDoubleComplex* x, cuDoubleComplex* y, int n,
                   int lda, int uplo, cuDoubleComplex alpha, cuDoubleComplex beta) {
  opencuda::kernels::matvec_packed_detail::MatvecPbHemvBody<cuDoubleComplex>(a, x, y, n, lda, uplo,
                                                                             alpha, beta);
}
