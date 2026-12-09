// OpenCuda · 自写内核 · 复数 GEMM（4m：C = alpha * op(A) * op(B) + beta * C）
//
// 任务：T-cublas-typed-gemm-family · SA-0115（层 ③：复数 C/Z 新内核）
//
// ── 这个文件里有什么 ─────────────────────────────────────────────────────────
//
// 4m（4-multiply 经典复数 GEMM）的两颗内核：
//   gemm_cgemm_fp32cplx —— cuComplex（float2）分量，fp32 累加（朴素）
//   gemm_zgemm_fp64cplx —— cuDoubleComplex（double2）分量，fp64 累加（朴素）
//
// 3m（3-multiply Karatsuba）的辅助内核（deinterleave / add / combine）在层 ③
// 的第二阶段加入（本文件先交付 4m —— 任务书分层授权：每层独立可交付）。
//
// ── 与 fp32/fp64 内核（gemm_kernel.cu / gemm_fp64_kernel.cu）的关系 ────────────
//
// 同构 tiling：分块 / 共享内存布局 / 转置与主序的下标公式 / alpha==0 与 beta==0
// 的 BLAS「不读」约定 / in-place「先读 C 再写 D」—— 全部同构。**差异 = 复数
// 乘加结构**：
//
//   每个输出元素 (i,j) 维护 acc_re / acc_im 两个累加器：
//     acc_re += ar*br - ai*bi      （(Ar+iAi)(Br+iBi) 的实部贡献）
//     acc_im += ar*bi + ai*br      （虚部贡献）
//
// ── 口径（任务书红线 A）：gemm = 容差 ─────────────────────────────────────────
//
//   **朴素累加（无 Kahan）**：2026-12-09/10 探针（probe_tol.cc）实测官方 Cgemm
//   对 fp64 参考的误差 ≤2.03e-5 相对（128³）—— 朴素 fp32 复数累加同量级；
//   本内核 vs 官方 的差异 ≤~4e-5 « 单测容差 rtol=1e-3（25× 裕量）。fp64 复数
//   （Z）误差 ≤9.9e-14 « rtol=1e-10。→ 朴素累加足够，省掉补偿寄存器。
//   跨运行自洽保留（同内核同输入 → 逐位）。
//
// ── tile 几何 ────────────────────────────────────────────────────────────────
//
//   block tile 64×64（TILE_M=TILE_N=64）· block 16×16 · thread tile 4×4 ·
//   TILE_K=8。每线程 4×4=16 个输出 × 2 累加器（re/im）：
//     C（fp32）：32 float 寄存器；Z（fp64）：32 double = 64 寄存器 —— 都宽裕。
//   共享内存：tile_a[8][64] + tile_b[8][64] 复数元素 = (8*64 + 8*64) * 8B = 8KB
//   （C）/ 16KB（Z）。
//
// ── alpha / beta 是**复数**（CUDA 13 cublas_api.h 实证 + 值级实证）──────────────
//
//   Cgemm_v2 / Zgemm_v2 的 alpha/beta 是 cuComplex* / cuDoubleComplex*（不是实数
//   float*/double*）。写回：D = alpha * acc + beta * C_old（复数标量乘）：
//     d_re = alpha_re*acc_re - alpha_im*acc_im + (beta_re*c_re - beta_im*c_im)
//     d_im = alpha_re*acc_im + alpha_im*acc_re + (beta_re*c_im + beta_im*c_re)
//   alpha==(0,0) → 不读 A/B（跳过累加）；beta==(0,0) → 不读 C。
//
// extern "C" 必须（PTX 里要是 C 名，cuModuleGetFunction 才找得到）。
// 注释风格：只用 // 行注释。

#include "gemm_launcher.h"  // 标志位枚举（kGemmFlag*）—— 与 fp32/fp64 内核共享
#include <cuComplex.h>      // cuComplex（=float2）/ cuDoubleComplex（=double2）

// ── 分块参数 ─────────────────────────────────────────────────────────────────
#define OPENCUDA_GEMM_CPLX_TILE_M 64
#define OPENCUDA_GEMM_CPLX_TILE_N 64
#define OPENCUDA_GEMM_CPLX_TILE_K 8
#define OPENCUDA_GEMM_CPLX_BLOCK_X 16
#define OPENCUDA_GEMM_CPLX_BLOCK_Y 16
#define OPENCUDA_GEMM_CPLX_THREAD_M 4
#define OPENCUDA_GEMM_CPLX_THREAD_N 4

// ════════════════════════════════════════════════════════════════════════════
// gemm_cgemm_fp32cplx —— C 族 4m（cuComplex 分量，fp32 朴素累加）
// ════════════════════════════════════════════════════════════════════════════
extern "C" __global__ __launch_bounds__(OPENCUDA_GEMM_CPLX_BLOCK_X *
                                        OPENCUDA_GEMM_CPLX_BLOCK_Y) void gemm_cgemm_fp32cplx(
    const cuComplex* a_ptr,
    const cuComplex* b_ptr,
    const cuComplex* c_ptr,
    cuComplex* d_ptr,
    int m,
    int n,
    int k,
    int lda,
    int ldb,
    int ldc,
    int ldd,
    int flags,
    cuComplex alpha,
    cuComplex beta) {
  __shared__ cuComplex tile_a[OPENCUDA_GEMM_CPLX_TILE_K][OPENCUDA_GEMM_CPLX_TILE_M];
  __shared__ cuComplex tile_b[OPENCUDA_GEMM_CPLX_TILE_K][OPENCUDA_GEMM_CPLX_TILE_N];

  const bool trans_a = (flags & opencuda::kernels::kGemmFlagTransA) != 0;
  const bool trans_b = (flags & opencuda::kernels::kGemmFlagTransB) != 0;
  const bool row_a = (flags & opencuda::kernels::kGemmFlagRowMajorA) != 0;
  const bool row_b = (flags & opencuda::kernels::kGemmFlagRowMajorB) != 0;
  const bool row_c = (flags & opencuda::kernels::kGemmFlagRowMajorC) != 0;
  const bool row_d = (flags & opencuda::kernels::kGemmFlagRowMajorD) != 0;

  const int m_begin = blockIdx.y * OPENCUDA_GEMM_CPLX_TILE_M;
  const int n_begin = blockIdx.x * OPENCUDA_GEMM_CPLX_TILE_N;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * OPENCUDA_GEMM_CPLX_BLOCK_X + tx;

  // 累加器（实部 / 虚部；朴素 fp32）。
  float acc_re[OPENCUDA_GEMM_CPLX_THREAD_M][OPENCUDA_GEMM_CPLX_THREAD_N];
  float acc_im[OPENCUDA_GEMM_CPLX_THREAD_M][OPENCUDA_GEMM_CPLX_THREAD_N];
#pragma unroll
  for (int i = 0; i < OPENCUDA_GEMM_CPLX_THREAD_M; ++i) {
#pragma unroll
    for (int j = 0; j < OPENCUDA_GEMM_CPLX_THREAD_N; ++j) {
      acc_re[i][j] = 0.0f;
      acc_im[i][j] = 0.0f;
    }
  }

  const bool a_p_inner = (row_a != trans_a);
  const bool b_j_inner = (row_b != trans_b);

  // alpha == (0,0) → 不读 A/B（BLAS 约定）。
  const bool alpha_nonzero = (alpha.x != 0.0f || alpha.y != 0.0f);
  if (alpha_nonzero) {
    for (int k_begin = 0; k_begin < k; k_begin += OPENCUDA_GEMM_CPLX_TILE_K) {
      // ── 装载 A 块（opA 逻辑块）───────────────────────────────────────────
#pragma unroll
      for (int t = 0; t < (OPENCUDA_GEMM_CPLX_TILE_M * OPENCUDA_GEMM_CPLX_TILE_K) /
                              (OPENCUDA_GEMM_CPLX_BLOCK_X *
                               OPENCUDA_GEMM_CPLX_BLOCK_Y);
           ++t) {
        const int linear = tid + t * (OPENCUDA_GEMM_CPLX_BLOCK_X *
                                      OPENCUDA_GEMM_CPLX_BLOCK_Y);
        int i = 0;
        int p = 0;
        if (a_p_inner) {
          i = linear / OPENCUDA_GEMM_CPLX_TILE_K;
          p = linear % OPENCUDA_GEMM_CPLX_TILE_K;
        } else {
          p = linear / OPENCUDA_GEMM_CPLX_TILE_M;
          i = linear % OPENCUDA_GEMM_CPLX_TILE_M;
        }
        const int gi = m_begin + i;
        const int gk = k_begin + p;
        cuComplex value;
        value.x = 0.0f;
        value.y = 0.0f;
        if (gi < m && gk < k) {
          const int rs = trans_a ? gk : gi;
          const int cs = trans_a ? gi : gk;
          const int index = row_a ? (rs * lda + cs) : (cs * lda + rs);
          value = a_ptr[index];
        }
        tile_a[p][i] = value;
      }
      // ── 装载 B 块 ────────────────────────────────────────────────────────
#pragma unroll
      for (int t = 0; t < (OPENCUDA_GEMM_CPLX_TILE_K * OPENCUDA_GEMM_CPLX_TILE_N) /
                              (OPENCUDA_GEMM_CPLX_BLOCK_X *
                               OPENCUDA_GEMM_CPLX_BLOCK_Y);
           ++t) {
        const int linear = tid + t * (OPENCUDA_GEMM_CPLX_BLOCK_X *
                                      OPENCUDA_GEMM_CPLX_BLOCK_Y);
        int p = 0;
        int j = 0;
        if (b_j_inner) {
          j = linear % OPENCUDA_GEMM_CPLX_TILE_N;
          p = linear / OPENCUDA_GEMM_CPLX_TILE_N;
        } else {
          p = linear % OPENCUDA_GEMM_CPLX_TILE_K;
          j = linear / OPENCUDA_GEMM_CPLX_TILE_K;
        }
        const int gk = k_begin + p;
        const int gj = n_begin + j;
        cuComplex value;
        value.x = 0.0f;
        value.y = 0.0f;
        if (gk < k && gj < n) {
          const int rs = trans_b ? gj : gk;
          const int cs = trans_b ? gk : gj;
          const int index = row_b ? (rs * ldb + cs) : (cs * ldb + rs);
          value = b_ptr[index];
        }
        tile_b[p][j] = value;
      }

      __syncthreads();

      // ── 复数内积累加（朴素 fp32）─────────────────────────────────────────
#pragma unroll
      for (int p = 0; p < OPENCUDA_GEMM_CPLX_TILE_K; ++p) {
        cuComplex a_reg[OPENCUDA_GEMM_CPLX_THREAD_M];
        cuComplex b_reg[OPENCUDA_GEMM_CPLX_THREAD_N];
#pragma unroll
        for (int i = 0; i < OPENCUDA_GEMM_CPLX_THREAD_M; ++i) {
          a_reg[i] = tile_a[p][ty * OPENCUDA_GEMM_CPLX_THREAD_M + i];
        }
#pragma unroll
        for (int j = 0; j < OPENCUDA_GEMM_CPLX_THREAD_N; ++j) {
          b_reg[j] = tile_b[p][tx * OPENCUDA_GEMM_CPLX_THREAD_N + j];
        }
#pragma unroll
        for (int i = 0; i < OPENCUDA_GEMM_CPLX_THREAD_M; ++i) {
          const float ar = a_reg[i].x;
          const float ai = a_reg[i].y;
#pragma unroll
          for (int j = 0; j < OPENCUDA_GEMM_CPLX_THREAD_N; ++j) {
            const float br = b_reg[j].x;
            const float bi = b_reg[j].y;
            acc_re[i][j] += ar * br - ai * bi;
            acc_im[i][j] += ar * bi + ai * br;
          }
        }
      }

      __syncthreads();
    }
  }

  // ── 写回 D（先读 C 再写 D；beta==(0,0) → 不读 C）────────────────────────────
  const bool beta_nonzero = (beta.x != 0.0f || beta.y != 0.0f);
  const int gi_base = m_begin + ty * OPENCUDA_GEMM_CPLX_THREAD_M;
  const int gj_base = n_begin + tx * OPENCUDA_GEMM_CPLX_THREAD_N;
#pragma unroll
  for (int i = 0; i < OPENCUDA_GEMM_CPLX_THREAD_M; ++i) {
    const int gi = gi_base + i;
    if (gi >= m) continue;
#pragma unroll
    for (int j = 0; j < OPENCUDA_GEMM_CPLX_THREAD_N; ++j) {
      const int gj = gj_base + j;
      if (gj >= n) continue;
      float c_re = 0.0f, c_im = 0.0f;
      if (beta_nonzero) {
        const int c_index = row_c ? (gi * ldc + gj) : (gj * ldc + gi);
        c_re = c_ptr[c_index].x;
        c_im = c_ptr[c_index].y;
      }
      // D = alpha * acc + beta * C_old（复数标量乘）。
      cuComplex value;
      value.x = alpha.x * acc_re[i][j] - alpha.y * acc_im[i][j];
      value.y = alpha.x * acc_im[i][j] + alpha.y * acc_re[i][j];
      if (beta_nonzero) {
        value.x += beta.x * c_re - beta.y * c_im;
        value.y += beta.x * c_im + beta.y * c_re;
      }
      const int d_index = row_d ? (gi * ldd + gj) : (gj * ldd + gi);
      d_ptr[d_index] = value;
    }
  }
}

// ════════════════════════════════════════════════════════════════════════════
// gemm_zgemm_fp64cplx —— Z 族 4m（cuDoubleComplex 分量，fp64 朴素累加）
// ════════════════════════════════════════════════════════════════════════════
extern "C" __global__ __launch_bounds__(OPENCUDA_GEMM_CPLX_BLOCK_X *
                                        OPENCUDA_GEMM_CPLX_BLOCK_Y) void gemm_zgemm_fp64cplx(
    const cuDoubleComplex* a_ptr,
    const cuDoubleComplex* b_ptr,
    const cuDoubleComplex* c_ptr,
    cuDoubleComplex* d_ptr,
    int m,
    int n,
    int k,
    int lda,
    int ldb,
    int ldc,
    int ldd,
    int flags,
    cuDoubleComplex alpha,
    cuDoubleComplex beta) {
  __shared__ cuDoubleComplex tile_a[OPENCUDA_GEMM_CPLX_TILE_K][OPENCUDA_GEMM_CPLX_TILE_M];
  __shared__ cuDoubleComplex tile_b[OPENCUDA_GEMM_CPLX_TILE_K][OPENCUDA_GEMM_CPLX_TILE_N];

  const bool trans_a = (flags & opencuda::kernels::kGemmFlagTransA) != 0;
  const bool trans_b = (flags & opencuda::kernels::kGemmFlagTransB) != 0;
  const bool row_a = (flags & opencuda::kernels::kGemmFlagRowMajorA) != 0;
  const bool row_b = (flags & opencuda::kernels::kGemmFlagRowMajorB) != 0;
  const bool row_c = (flags & opencuda::kernels::kGemmFlagRowMajorC) != 0;
  const bool row_d = (flags & opencuda::kernels::kGemmFlagRowMajorD) != 0;

  const int m_begin = blockIdx.y * OPENCUDA_GEMM_CPLX_TILE_M;
  const int n_begin = blockIdx.x * OPENCUDA_GEMM_CPLX_TILE_N;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * OPENCUDA_GEMM_CPLX_BLOCK_X + tx;

  double acc_re[OPENCUDA_GEMM_CPLX_THREAD_M][OPENCUDA_GEMM_CPLX_THREAD_N];
  double acc_im[OPENCUDA_GEMM_CPLX_THREAD_M][OPENCUDA_GEMM_CPLX_THREAD_N];
#pragma unroll
  for (int i = 0; i < OPENCUDA_GEMM_CPLX_THREAD_M; ++i) {
#pragma unroll
    for (int j = 0; j < OPENCUDA_GEMM_CPLX_THREAD_N; ++j) {
      acc_re[i][j] = 0.0;
      acc_im[i][j] = 0.0;
    }
  }

  const bool a_p_inner = (row_a != trans_a);
  const bool b_j_inner = (row_b != trans_b);

  const bool alpha_nonzero = (alpha.x != 0.0 || alpha.y != 0.0);
  if (alpha_nonzero) {
    for (int k_begin = 0; k_begin < k; k_begin += OPENCUDA_GEMM_CPLX_TILE_K) {
#pragma unroll
      for (int t = 0; t < (OPENCUDA_GEMM_CPLX_TILE_M * OPENCUDA_GEMM_CPLX_TILE_K) /
                              (OPENCUDA_GEMM_CPLX_BLOCK_X *
                               OPENCUDA_GEMM_CPLX_BLOCK_Y);
           ++t) {
        const int linear = tid + t * (OPENCUDA_GEMM_CPLX_BLOCK_X *
                                      OPENCUDA_GEMM_CPLX_BLOCK_Y);
        int i = 0;
        int p = 0;
        if (a_p_inner) {
          i = linear / OPENCUDA_GEMM_CPLX_TILE_K;
          p = linear % OPENCUDA_GEMM_CPLX_TILE_K;
        } else {
          p = linear / OPENCUDA_GEMM_CPLX_TILE_M;
          i = linear % OPENCUDA_GEMM_CPLX_TILE_M;
        }
        const int gi = m_begin + i;
        const int gk = k_begin + p;
        cuDoubleComplex value;
        value.x = 0.0;
        value.y = 0.0;
        if (gi < m && gk < k) {
          const int rs = trans_a ? gk : gi;
          const int cs = trans_a ? gi : gk;
          const int index = row_a ? (rs * lda + cs) : (cs * lda + rs);
          value = a_ptr[index];
        }
        tile_a[p][i] = value;
      }
#pragma unroll
      for (int t = 0; t < (OPENCUDA_GEMM_CPLX_TILE_K * OPENCUDA_GEMM_CPLX_TILE_N) /
                              (OPENCUDA_GEMM_CPLX_BLOCK_X *
                               OPENCUDA_GEMM_CPLX_BLOCK_Y);
           ++t) {
        const int linear = tid + t * (OPENCUDA_GEMM_CPLX_BLOCK_X *
                                      OPENCUDA_GEMM_CPLX_BLOCK_Y);
        int p = 0;
        int j = 0;
        if (b_j_inner) {
          j = linear % OPENCUDA_GEMM_CPLX_TILE_N;
          p = linear / OPENCUDA_GEMM_CPLX_TILE_N;
        } else {
          p = linear % OPENCUDA_GEMM_CPLX_TILE_K;
          j = linear / OPENCUDA_GEMM_CPLX_TILE_K;
        }
        const int gk = k_begin + p;
        const int gj = n_begin + j;
        cuDoubleComplex value;
        value.x = 0.0;
        value.y = 0.0;
        if (gk < k && gj < n) {
          const int rs = trans_b ? gj : gk;
          const int cs = trans_b ? gk : gj;
          const int index = row_b ? (rs * ldb + cs) : (cs * ldb + rs);
          value = b_ptr[index];
        }
        tile_b[p][j] = value;
      }

      __syncthreads();

#pragma unroll
      for (int p = 0; p < OPENCUDA_GEMM_CPLX_TILE_K; ++p) {
        cuDoubleComplex a_reg[OPENCUDA_GEMM_CPLX_THREAD_M];
        cuDoubleComplex b_reg[OPENCUDA_GEMM_CPLX_THREAD_N];
#pragma unroll
        for (int i = 0; i < OPENCUDA_GEMM_CPLX_THREAD_M; ++i) {
          a_reg[i] = tile_a[p][ty * OPENCUDA_GEMM_CPLX_THREAD_M + i];
        }
#pragma unroll
        for (int j = 0; j < OPENCUDA_GEMM_CPLX_THREAD_N; ++j) {
          b_reg[j] = tile_b[p][tx * OPENCUDA_GEMM_CPLX_THREAD_N + j];
        }
#pragma unroll
        for (int i = 0; i < OPENCUDA_GEMM_CPLX_THREAD_M; ++i) {
          const double ar = a_reg[i].x;
          const double ai = a_reg[i].y;
#pragma unroll
          for (int j = 0; j < OPENCUDA_GEMM_CPLX_THREAD_N; ++j) {
            const double br = b_reg[j].x;
            const double bi = b_reg[j].y;
            acc_re[i][j] += ar * br - ai * bi;
            acc_im[i][j] += ar * bi + ai * br;
          }
        }
      }

      __syncthreads();
    }
  }

  const bool beta_nonzero = (beta.x != 0.0 || beta.y != 0.0);
  const int gi_base = m_begin + ty * OPENCUDA_GEMM_CPLX_THREAD_M;
  const int gj_base = n_begin + tx * OPENCUDA_GEMM_CPLX_THREAD_N;
#pragma unroll
  for (int i = 0; i < OPENCUDA_GEMM_CPLX_THREAD_M; ++i) {
    const int gi = gi_base + i;
    if (gi >= m) continue;
#pragma unroll
    for (int j = 0; j < OPENCUDA_GEMM_CPLX_THREAD_N; ++j) {
      const int gj = gj_base + j;
      if (gj >= n) continue;
      double c_re = 0.0, c_im = 0.0;
      if (beta_nonzero) {
        const int c_index = row_c ? (gi * ldc + gj) : (gj * ldc + gi);
        c_re = c_ptr[c_index].x;
        c_im = c_ptr[c_index].y;
      }
      cuDoubleComplex value;
      value.x = alpha.x * acc_re[i][j] - alpha.y * acc_im[i][j];
      value.y = alpha.x * acc_im[i][j] + alpha.y * acc_re[i][j];
      if (beta_nonzero) {
        value.x += beta.x * c_re - beta.y * c_im;
        value.y += beta.x * c_im + beta.y * c_re;
      }
      const int d_index = row_d ? (gi * ldd + gj) : (gj * ldd + gi);
      d_ptr[d_index] = value;
    }
  }
}