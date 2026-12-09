// OpenCuda · 自写内核 · fp64 GEMM（D = alpha * op(A) * op(B) + beta * C）
//
// 任务：T-cublas-typed-gemm-family · SA-0115（层 ②：fp64 Dgemm 新内核）
//
// ── 与 gemm_kernel.cu（fp32）的关系 ──────────────────────────────────────────
//
// **同构 tiling 的 double 实例化**（任务书 §一 红线 A 的原话）：分块参数
// （128×128 tile / 16×16 block / 8×8 per thread）、共享内存布局、转置/主序的
// 下标公式、alpha==0/beta==0 的 BLAS「不读」约定、in-place 的「先读 C 再写 D」
// 顺序 —— 全部与 fp32 内核逐字同构。**唯一差异 = 累加不用 Kahan 补偿**：
//
//   fp32 内核用 Kahan 是因为朴素 fp32 累加在「k 大 + 部分和超出 fp32 精确表示
//   范围」时会打爆容差（gemm_kernel.cu 文件头：m=4096,n=1,k=4096 偏 227 ulp，
//   超差 14 倍）。fp64 的 eps 小 2^29 倍 —— 同样 227 ulp 量级在 fp64 里是
//   ~2.5e-14 相对误差，比任何合理的 fp64 容差低 4 个数量级。2026-12-09/10 探针
//   （~/sa0115/probe/probe_tol.cc）实测官方 Dgemm 对 fp64 参考的误差 ≤1.4e-12
//   相对（128³ / k=1024），本内核朴素累加同量级 → 容差 rtol=1e-10 有 >70× 裕量。
//   → 朴素累加（FFMA），省掉补偿寄存器（8×8 tile 的 Kahan 需要 256 个 fp64
//     寄存器 → 必然溢出到 local memory；朴素只需 128 个）。
//
// ── 口径（任务书红线 A）──────────────────────────────────────────────────────
//
//   gemm = **容差**（先例 SA-0095）：matmul 累加序天然实现相关 → 本内核与官方
//   不追求逐位（官方 fp64 GEMM 内部用分块/split-K，累加序不可净室复刻）；
//   跨运行自洽保留（同输入同内核 → 逐位一致，单测断言）。
//
// ── 下标公式（与 gemm_kernel.cu / gemm_reference.h 逐字一致）──────────────────
//
//   opA(i, p)   i<m, p<k
//     ROW major:  trans_a ? A[p*lda + i] : A[i*lda + p]
//     COL major:  trans_a ? A[i*lda + p] : A[p*lda + i]
//   opB(p, j)   p<k, j<n
//     ROW major:  trans_b ? B[j*ldb + p] : B[p*ldb + j]
//     COL major:  trans_b ? B[p*ldb + j] : B[j*ldb + p]
//   D(i, j)     i<m, j<n
//     ROW major:  D[i*ldd + j] ；COL major: D[j*ldd + i]
//
// ── 三条必须守住的规矩（与 fp32 内核相同）─────────────────────────────────────
//
//   1. C 与 D 可以是同一个指针（in-place）→ 先读 C 再写 D，不依赖 beta 是否为 0；
//   2. 不用 __restrict__（C/D 可能别名）；
//   3. 不用 tensor core（官方 Dgemm 走 fp64 FFMA；TF32/低精度与 fp64 容差无关）。
//
// extern "C" 是**必须**的：否则 PTX 里是 mangled 名，cuModuleGetFunction 按 C 名
// 找不到（PM 实测的坑）。
//
// 注释风格：只用 // 行注释（gen_forwarders.py 的块注释误判坑 —— 本文件虽不在
// src/libcudart/ 扫描范围，但保持全仓一致纪律）。

#include "gemm_launcher.h"  // 只取标志位枚举（kGemmFlag*）—— 与 fp32 内核共享同一定义

// ── 分块参数（与 gemm_kernel.cu 逐字一致）─────────────────────────────────────
#define OPENCUDA_GEMM_FP64_TILE_M 128
#define OPENCUDA_GEMM_FP64_TILE_N 128
#define OPENCUDA_GEMM_FP64_TILE_K 8
#define OPENCUDA_GEMM_FP64_BLOCK_X 16
#define OPENCUDA_GEMM_FP64_BLOCK_Y 16
#define OPENCUDA_GEMM_FP64_THREAD_M 8
#define OPENCUDA_GEMM_FP64_THREAD_N 8

// 共享内存：tile_a[TILE_K][TILE_M] + tile_b[TILE_K][TILE_N]（转置存放，内积时
// 连续无 bank conflict）。总量 = (8*128 + 8*128) * 8 B = 16 KB。
extern "C" __global__ __launch_bounds__(OPENCUDA_GEMM_FP64_BLOCK_X *
                                        OPENCUDA_GEMM_FP64_BLOCK_Y) void gemm_dgemm_fp64(
    const double* a_ptr,
    const double* b_ptr,
    const double* c_ptr,
    double* d_ptr,
    int m,
    int n,
    int k,
    int lda,
    int ldb,
    int ldc,
    int ldd,
    int flags,
    double alpha,
    double beta) {
  __shared__ double tile_a[OPENCUDA_GEMM_FP64_TILE_K][OPENCUDA_GEMM_FP64_TILE_M];
  __shared__ double tile_b[OPENCUDA_GEMM_FP64_TILE_K][OPENCUDA_GEMM_FP64_TILE_N];

  const bool trans_a = (flags & opencuda::kernels::kGemmFlagTransA) != 0;
  const bool trans_b = (flags & opencuda::kernels::kGemmFlagTransB) != 0;
  const bool row_a = (flags & opencuda::kernels::kGemmFlagRowMajorA) != 0;
  const bool row_b = (flags & opencuda::kernels::kGemmFlagRowMajorB) != 0;
  const bool row_c = (flags & opencuda::kernels::kGemmFlagRowMajorC) != 0;
  const bool row_d = (flags & opencuda::kernels::kGemmFlagRowMajorD) != 0;

  const int m_begin = blockIdx.y * OPENCUDA_GEMM_FP64_TILE_M;
  const int n_begin = blockIdx.x * OPENCUDA_GEMM_FP64_TILE_N;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * OPENCUDA_GEMM_FP64_BLOCK_X + tx;

  // 累加器（朴素 fp64 —— 见文件头「唯一差异」一节）。
  double acc[OPENCUDA_GEMM_FP64_THREAD_M][OPENCUDA_GEMM_FP64_THREAD_N];
#pragma unroll
  for (int i = 0; i < OPENCUDA_GEMM_FP64_THREAD_M; ++i) {
#pragma unroll
    for (int j = 0; j < OPENCUDA_GEMM_FP64_THREAD_N; ++j) {
      acc[i][j] = 0.0;
    }
  }

  // 「连续的那个下标」：p 连续当且仅当 (row_major != trans)（与 fp32 内核同）。
  const bool a_p_inner = (row_a != trans_a);
  const bool b_j_inner = (row_b != trans_b);

  // alpha == 0 → 不读 A/B（BLAS 约定）。alpha 是内核参数 → 全网格一致 → 无发散。
  if (alpha != 0.0) {
    for (int k_begin = 0; k_begin < k; k_begin += OPENCUDA_GEMM_FP64_TILE_K) {
      // ── 装载 A 的一个 TILE_M × TILE_K 块（opA 的逻辑块）──────────────────
#pragma unroll
      for (int t = 0; t < (OPENCUDA_GEMM_FP64_TILE_M * OPENCUDA_GEMM_FP64_TILE_K) /
                              (OPENCUDA_GEMM_FP64_BLOCK_X *
                               OPENCUDA_GEMM_FP64_BLOCK_Y);
           ++t) {
        const int linear = tid + t * (OPENCUDA_GEMM_FP64_BLOCK_X *
                                      OPENCUDA_GEMM_FP64_BLOCK_Y);
        int i = 0;
        int p = 0;
        if (a_p_inner) {
          i = linear / OPENCUDA_GEMM_FP64_TILE_K;
          p = linear % OPENCUDA_GEMM_FP64_TILE_K;
        } else {
          p = linear / OPENCUDA_GEMM_FP64_TILE_M;
          i = linear % OPENCUDA_GEMM_FP64_TILE_M;
        }
        const int gi = m_begin + i;
        const int gk = k_begin + p;
        double value = 0.0;
        if (gi < m && gk < k) {
          const int rs = trans_a ? gk : gi;  // 存储矩阵的行
          const int cs = trans_a ? gi : gk;  // 存储矩阵的列
          const int index = row_a ? (rs * lda + cs) : (cs * lda + rs);
          value = a_ptr[index];
        }
        tile_a[p][i] = value;
      }

      // ── 装载 B 的一个 TILE_K × TILE_N 块（opB 的逻辑块）──────────────────
#pragma unroll
      for (int t = 0; t < (OPENCUDA_GEMM_FP64_TILE_K * OPENCUDA_GEMM_FP64_TILE_N) /
                              (OPENCUDA_GEMM_FP64_BLOCK_X *
                               OPENCUDA_GEMM_FP64_BLOCK_Y);
           ++t) {
        const int linear = tid + t * (OPENCUDA_GEMM_FP64_BLOCK_X *
                                      OPENCUDA_GEMM_FP64_BLOCK_Y);
        int p = 0;
        int j = 0;
        if (b_j_inner) {
          j = linear % OPENCUDA_GEMM_FP64_TILE_N;
          p = linear / OPENCUDA_GEMM_FP64_TILE_N;
        } else {
          p = linear % OPENCUDA_GEMM_FP64_TILE_K;
          j = linear / OPENCUDA_GEMM_FP64_TILE_K;
        }
        const int gk = k_begin + p;
        const int gj = n_begin + j;
        double value = 0.0;
        if (gk < k && gj < n) {
          const int rs = trans_b ? gj : gk;  // 存储矩阵的行
          const int cs = trans_b ? gk : gj;  // 存储矩阵的列
          const int index = row_b ? (rs * ldb + cs) : (cs * ldb + rs);
          value = b_ptr[index];
        }
        tile_b[p][j] = value;
      }

      __syncthreads();

      // ── 内积累加（朴素 fp64 FFMA；K 维严格递增，与 fp32 内核同序）─────────
#pragma unroll
      for (int p = 0; p < OPENCUDA_GEMM_FP64_TILE_K; ++p) {
        double a_reg[OPENCUDA_GEMM_FP64_THREAD_M];
        double b_reg[OPENCUDA_GEMM_FP64_THREAD_N];
#pragma unroll
        for (int i = 0; i < OPENCUDA_GEMM_FP64_THREAD_M; ++i) {
          a_reg[i] = tile_a[p][ty * OPENCUDA_GEMM_FP64_THREAD_M + i];
        }
#pragma unroll
        for (int j = 0; j < OPENCUDA_GEMM_FP64_THREAD_N; ++j) {
          b_reg[j] = tile_b[p][tx * OPENCUDA_GEMM_FP64_THREAD_N + j];
        }
#pragma unroll
        for (int i = 0; i < OPENCUDA_GEMM_FP64_THREAD_M; ++i) {
#pragma unroll
          for (int j = 0; j < OPENCUDA_GEMM_FP64_THREAD_N; ++j) {
            acc[i][j] += a_reg[i] * b_reg[j];
          }
        }
      }

      __syncthreads();
    }
  }

  // ── 写回 D ────────────────────────────────────────────────────────────────
  //
  // ⚠ 顺序必须是「先读 C，再写 D」—— C 与 D 可以是同一个指针（in-place）。
  // ⚠ beta == 0 → **不读 C**（官方也不读；C 里可能是 NaN/Inf）。
  const int gi_base = m_begin + ty * OPENCUDA_GEMM_FP64_THREAD_M;
  const int gj_base = n_begin + tx * OPENCUDA_GEMM_FP64_THREAD_N;
#pragma unroll
  for (int i = 0; i < OPENCUDA_GEMM_FP64_THREAD_M; ++i) {
    const int gi = gi_base + i;
    if (gi >= m) {
      continue;
    }
#pragma unroll
    for (int j = 0; j < OPENCUDA_GEMM_FP64_THREAD_N; ++j) {
      const int gj = gj_base + j;
      if (gj >= n) {
        continue;
      }
      // 先读 C（beta != 0 时）。
      double c_value = 0.0;
      if (beta != 0.0) {
        const int c_index = row_c ? (gi * ldc + gj) : (gj * ldc + gi);
        c_value = c_ptr[c_index];
      }
      // alpha * op(A) * op(B) + beta * C
      double value = acc[i][j] * alpha;
      if (beta != 0.0) {
        value += beta * c_value;
      }
      // 再写 D。
      const int d_index = row_d ? (gi * ldd + gj) : (gj * ldd + gi);
      d_ptr[d_index] = value;
    }
  }
}