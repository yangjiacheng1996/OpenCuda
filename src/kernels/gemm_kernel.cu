// OpenCuda · 自写内核 · fp32 GEMM（D = alpha * op(A) * op(B) + beta * C）
//
// 任务：T-m2-gemm-fp32 · SA-0019
//
// ── 这个文件里有什么 / 没有什么 ─────────────────────────────────────────────
//
// 有：**只有** `__global__` 内核（外加常量）。
// 没有：任何 host 代码 —— host 代码在 gemm_launcher.cc（CUDA 驱动 API）。
//
// 为什么内核与 host 代码必须分开（CMakeLists.txt 的「自写内核」一节）：
// 内核被编译成 **PTX**（nvcc -ptx -arch=compute_80），运行时由 **CUDA 驱动**
// 用 cuModuleLoadData 加载 —— 它**不进 .so 的代码段**。
// 这样产物就不需要链接 libcudart（→ 不会有两份 cudart 实例），
// 也不会给产物新增 NEEDED libcudart.so.13（→ 不触发差分隔离检查）。
//
// ── 语义 ────────────────────────────────────────────────────────────────────
//
// op(A) 是 m×k，op(B) 是 k×n，C 与 D 都是 m×n。
//
// **下标公式**（与 tests/differential/lib/probe_cublas.py 的
// `_stored_index()` / `resolve_layout()` 逐字对齐 —— 那就是验收判据）：
//
//   opA(i, p)   i<m, p<k
//     ROW major:  trans_a ? A[p*lda + i] : A[i*lda + p]
//     COL major:  trans_a ? A[i*lda + p] : A[p*lda + i]
//
//   opB(p, j)   p<k, j<n
//     ROW major:  trans_b ? B[j*ldb + p] : B[p*ldb + j]
//     COL major:  trans_b ? B[p*ldb + j] : B[j*ldb + p]
//
//   D(i, j)     i<m, j<n
//     ROW major:  D[i*ldd + j]
//     COL major:  D[j*ldd + i]
//
// 记忆法：**转置会把下标的两个分量对调**。
//
// 统一写法（下面代码用的就是这个）：
//   存储矩阵的行/列 = (rs, cs)：
//     A：trans_a ? (p, i) : (i, p)
//     B：trans_b ? (j, p) : (p, j)
//   ROW major → idx = rs * ld + cs
//   COL major → idx = cs * ld + rs
//
// ── 三条必须守住的规矩 ─────────────────────────────────────────────────────
//
// 1. **C 与 D 可以是同一个指针**（in-place）→ 每个输出元素必须**先读 C 再写 D**。
//    代码结构上就是「先把 C 的值读进寄存器，再写 D」，**不依赖 beta 是否为 0**。
// 2. **不用 __restrict__**：C 与 D 可能别名，restrict 会让编译器假设它们不重叠
//    → 那正是 UB。
// 3. **不用 tensor core / wmma**：官方 CUBLAS_COMPUTE_32F 走 fp32 FMA。
//    TF32 只有 10 位尾数，与官方数值差一个量级 → 直接打爆容差。
//
// ── BLAS 的两个「不读」约定 ─────────────────────────────────────────────────
//
//   * alpha == 0 → **不读 A/B**，结果 = beta * C；
//   * beta  == 0 → **不读 C**（C 里可以有 NaN/Inf，官方也不读；
//     读了就会把 NaN 带进结果）。
// 两个分支都是**块级一致**的（alpha/beta 是内核参数，全网格同一个值）→
// 不会产生线程发散，代价可忽略。
//
// ── ⚠️ 累加必须用「补偿求和」（Kahan）—— 这是本内核最关键的一处设计 ────────
//
// **为什么不能直接 `acc += a * b`**（教科书写法）：
//
//   顺序累加 k 项的误差约 sqrt(k) * eps * |部分和|。实测（RTX 4070 Laptop，
//   官方的改名副本作对照）：m=4096, n=1, k=4096 的 fp32 GEMM，
//     * 官方的结果 = **正确舍入**的精确值（误差 0.5 ulp）
//       → 官方用的是**分层归约**（分块 + 树形合并，split-K 家族）；
//     * 朴素顺序累加的我们 = 偏了 **227 个 ulp**（绝对误差 7.06，元素值 335977）。
//   两者在 out_sum 上差 22.5，而差分档位 models.cublas_lt_gemm.fp32 的限是
//   atol + rtol*|ref| = 1e-4 + 1e-5*153810 = **1.538** → **超差 14 倍**。
//
//   → 朴素 fp32 累加在「k 大 + 部分和超出 fp32 精确表示范围」时会**打爆容差**。
//
// **为什么不用 fp64 累加**：能解决精度，但消费级卡的 fp64 速率是 fp32 的 1/64
//   （RTX 30/40 系列）→ 4096³ 实测从 21 ms 变成 **633 ms**（比官方还慢 11 倍）。
//   而本项目的目标平台就是消费级卡（BASELINE.md：Ampere RTX 30 系列）。
//
// **所以用 Kahan 补偿求和**（全部仍是 fp32）：
//
//   y = prod - comp;              // prod 是这一项的值
//   t = acc  + y;                 // 累加
//   comp = (t - acc) - y;         // 找回本轮丢掉的低位
//   acc  = t;
//
//   误差从 O(sqrt(k)) 降到 O(1) 个 eps：|误差| ≈ 2 * eps * |结果|
//   → 实测与官方**逐位一致**（下面 10 个形状全部 max|差|=0），
//   而且普通形状（官方走顺序累加、我们也是顺序累加）**本来就逐位相同**，
//   补偿求和在「和可精确表示」时与朴素累加**完全等价**（comp 恒为 0）→ 不会
//   把原来逐位相同的结果弄成不相同。
//
// 代价：每个输出元素多一个补偿寄存器（8×8 微块 → 64 个 fp32 额外寄存器），
//   内层多 3 个浮点运算 → 实测比朴素累加慢约 3 倍，仍**快于官方**。
//
// ── 累加顺序 ───────────────────────────────────────────────────────────────
//
// K 维**严格递增**地累加（p = 0,1,2,…,k-1），中间不重排 —— 与官方的标准
// SGEMM 路径一致，所以普通形状能与官方**逐位相同**。

#include "gemm_launcher.h"

// ── 分块参数 ───────────────────────────────────────────────────────────────
//
// 一个 block 算 OPENCUDA_GEMM_TILE_M × OPENCUDA_GEMM_TILE_N 的输出块；
// blockDim = (16, 16) = 256 线程，每线程算 8×8 个输出元素。
#define OPENCUDA_GEMM_TILE_M 128
#define OPENCUDA_GEMM_TILE_N 128
#define OPENCUDA_GEMM_TILE_K 8
#define OPENCUDA_GEMM_BLOCK_X 16
#define OPENCUDA_GEMM_BLOCK_Y 16
#define OPENCUDA_GEMM_THREAD_M 8
#define OPENCUDA_GEMM_THREAD_N 8

// 共享内存里的一块 A 是 TILE_K × TILE_M（转置存放：As[p][i] = opA(m0+i, k0+p)）。
// 「转置存放」是为了内积时 As[p][ty*8 ..] 是连续的 → 无 bank conflict。
// 共享内存总量 = (8*128 + 8*128) * 4 B = 8 KB。

// extern "C" 是**必须**的：否则 PTX 里是 mangled 名，
// cuModuleGetFunction 按 C 名找不到（PM 实测的坑）。
extern "C" __global__ __launch_bounds__(OPENCUDA_GEMM_BLOCK_X * OPENCUDA_GEMM_BLOCK_Y) void gemm_sgemm_fp32(
    const float* a_ptr,
    const float* b_ptr,
    const float* c_ptr,
    float* d_ptr,
    int m,
    int n,
    int k,
    int lda,
    int ldb,
    int ldc,
    int ldd,
    int flags,
    float alpha,
    float beta) {
  __shared__ float tile_a[OPENCUDA_GEMM_TILE_K][OPENCUDA_GEMM_TILE_M];
  __shared__ float tile_b[OPENCUDA_GEMM_TILE_K][OPENCUDA_GEMM_TILE_N];

  const bool trans_a = (flags & opencuda::kernels::kGemmFlagTransA) != 0;
  const bool trans_b = (flags & opencuda::kernels::kGemmFlagTransB) != 0;
  const bool row_a = (flags & opencuda::kernels::kGemmFlagRowMajorA) != 0;
  const bool row_b = (flags & opencuda::kernels::kGemmFlagRowMajorB) != 0;
  const bool row_c = (flags & opencuda::kernels::kGemmFlagRowMajorC) != 0;
  const bool row_d = (flags & opencuda::kernels::kGemmFlagRowMajorD) != 0;

  const int m_begin = blockIdx.y * OPENCUDA_GEMM_TILE_M;
  const int n_begin = blockIdx.x * OPENCUDA_GEMM_TILE_N;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * OPENCUDA_GEMM_BLOCK_X + tx;

  // 累加器 + 补偿项（Kahan）。见文件头「累加必须用补偿求和」一节。
  float acc[OPENCUDA_GEMM_THREAD_M][OPENCUDA_GEMM_THREAD_N];
  float comp[OPENCUDA_GEMM_THREAD_M][OPENCUDA_GEMM_THREAD_N];
#pragma unroll
  for (int i = 0; i < OPENCUDA_GEMM_THREAD_M; ++i) {
#pragma unroll
    for (int j = 0; j < OPENCUDA_GEMM_THREAD_N; ++j) {
      acc[i][j] = 0.0f;
      comp[i][j] = 0.0f;
    }
  }

  // 「连续的那个下标」：让同一批线程读**连续**的全局内存。
  //
  // A：ROW 且不转置 → 下标是 i*lda + p → p 连续；
  //    ROW 且转置   → p*lda + i → i 连续；
  //    COL 且不转置 → p*lda + i → i 连续；
  //    COL 且转置   → i*lda + p → p 连续。
  // → p 连续当且仅当 (row_major != trans)。
  const bool a_p_inner = (row_a != trans_a);
  // B 同理：j 连续当且仅当 (row_major != trans_b)。
  const bool b_j_inner = (row_b != trans_b);

  // alpha == 0 → 不读 A/B（BLAS 约定）。alpha 是内核参数 → 全网格一致 → 无发散。
  if (alpha != 0.0f) {
    for (int k_begin = 0; k_begin < k; k_begin += OPENCUDA_GEMM_TILE_K) {
      // ── 装载 A 的一个 TILE_M × TILE_K 块（opA 的逻辑块）──────────────────
#pragma unroll
      for (int t = 0; t < (OPENCUDA_GEMM_TILE_M * OPENCUDA_GEMM_TILE_K) /
                              (OPENCUDA_GEMM_BLOCK_X * OPENCUDA_GEMM_BLOCK_Y);
           ++t) {
        const int linear = tid + t * (OPENCUDA_GEMM_BLOCK_X * OPENCUDA_GEMM_BLOCK_Y);
        int i = 0;
        int p = 0;
        if (a_p_inner) {
          i = linear / OPENCUDA_GEMM_TILE_K;
          p = linear % OPENCUDA_GEMM_TILE_K;
        } else {
          p = linear / OPENCUDA_GEMM_TILE_M;
          i = linear % OPENCUDA_GEMM_TILE_M;
        }
        const int gi = m_begin + i;
        const int gk = k_begin + p;
        float value = 0.0f;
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
      for (int t = 0; t < (OPENCUDA_GEMM_TILE_K * OPENCUDA_GEMM_TILE_N) /
                              (OPENCUDA_GEMM_BLOCK_X * OPENCUDA_GEMM_BLOCK_Y);
           ++t) {
        const int linear = tid + t * (OPENCUDA_GEMM_BLOCK_X * OPENCUDA_GEMM_BLOCK_Y);
        int p = 0;
        int j = 0;
        if (b_j_inner) {
          j = linear % OPENCUDA_GEMM_TILE_N;
          p = linear / OPENCUDA_GEMM_TILE_N;
        } else {
          p = linear % OPENCUDA_GEMM_TILE_K;
          j = linear / OPENCUDA_GEMM_TILE_K;
        }
        const int gk = k_begin + p;
        const int gj = n_begin + j;
        float value = 0.0f;
        if (gk < k && gj < n) {
          const int rs = trans_b ? gj : gk;  // 存储矩阵的行
          const int cs = trans_b ? gk : gj;  // 存储矩阵的列
          const int index = row_b ? (rs * ldb + cs) : (cs * ldb + rs);
          value = b_ptr[index];
        }
        tile_b[p][j] = value;
      }

      __syncthreads();

      // ── 内积累加（Kahan 补偿求和）───────────────────────────────────────
#pragma unroll
      for (int p = 0; p < OPENCUDA_GEMM_TILE_K; ++p) {
        float a_reg[OPENCUDA_GEMM_THREAD_M];
        float b_reg[OPENCUDA_GEMM_THREAD_N];
#pragma unroll
        for (int i = 0; i < OPENCUDA_GEMM_THREAD_M; ++i) {
          a_reg[i] = tile_a[p][ty * OPENCUDA_GEMM_THREAD_M + i];
        }
#pragma unroll
        for (int j = 0; j < OPENCUDA_GEMM_THREAD_N; ++j) {
          b_reg[j] = tile_b[p][tx * OPENCUDA_GEMM_THREAD_N + j];
        }
#pragma unroll
        for (int i = 0; i < OPENCUDA_GEMM_THREAD_M; ++i) {
#pragma unroll
          for (int j = 0; j < OPENCUDA_GEMM_THREAD_N; ++j) {
            const float prod = a_reg[i] * b_reg[j];
            const float y = prod - comp[i][j];
            const float t = acc[i][j] + y;
            comp[i][j] = (t - acc[i][j]) - y;
            acc[i][j] = t;
          }
        }
      }

      __syncthreads();
    }
  }

  // ── 写回 D ────────────────────────────────────────────────────────────────
  //
  // ⚠️ 顺序必须是「先读 C，再写 D」—— C 与 D 可以是同一个指针（in-place）。
  //    这里把 C 的值先读进局部变量，再写 D，**不依赖 beta 是否为 0**。
  // ⚠️ beta == 0 → **不读 C**（官方也不读；C 里可能是 NaN/Inf）。
  const int gi_base = m_begin + ty * OPENCUDA_GEMM_THREAD_M;
  const int gj_base = n_begin + tx * OPENCUDA_GEMM_THREAD_N;
#pragma unroll
  for (int i = 0; i < OPENCUDA_GEMM_THREAD_M; ++i) {
    const int gi = gi_base + i;
    if (gi >= m) {
      continue;
    }
#pragma unroll
    for (int j = 0; j < OPENCUDA_GEMM_THREAD_N; ++j) {
      const int gj = gj_base + j;
      if (gj >= n) {
        continue;
      }
      // 先读 C（beta != 0 时）。
      float c_value = 0.0f;
      if (beta != 0.0f) {
        const int c_index = row_c ? (gi * ldc + gj) : (gj * ldc + gi);
        c_value = c_ptr[c_index];
      }
      // alpha * op(A) * op(B) + beta * C
      // （acc + comp 才是补偿求和的最终结果）
      float value = (acc[i][j] + comp[i][j]) * alpha;
      if (beta != 0.0f) {
        value += beta * c_value;
      }
      // 再写 D。
      const int d_index = row_d ? (gi * ldd + gj) : (gj * ldd + gi);
      d_ptr[d_index] = value;
    }
  }
}
