// cublas163_batched_kernel.cu — SA-0167 compat libcublas · OWN new batched
// kernels (OQ-39: ONE strided-batched launch replaces the host per-item
// loop — host overhead 25x -> ~1x, SA-0166 baseline data).
//
// ── Provenance (clean room, taskbook red lines §1/§2) ──────────────────────
// Derived EXCLUSIVELY from OpenCuda's OWN clean-room GEMM designs:
//   - fp32 body    <- src/kernels/gemm_kernel.cu  (gemm_sgemm_fp32, Kahan)
//   - fp16/bf16    <- src/kernels/gemm_half_kernel.cu (GemmHalfBody, WMMA
//     fp32-acc)
// Both are inherited OWN assets (decision-3 clean-room; src/kernels/ itself
// is UNTOUCHED — this file is a new compat-layer kernel, same precedent as
// cublas163_bias_kernel.cu). NOT derived from any NVIDIA implementation.
//
// ── What the batched kernels add over the inherited single-GEMM designs ────
// ONLY two things; the per-slice computation is VERBATIM the inherited
// design (same tiling, same accumulation order, same BLAS no-read rules,
// same C/D aliasing safety):
//   1. strideA / strideB / strideC (ELEMENT units — the public cublas
//      strided-batched contract; stride 0 = broadcast slice is legal and
//      falls out naturally: z * 0 = 0);
//   2. blockIdx.z batch-slice selection: base pointers are offset by
//      z * stride BEFORE any indexing — every subsequent index computation
//      is relative to the (offset) base, exactly as the host loop did with
//      per-item offset pointers.
// Consequence (the correctness claim, verified bit-exact by the SA-0167
// digest A/B probe): each output element is computed by exactly ONE thread
// with the SAME arithmetic as a single-GEMM launch -> the batched launch is
// BIT-IDENTICAL to the per-item loop launch (deterministic: no atomics, no
// cross-block reduction, fixed per-element thread mapping).
//
// ── Kernel parameter layout (MUST match cublas163_core.c packing verbatim —
// two-TU contract, recorded pitfall class) ──────────────────────────────────
//   fp32:  (a, b, c, d, m, n, k, lda, ldb, ldc, ldd, flags, alpha, beta,
//          strideA, strideB, strideC)
//   half:  (a, b, c, d, bias, m, n, k, lda, ldb, ldc, ldd, flags, alpha,
//          beta, strideA, strideB, strideC)     [bias mirrors the single
//          half kernel's signature; the classic batched surface never sets
//          the BIAS flag and always passes NULL]
//
// ── Flag / tiling constants (MUST match cublas163_internal.h and the
// inherited launcher headers verbatim — same contract the inherited kernels
// use): TRANS_A=1 TRANS_B=2 ROW_A=4 ROW_B=8 ROW_C=16 ROW_D=32 BIAS=64;
// fp32 tile 128x128 / K-tile 8 / block 16x16 / thread 8x8;
// half tile 64x64 / K-tile 32 / block 128 / warp 32x32 / WMMA 16x16x16.
//
// nvcc builtin headers (cuda_fp16.h / cuda_bf16.h / mma.h) = toolchain
// language headers — the same class the inherited gemm_half_kernel.cu uses
// (SA-0094/SA-0163 precedent). Official cublas/cudart/driver headers: never.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

#define C163B_FLAG_TRANS_A (1 << 0)
#define C163B_FLAG_TRANS_B (1 << 1)
#define C163B_FLAG_ROW_A   (1 << 2)
#define C163B_FLAG_ROW_B   (1 << 3)
#define C163B_FLAG_ROW_C   (1 << 4)
#define C163B_FLAG_ROW_D   (1 << 5)
#define C163B_FLAG_BIAS    (1 << 6)

// ─────────────────────────────────────────────────────────────────────────────
// fp32 strided-batched GEMM — body = inherited gemm_sgemm_fp32 design
// (Kahan-compensated fp32; tile 128x128; block 16x16; thread 8x8) + z-slice.
//
// BLAS rules preserved verbatim from the inherited design:
//   - alpha == 0 -> A/B NOT read (D = beta*C); beta == 0 -> C NOT read;
//   - C and D may alias (in-place): read C into a register before writing D;
//   - no __restrict__ (C/D may alias).
// ─────────────────────────────────────────────────────────────────────────────
#define C163B_TILE_M 128
#define C163B_TILE_N 128
#define C163B_TILE_K 8
#define C163B_BLOCK_X 16
#define C163B_BLOCK_Y 16
#define C163B_THREAD_M 8
#define C163B_THREAD_N 8

extern "C" __global__ __launch_bounds__(C163B_BLOCK_X * C163B_BLOCK_Y) void
c163_gemm_sgemm_batched(const float *a_ptr, const float *b_ptr,
                        const float *c_ptr, float *d_ptr, int m, int n, int k,
                        int lda, int ldb, int ldc, int ldd, int flags,
                        float alpha, float beta, long long strideA,
                        long long strideB, long long strideC) {
    __shared__ float tile_a[C163B_TILE_K][C163B_TILE_M];
    __shared__ float tile_b[C163B_TILE_K][C163B_TILE_N];

    // ── the ONLY batch addition: z-slice pointer offsets (element units).
    // NULL guards: a/b may be NULL when alpha==0, c may be NULL when
    // beta==0 (BLAS no-read rules) — pointer arithmetic on NULL is UB even
    // without dereferencing, so guard before offsetting.
    const long long z = (long long)blockIdx.z;
    if (a_ptr) a_ptr += z * strideA;
    if (b_ptr) b_ptr += z * strideB;
    if (c_ptr) c_ptr += z * strideC;
    d_ptr += z * strideC; /* D never NULL (host-validated) */

    const bool trans_a = (flags & C163B_FLAG_TRANS_A) != 0;
    const bool trans_b = (flags & C163B_FLAG_TRANS_B) != 0;
    const bool row_a = (flags & C163B_FLAG_ROW_A) != 0;
    const bool row_b = (flags & C163B_FLAG_ROW_B) != 0;
    const bool row_c = (flags & C163B_FLAG_ROW_C) != 0;
    const bool row_d = (flags & C163B_FLAG_ROW_D) != 0;

    const int m_begin = blockIdx.y * C163B_TILE_M;
    const int n_begin = blockIdx.x * C163B_TILE_N;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * C163B_BLOCK_X + tx;

    // accumulators + Kahan compensation (inherited design, verbatim).
    float acc[C163B_THREAD_M][C163B_THREAD_N];
    float comp[C163B_THREAD_M][C163B_THREAD_N];
#pragma unroll
    for (int i = 0; i < C163B_THREAD_M; ++i) {
#pragma unroll
        for (int j = 0; j < C163B_THREAD_N; ++j) {
            acc[i][j] = 0.0f;
            comp[i][j] = 0.0f;
        }
    }

    // "the contiguous index": p contiguous iff (row_major != trans).
    const bool a_p_inner = (row_a != trans_a);
    const bool b_j_inner = (row_b != trans_b);

    // alpha == 0 -> do NOT read A/B (BLAS convention; uniform per grid).
    if (alpha != 0.0f) {
        for (int k_begin = 0; k_begin < k; k_begin += C163B_TILE_K) {
            // ── load one TILE_M x TILE_K block of A (opA logical block) ──
#pragma unroll
            for (int t = 0;
                 t < (C163B_TILE_M * C163B_TILE_K) /
                         (C163B_BLOCK_X * C163B_BLOCK_Y);
                 ++t) {
                const int linear =
                    tid + t * (C163B_BLOCK_X * C163B_BLOCK_Y);
                int i = 0;
                int p = 0;
                if (a_p_inner) {
                    i = linear / C163B_TILE_K;
                    p = linear % C163B_TILE_K;
                } else {
                    p = linear / C163B_TILE_M;
                    i = linear % C163B_TILE_M;
                }
                const int gi = m_begin + i;
                const int gk = k_begin + p;
                float value = 0.0f;
                if (gi < m && gk < k) {
                    const int rs = trans_a ? gk : gi; /* stored row */
                    const int cs = trans_a ? gi : gk; /* stored col */
                    const int index = row_a ? (rs * lda + cs)
                                            : (cs * lda + rs);
                    value = a_ptr[index];
                }
                tile_a[p][i] = value;
            }

            // ── load one TILE_K x TILE_N block of B (opB logical block) ──
#pragma unroll
            for (int t = 0;
                 t < (C163B_TILE_K * C163B_TILE_N) /
                         (C163B_BLOCK_X * C163B_BLOCK_Y);
                 ++t) {
                const int linear =
                    tid + t * (C163B_BLOCK_X * C163B_BLOCK_Y);
                int p = 0;
                int j = 0;
                if (b_j_inner) {
                    j = linear % C163B_TILE_N;
                    p = linear / C163B_TILE_N;
                } else {
                    p = linear % C163B_TILE_K;
                    j = linear / C163B_TILE_K;
                }
                const int gk = k_begin + p;
                const int gj = n_begin + j;
                float value = 0.0f;
                if (gk < k && gj < n) {
                    const int rs = trans_b ? gj : gk; /* stored row */
                    const int cs = trans_b ? gk : gj; /* stored col */
                    const int index = row_b ? (rs * ldb + cs)
                                            : (cs * ldb + rs);
                    value = b_ptr[index];
                }
                tile_b[p][j] = value;
            }

            __syncthreads();

            // ── inner-product accumulation (Kahan, verbatim inherited) ──
#pragma unroll
            for (int p = 0; p < C163B_TILE_K; ++p) {
                float a_reg[C163B_THREAD_M];
                float b_reg[C163B_THREAD_N];
#pragma unroll
                for (int i = 0; i < C163B_THREAD_M; ++i) {
                    a_reg[i] = tile_a[p][ty * C163B_THREAD_M + i];
                }
#pragma unroll
                for (int j = 0; j < C163B_THREAD_N; ++j) {
                    b_reg[j] = tile_b[p][tx * C163B_THREAD_N + j];
                }
#pragma unroll
                for (int i = 0; i < C163B_THREAD_M; ++i) {
#pragma unroll
                    for (int j = 0; j < C163B_THREAD_N; ++j) {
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

    // ── write back D (read-C-before-write-D; beta==0 -> C NOT read) ────────
    const int gi_base = m_begin + ty * C163B_THREAD_M;
    const int gj_base = n_begin + tx * C163B_THREAD_N;
#pragma unroll
    for (int i = 0; i < C163B_THREAD_M; ++i) {
        const int gi = gi_base + i;
        if (gi >= m) {
            continue;
        }
#pragma unroll
        for (int j = 0; j < C163B_THREAD_N; ++j) {
            const int gj = gj_base + j;
            if (gj >= n) {
                continue;
            }
            float c_value = 0.0f;
            if (beta != 0.0f) {
                const int c_index = row_c ? (gi * ldc + gj) : (gj * ldc + gi);
                c_value = c_ptr[c_index];
            }
            float value = (acc[i][j] + comp[i][j]) * alpha;
            if (beta != 0.0f) {
                value += beta * c_value;
            }
            const int d_index = row_d ? (gi * ldd + gj) : (gj * ldd + gi);
            d_ptr[d_index] = value;
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// fp16/bf16 strided-batched GEMM — body = inherited GemmHalfBody design
// (WMMA fp32-acc; tile 64x64 / K 32 / block 128 / warp 32x32) + z-slice.
// No bias on the classic batched surface (signature mirrors the single half
// kernel; the BIAS flag is never set by the batched host path).
// ─────────────────────────────────────────────────────────────────────────────
namespace c163b_detail {

constexpr int kTileM = 64;
constexpr int kTileN = 64;
constexpr int kTileK = 32;
constexpr int kBlockThreads = 128; /* 4 warps */
constexpr int kWarpTileM = 32;
constexpr int kWarpTileN = 32;
constexpr int kWmmaM = 16;
constexpr int kWmmaN = 16;
constexpr int kWmmaK = 16;

template <typename T>
__device__ __forceinline__ T RoundToType(float value);

template <>
__device__ __forceinline__ __half RoundToType<__half>(float value) {
    return __float2half(value); /* RN */
}

template <>
__device__ __forceinline__ __nv_bfloat16 RoundToType<__nv_bfloat16>(
    float value) {
    return __float2bfloat16_rn(value);
}

template <typename T>
__device__ __forceinline__ float DecodeType(T value);

template <>
__device__ __forceinline__ float DecodeType<__half>(__half value) {
    return __half2float(value);
}

template <>
__device__ __forceinline__ float DecodeType<__nv_bfloat16>(
    __nv_bfloat16 value) {
    return __bfloat162float(value);
}

/* stored-matrix index (verbatim inherited convention): ROW -> rs*ld+cs;
 * COL -> cs*ld+rs */
__device__ __forceinline__ int StoredIndex(bool row_major, int ld, int rs,
                                           int cs) {
    return row_major ? (rs * ld + cs) : (cs * ld + rs);
}

template <typename T>
__device__ __forceinline__ void GemmHalfBatchedBody(
    const T *a_ptr, const T *b_ptr, const T *c_ptr, T *d_ptr,
    const T *bias_ptr, int m, int n, int k, int lda, int ldb, int ldc,
    int ldd, int flags, float alpha, float beta, long long strideA,
    long long strideB, long long strideC) {
    using namespace nvcuda::wmma;

    // ── the ONLY batch addition: z-slice pointer offsets (element units;
    // NULL guards per the BLAS no-read rules, as in the fp32 kernel) ────────
    const long long z = (long long)blockIdx.z;
    if (a_ptr) a_ptr += z * strideA;
    if (b_ptr) b_ptr += z * strideB;
    if (c_ptr) c_ptr += z * strideC;
    d_ptr += z * strideC; /* D never NULL (host-validated) */

    const bool trans_a = (flags & C163B_FLAG_TRANS_A) != 0;
    const bool trans_b = (flags & C163B_FLAG_TRANS_B) != 0;
    const bool row_a = (flags & C163B_FLAG_ROW_A) != 0;
    const bool row_b = (flags & C163B_FLAG_ROW_B) != 0;
    const bool row_c = (flags & C163B_FLAG_ROW_C) != 0;
    const bool row_d = (flags & C163B_FLAG_ROW_D) != 0;
    const bool use_bias = (flags & C163B_FLAG_BIAS) != 0;

    /* WMMA loads require 32-byte-aligned shared pointers and ld a multiple
     * of 8 (16-bit types) — explicit alignment + ld 32/64 (verbatim
     * inherited). */
    __shared__ __align__(32) T tile_a[kTileM][kTileK]; /* opA block (m x k) */
    __shared__ __align__(32) T tile_b[kTileK][kTileN]; /* opB block (k x n) */
    __shared__ __align__(32) float stage[kTileM][kTileN]; /* fp32 acc stage */

    const int m_begin = blockIdx.y * kTileM;
    const int n_begin = blockIdx.x * kTileN;
    const int tx = threadIdx.x;

    const bool a_p_inner = (row_a != trans_a);
    const bool b_j_inner = (row_b != trans_b);

    /* accumulators: 2x2 fp32 fragments per warp (verbatim inherited). */
    fragment<accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            fill_fragment(acc[i][j], 0.0f);
        }
    }

    /* alpha == 0 -> do NOT read A/B (BLAS convention). */
    if (alpha != 0.0f) {
        for (int k_begin = 0; k_begin < k; k_begin += kTileK) {
            /* ── load A block (kTileM x kTileK = 2048 elems / 128 thr) ── */
#pragma unroll
            for (int t = 0; t < (kTileM * kTileK) / kBlockThreads; ++t) {
                const int linear = tx + t * kBlockThreads;
                int i = 0;
                int p = 0;
                if (a_p_inner) {
                    i = linear / kTileK;
                    p = linear % kTileK;
                } else {
                    p = linear / kTileM;
                    i = linear % kTileM;
                }
                const int gi = m_begin + i;
                const int gk = k_begin + p;
                T value = RoundToType<T>(0.0f);
                if (gi < m && gk < k) {
                    const int rs = trans_a ? gk : gi;
                    const int cs = trans_a ? gi : gk;
                    value = a_ptr[StoredIndex(row_a, lda, rs, cs)];
                }
                tile_a[i][p] = value; /* OOB -> 0 (no contribution) */
            }

            /* ── load B block (kTileK x kTileN) ── */
#pragma unroll
            for (int t = 0; t < (kTileK * kTileN) / kBlockThreads; ++t) {
                const int linear = tx + t * kBlockThreads;
                int p = 0;
                int j = 0;
                if (b_j_inner) {
                    j = linear % kTileN;
                    p = linear / kTileN;
                } else {
                    p = linear % kTileK;
                    j = linear / kTileK;
                }
                const int gk = k_begin + p;
                const int gj = n_begin + j;
                T value = RoundToType<T>(0.0f);
                if (gk < k && gj < n) {
                    const int rs = trans_b ? gj : gk;
                    const int cs = trans_b ? gk : gj;
                    value = b_ptr[StoredIndex(row_b, ldb, rs, cs)];
                }
                tile_b[p][j] = value; /* OOB -> 0 */
            }

            __syncthreads();

            /* ── WMMA inner product (warp 32x32, 2 fragment steps in K) ── */
            const int warp_id = tx >> 5;
            const int warp_m = (warp_id >> 1) * kWarpTileM;
            const int warp_n = (warp_id & 1) * kWarpTileN;
            fragment<matrix_a, 16, 16, 16, T, row_major> a_frag[2];
            fragment<matrix_b, 16, 16, 16, T, row_major> b_frag[2];
#pragma unroll
            for (int kf = 0; kf < kTileK / kWmmaK; ++kf) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    load_matrix_sync(a_frag[i],
                                     &tile_a[warp_m + i * kWmmaM][kf * kWmmaK],
                                     kTileK);
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    load_matrix_sync(b_frag[j],
                                     &tile_b[kf * kWmmaK][warp_n + j * kWmmaN],
                                     kTileN);
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
                    }
                }
            }

            __syncthreads();
        }
    }

    /* ── fp32 accumulators -> shared stage (row-major, ld = kTileN) ── */
    {
        const int warp_id = tx >> 5;
        const int warp_m = (warp_id >> 1) * kWarpTileM;
        const int warp_n = (warp_id & 1) * kWarpTileN;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                store_matrix_sync(
                    &stage[warp_m + i * kWmmaM][warp_n + j * kWmmaN], acc[i][j],
                    kTileN, mem_row_major);
            }
        }
    }

    __syncthreads();

    /* ── epilogue: D = alpha*acc + beta*C [+ bias], round back to T ──
     * one thread per element -> read-C-before-write-D is alias-safe. */
#pragma unroll
    for (int t = 0; t < (kTileM * kTileN) / kBlockThreads; ++t) {
        const int linear = tx + t * kBlockThreads;
        const int i = linear / kTileN;
        const int j = linear % kTileN;
        const int gi = m_begin + i;
        const int gj = n_begin + j;
        if (gi >= m || gj >= n) {
            continue;
        }
        float value = alpha * stage[i][j];
        if (beta != 0.0f) {
            /* beta == 0 -> do NOT read C (may hold NaN/Inf). */
            const float c_value =
                DecodeType<T>(c_ptr[StoredIndex(row_c, ldc, gi, gj)]);
            value += beta * c_value;
        }
        if (use_bias) {
            value += DecodeType<T>(bias_ptr[gi]);
        }
        d_ptr[StoredIndex(row_d, ldd, gi, gj)] = RoundToType<T>(value);
    }
}

} // namespace c163b_detail

// ── extern "C" entries (parameter order = cublas163_core.c packing,
// verbatim; extern "C" mandatory — driver GetFunction looks up C names). ──

extern "C" __global__ __launch_bounds__(128) void c163_gemm_f16_batched(
    const __half *a_ptr, const __half *b_ptr, const __half *c_ptr, __half *d_ptr,
    const __half *bias_ptr, int m, int n, int k, int lda, int ldb, int ldc,
    int ldd, int flags, float alpha, float beta, long long strideA,
    long long strideB, long long strideC) {
    c163b_detail::GemmHalfBatchedBody<__half>(
        a_ptr, b_ptr, c_ptr, d_ptr, bias_ptr, m, n, k, lda, ldb, ldc, ldd,
        flags, alpha, beta, strideA, strideB, strideC);
}

extern "C" __global__ __launch_bounds__(128) void c163_gemm_bf16_batched(
    const __nv_bfloat16 *a_ptr, const __nv_bfloat16 *b_ptr,
    const __nv_bfloat16 *c_ptr, __nv_bfloat16 *d_ptr,
    const __nv_bfloat16 *bias_ptr, int m, int n, int k, int lda, int ldb,
    int ldc, int ldd, int flags, float alpha, float beta, long long strideA,
    long long strideB, long long strideC) {
    c163b_detail::GemmHalfBatchedBody<__nv_bfloat16>(
        a_ptr, b_ptr, c_ptr, d_ptr, bias_ptr, m, n, k, lda, ldb, ldc, ldd,
        flags, alpha, beta, strideA, strideB, strideC);
}
