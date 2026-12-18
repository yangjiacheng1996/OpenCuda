// cublas163_pipe_kernel.cu — SA-0170 compat libcublas · OWN new pipelined
// fp16/bf16 WMMA GEMM kernels (device GEMM efficiency: close the per-block
// serial load→compute latency of the inherited single-stage kernel —
// SA-0167 RC-2 "no software pipeline" + RC-5 register/occupancy floor).
//
// ── Provenance (clean room, taskbook SA-0170 red lines §1/§2) ───────────────
// Derived EXCLUSIVELY from OpenCuda's OWN clean-room GEMM designs:
//   - arithmetic body  <- src/kernels/gemm_half_kernel.cu (GemmHalfBody,
//     WMMA fp32-acc; tile 64x64 / K 32 / block 128 / warp 32x32)
//   - batched variant  <- cublas163_batched_kernel.cu (SA-0167 own kernel
//     precedent)
// The NEW engineering is OUR OWN independent design (public PTX ISA / WMMA
// API semantics from public documentation — NOT from any NVIDIA kernel
// implementation):
//   1. cp.async 2-stage software pipeline: while K-tile i computes, the
//      next tile (i+1) is prefetched global→shared by cp.async (commit
//      groups + wait_group), hiding global-memory latency behind tensor-
//      core work. The inherited kernel runs load→sync→compute→sync SERIALLY
//      per K-tile (measured flat ~5 TFLOPS from sq1024 to sq8192 — SA-0170
//      Stage-1 e4 scan); the official ampere kernel's multi-stage pipeline
//      scales with size (23→36 TFLOPS). This kernel is our own independent
//      answer to that axis.
//   2. Fast-path storage admission (HOST-side gate in cublas163_core.c):
//      A/B stored with the K dimension CONTIGUOUS in global memory —
//      exactly the layout torch's hot routes produce (F.linear → Lt
//      TRANSA=T/TRANSB=N/COL; mm(x, w.t()) → classic T/N; SA-0163 trace
//      facts). cp.async moves 16-byte chunks along the contiguous K dim
//      with src-size zero-fill for the K/M/N tails (public PTX ISA
//      cp.async semantics: bytes beyond src-size are zero-filled — the
//      same OOB→0 contribution the inherited kernel's bounds checks give).
//      Any other storage combination falls back to the inherited kernel
//      (honest dispatch-level fallback; recorded boundary).
//   3. Small-shape 32x32 tile variant for occupancy-starved grids
//      (SA-0167 RC-1/RC-6: 64x64 tiles → 8 blocks on a 36-SM GPU for the
//      k/v_proj class). Same K-order arithmetic as the 64x64 variant.
//
// ── Bit-identity (the correctness claim, digest A/B verified) ───────────────
// Each output element is accumulated by ONE warp with the SAME mma_sync
// sequence as the inherited design: K-tiles in order, within a tile
// kf = 0..1 (K 32 = 2x16), fragment (i,j) updated once per kf. Tile M/N
// size does NOT change that per-element sequence (it only changes WHICH
// warp owns which output block). cp.async zero-fill contributes the same
// 0.0 products as the inherited bounds-check path. No atomics, no
// cross-block reduction, fixed per-element thread mapping → the pipelined
// launch is BIT-IDENTICAL to the inherited single-stage launch (and the
// 64x64 and 32x32 variants are bit-identical to each other).
//
// ── smem layout (OUR design; WMMA public API) ──────────────────────────────
//   buf_a[2][TILE_M][K 32]  — A tile row-major, K inner (cp.async 16B
//                              chunks along K: 8 contiguous elements).
//   buf_b[2][TILE_N][K 32]  — B tile stored TRANSPOSED (n x k, K inner):
//                              cp.async chunk = 8 contiguous K elements of
//                              one B column lands as 16 contiguous bytes;
//                              the WMMA B fragment is then loaded with
//                              mem_col_major (ldm = 32) — the fragment
//                              CONTENTS are the same logical B values, so
//                              the arithmetic is unchanged.
//   stage[TILE_M][TILE_N]   — fp32 accumulator stage (inherited epilogue).
// 64x64: 2*(4KB+4KB) + 16KB = 32KB.  32x32: 2*(2KB+2KB) + 4KB = 12KB.
//
// ── Kernel parameter layout (MUST match cublas163_core.c packing verbatim —
// two-TU contract): (a, b, c, d, bias, m, n, k, lda, ldb, ldc, ldd, flags,
// alpha, beta) — the inherited half kernel's signature. The BIAS flag is
// honored in the epilogue (native bias, fp32 accumulator, rounded once at
// output — inherited semantics).
//
// ── BLAS rules preserved (inherited, verbatim) ──────────────────────────────
//   alpha == 0 -> A/B NOT read (D = beta*C [+ bias]); beta == 0 -> C NOT
//   read; C and D may alias (epilogue reads C into a register before
//   writing D, one thread per element); no __restrict__.
//
// nvcc builtin headers (cuda_fp16.h / cuda_bf16.h / mma.h) = toolchain
// language headers — the same class the inherited gemm_half_kernel.cu uses
// (SA-0094/SA-0163 precedent). Official cublas/cudart/driver headers: never.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

#define C163P_FLAG_TRANS_A (1 << 0)
#define C163P_FLAG_TRANS_B (1 << 1)
#define C163P_FLAG_ROW_A   (1 << 2)
#define C163P_FLAG_ROW_B   (1 << 3)
#define C163P_FLAG_ROW_C   (1 << 4)
#define C163P_FLAG_ROW_D   (1 << 5)
#define C163P_FLAG_BIAS    (1 << 6)

namespace c163p_detail {

constexpr int kTileK = 32;
constexpr int kBlockThreads = 128; /* 4 warps */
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

/* stored-matrix index (inherited convention): ROW -> rs*ld+cs;
 * COL -> cs*ld+rs */
__device__ __forceinline__ int StoredIndex(bool row_major, int ld, int rs,
                                           int cs) {
    return row_major ? (rs * ld + cs) : (cs * ld + rs);
}

// ── cp.async primitives (public PTX ISA cp.async, sm_80+; OUR own
// implementation — the instruction semantics are public documentation) ──────
// cp-size = 16 bytes; src-size <= cp-size: copies src-size bytes and
// ZERO-FILLS the remainder (OOB -> 0 contribution, matching the inherited
// bounds-check path). src-size = 0 -> the whole 16 bytes are zero-filled.
__device__ __forceinline__ void CpAsync16(void *smem_ptr,
                                          const void *gmem_ptr,
                                          int src_size) {
    const unsigned smem_addr =
        (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 ::"r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ void CpAsyncCommit() {
    asm volatile("cp.async.commit_group;\n");
}

template <int N>
__device__ __forceinline__ void CpAsyncWait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// ─────────────────────────────────────────────────────────────────────────────
// Pipelined GEMM body. Template parameters = tile geometry (the ONLY
// difference between the 64x64 and 32x32 variants):
//   TILE_M x TILE_N output tile per block; WARPS_M x WARPS_N warp layout.
// Storage admission (HOST gate): A and B stored with K contiguous —
//   A element (i, p) lives at a[(m_begin+i)*lda + k_begin+p]
//   B element (p, j) lives at b[(n_begin+j)*ldb + k_begin+p]
// (the two admitted (trans, row) combos per operand reduce to exactly
// these formulas — see file header + cublas163_core.c admission comment).
// ─────────────────────────────────────────────────────────────────────────────
template <typename T, int TILE_M, int TILE_N, int WARPS_M, int WARPS_N>
__device__ __forceinline__ void GemmPipeBody(
    const T *a_ptr, const T *b_ptr, const T *c_ptr, T *d_ptr,
    const T *bias_ptr, int m, int n, int k, int lda, int ldb, int ldc,
    int ldd, int flags, float alpha, float beta) {
    using namespace nvcuda::wmma;

    constexpr int kFragsM = TILE_M / WARPS_M / kWmmaM; /* frags per warp */
    constexpr int kFragsN = TILE_N / WARPS_N / kWmmaN;
    constexpr int kChunksA = TILE_M * (kTileK / 8);    /* 16B chunks */
    constexpr int kChunksPerThrA = kChunksA / kBlockThreads;
    constexpr int kChunksB = TILE_N * (kTileK / 8);
    constexpr int kChunksPerThrB = kChunksB / kBlockThreads;
    static_assert(kChunksA % kBlockThreads == 0 &&
                  kChunksB % kBlockThreads == 0,
                  "chunk counts must divide evenly across 128 threads");

    const bool row_c = (flags & C163P_FLAG_ROW_C) != 0;
    const bool row_d = (flags & C163P_FLAG_ROW_D) != 0;
    const bool use_bias = (flags & C163P_FLAG_BIAS) != 0;
    /* TRANS/ROW_A/ROW_B flags: consumed by the HOST admission gate (the
     * fast addressing below is valid exactly under it); the kernel keeps
     * reading them only for the epilogue's C/D layout + bias. */

    __shared__ __align__(32) T buf_a[2][TILE_M][kTileK]; /* A tiles (K inner) */
    __shared__ __align__(32) T buf_b[2][TILE_N][kTileK]; /* B^T tiles (K inner) */
    __shared__ __align__(32) float stage[TILE_M][TILE_N];

    const int m_begin = blockIdx.y * TILE_M;
    const int n_begin = blockIdx.x * TILE_N;
    const int tx = threadIdx.x;

    const int nt = (k + kTileK - 1) / kTileK; /* K-tile count */

    // ── issue one K-tile's cp.async chunks into buffer `buf` ─────────────────
    auto issue = [&](int ti, int buf) {
        const int k_begin = ti * kTileK;
        // A: chunk = 8 contiguous K elements of one A row
#pragma unroll
        for (int c = 0; c < kChunksPerThrA; ++c) {
            const int cid = tx + c * kBlockThreads;
            const int i = cid / (kTileK / 8);
            const int p0 = (cid % (kTileK / 8)) * 8;
            const int gi = m_begin + i;
            const int gk = k_begin + p0;
            int bytes = 0;
            if (gi < m && gk < k) {
                const int avail = (k - gk) * (int)sizeof(T);
                bytes = avail < 16 ? avail : 16;
            }
            CpAsync16(&buf_a[buf][i][p0],
                      a_ptr + (size_t)gi * (size_t)lda + (size_t)gk, bytes);
        }
        // B: chunk = 8 contiguous K elements of one B column (stored B^T)
#pragma unroll
        for (int c = 0; c < kChunksPerThrB; ++c) {
            const int cid = tx + c * kBlockThreads;
            const int j = cid / (kTileK / 8);
            const int p0 = (cid % (kTileK / 8)) * 8;
            const int gj = n_begin + j;
            const int gk = k_begin + p0;
            int bytes = 0;
            if (gj < n && gk < k) {
                const int avail = (k - gk) * (int)sizeof(T);
                bytes = avail < 16 ? avail : 16;
            }
            CpAsync16(&buf_b[buf][j][p0],
                      b_ptr + (size_t)gj * (size_t)ldb + (size_t)gk, bytes);
        }
    };

    // ── accumulators (inherited: one fragment per owned output block) ────────
    fragment<accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc[kFragsM]
                                                                [kFragsN];
#pragma unroll
    for (int i = 0; i < kFragsM; ++i) {
#pragma unroll
        for (int j = 0; j < kFragsN; ++j) {
            fill_fragment(acc[i][j], 0.0f);
        }
    }

    // alpha == 0 -> do NOT read A/B (BLAS convention; uniform per grid).
    if (alpha != 0.0f) {
        // ── 2-stage pipeline ────────────────────────────────────────────────
        // Prologue: tile 0 -> buf 0. Loop i: issue tile i+1 into the OTHER
        // buffer (safe: it holds tile i-1, finished reading after the
        // previous iteration's trailing __syncthreads), commit, then wait
        // until at most ONE group is pending (= tile i landed). Compute
        // tile i from buf i&1; trailing sync before the next overwrite.
        issue(0, 0);
        CpAsyncCommit();
        for (int i = 0; i < nt; ++i) {
            const int cur = i & 1;
            if (i + 1 < nt) {
                issue(i + 1, (i + 1) & 1);
                CpAsyncCommit();
                CpAsyncWait<1>();
            } else {
                CpAsyncWait<0>();
            }
            __syncthreads();

            // ── WMMA inner product (inherited order: kf outer, frags
            // inner — the per-element mma sequence is IDENTICAL to the
            // inherited kernel's) ───────────────────────────────────────────
            const int warp_id = tx >> 5;
            const int warp_m = (warp_id / WARPS_N) * (TILE_M / WARPS_M);
            const int warp_n = (warp_id % WARPS_N) * (TILE_N / WARPS_N);
            fragment<matrix_a, kWmmaM, kWmmaN, kWmmaK, T, row_major>
                a_frag[kFragsM];
            /* B^T smem layout = column-major (K x N) B -> the fragment is
             * DECLARED col_major and loaded with mem_col_major (ldm = 32;
             * the fragment holds the same logical B values as the
             * inherited row-major-tile path -> same mma arithmetic). */
            fragment<matrix_b, kWmmaM, kWmmaN, kWmmaK, T, col_major>
                b_frag[kFragsN];
#pragma unroll
            for (int kf = 0; kf < kTileK / kWmmaK; ++kf) {
#pragma unroll
                for (int i = 0; i < kFragsM; ++i) {
                    load_matrix_sync(
                        a_frag[i], &buf_a[cur][warp_m + i * kWmmaM]
                                   [kf * kWmmaK],
                        kTileK); /* A row-major, ldm = 32 */
                }
#pragma unroll
                for (int j = 0; j < kFragsN; ++j) {
                    load_matrix_sync(
                        b_frag[j],
                        &buf_b[cur][warp_n + j * kWmmaN][kf * kWmmaK],
                        kTileK); /* layout = fragment's col_major (B^T) */
                }
#pragma unroll
                for (int i = 0; i < kFragsM; ++i) {
#pragma unroll
                    for (int j = 0; j < kFragsN; ++j) {
                        mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
                    }
                }
            }
            __syncthreads();
        }
    }

    // ── fp32 accumulators -> shared stage (row-major, ld = TILE_N) ──────────
    {
        const int warp_id = tx >> 5;
        const int warp_m = (warp_id / WARPS_N) * (TILE_M / WARPS_M);
        const int warp_n = (warp_id % WARPS_N) * (TILE_N / WARPS_N);
#pragma unroll
        for (int i = 0; i < kFragsM; ++i) {
#pragma unroll
            for (int j = 0; j < kFragsN; ++j) {
                store_matrix_sync(
                    &stage[warp_m + i * kWmmaM][warp_n + j * kWmmaN], acc[i][j],
                    TILE_N, mem_row_major);
            }
        }
    }

    __syncthreads();

    // ── epilogue: D = alpha*acc + beta*C [+ bias], round back to T ──────────
    // (inherited, verbatim: one thread per element -> read-C-before-write-D
    // is alias-safe; beta == 0 -> C NOT read.)
#pragma unroll
    for (int t = 0; t < (TILE_M * TILE_N) / kBlockThreads; ++t) {
        const int linear = tx + t * kBlockThreads;
        const int i = linear / TILE_N;
        const int j = linear % TILE_N;
        const int gi = m_begin + i;
        const int gj = n_begin + j;
        if (gi >= m || gj >= n) {
            continue;
        }
        float value = alpha * stage[i][j];
        if (beta != 0.0f) {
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

} // namespace c163p_detail

// ── extern "C" entries (parameter order = cublas163_core.c packing,
// verbatim; extern "C" mandatory — driver GetFunction looks up C names). ──
// 64x64: warps 2x2, warp tile 32x32 (2x2 frags) — inherited geometry.
// 32x32: warps 2x2, warp tile 16x16 (1 frag) — occupancy-starved grids.

extern "C" __global__ __launch_bounds__(128) void c163_gemm_pipe_f16_64(
    const __half *a_ptr, const __half *b_ptr, const __half *c_ptr, __half *d_ptr,
    const __half *bias_ptr, int m, int n, int k, int lda, int ldb, int ldc,
    int ldd, int flags, float alpha, float beta) {
    c163p_detail::GemmPipeBody<__half, 64, 64, 2, 2>(
        a_ptr, b_ptr, c_ptr, d_ptr, bias_ptr, m, n, k, lda, ldb, ldc, ldd,
        flags, alpha, beta);
}

extern "C" __global__ __launch_bounds__(128) void c163_gemm_pipe_bf16_64(
    const __nv_bfloat16 *a_ptr, const __nv_bfloat16 *b_ptr,
    const __nv_bfloat16 *c_ptr, __nv_bfloat16 *d_ptr,
    const __nv_bfloat16 *bias_ptr, int m, int n, int k, int lda, int ldb,
    int ldc, int ldd, int flags, float alpha, float beta) {
    c163p_detail::GemmPipeBody<__nv_bfloat16, 64, 64, 2, 2>(
        a_ptr, b_ptr, c_ptr, d_ptr, bias_ptr, m, n, k, lda, ldb, ldc, ldd,
        flags, alpha, beta);
}

extern "C" __global__ __launch_bounds__(128) void c163_gemm_pipe_f16_32(
    const __half *a_ptr, const __half *b_ptr, const __half *c_ptr, __half *d_ptr,
    const __half *bias_ptr, int m, int n, int k, int lda, int ldb, int ldc,
    int ldd, int flags, float alpha, float beta) {
    c163p_detail::GemmPipeBody<__half, 32, 32, 2, 2>(
        a_ptr, b_ptr, c_ptr, d_ptr, bias_ptr, m, n, k, lda, ldb, ldc, ldd,
        flags, alpha, beta);
}

extern "C" __global__ __launch_bounds__(128) void c163_gemm_pipe_bf16_32(
    const __nv_bfloat16 *a_ptr, const __nv_bfloat16 *b_ptr,
    const __nv_bfloat16 *c_ptr, __nv_bfloat16 *d_ptr,
    const __nv_bfloat16 *bias_ptr, int m, int n, int k, int lda, int ldb,
    int ldc, int ldd, int flags, float alpha, float beta) {
    c163p_detail::GemmPipeBody<__nv_bfloat16, 32, 32, 2, 2>(
        a_ptr, b_ptr, c_ptr, d_ptr, bias_ptr, m, n, k, lda, ldb, ldc, ldd,
        flags, alpha, beta);
}
