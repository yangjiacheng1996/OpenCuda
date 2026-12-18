/*
 * cublas163_internal.h — SA-0163 compat libcublas: internal shared state.
 *
 * Design (taskbook SA-0163 §〇 decision 3 — fresh host stack on ocrt):
 *   - ONE handle struct serves both surfaces (SA-0163 trace fact: torch
 *     passes the cublasHandle_t pointer to cublasLt* entry points);
 *   - all device work goes through ocrt (module load + launch + stream
 *     borrow) — the only NVIDIA dependency is the driver via ocrt's
 *     dlopen (SA-0154 architecture); this layer links NO CUDA library;
 *   - kernels = inherited clean-room assets (src/kernels/gemm_kernel.cu
 *     fp32 + gemm_half_kernel.cu fp16/bf16, recompiled sm_89 to cubin and
 *     embedded) + ONE own new kernel (bias broadcast add — fp32 has no
 *     native bias param; fp16/bf16 kernels carry bias natively);
 *   - handles/descriptors are plain malloc'd structs with a magic field;
 *     no official handle is ever touched (no coupling — red line 2).
 *
 * Thread model: torch calls cublas under its own guards (trace: single
 * handle, per-op SetStream/SetWorkspace/SetMathMode). We guard mutable
 * handle state with the handle mutex; the kernel cache is init-once and
 * read-only afterwards.
 */
#ifndef CUBLAS163_INTERNAL_H
#define CUBLAS163_INTERNAL_H

#include "cublas163_types.h"
#include "ocrt.h"

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

/* ---- handle (both surfaces) ---------------------------------------------- */
struct c163_handle {
    int   magic;              /* C163_HANDLE_MAGIC */
    void *stream;             /* raw CUstream (== cudaStream_t, OQ-9);
                                 NULL = legacy NULL stream */
    void *workspace;          /* cublasSetWorkspace_v2 (stored; our kernels
                                 need no workspace — accepted, unused) */
    size_t workspace_size;
    int   math_mode;          /* cublasMath_t; default C163_DEFAULT_MATH */
    int   pointer_mode;       /* cublasPointerMode_t; default HOST */
    int   sm_count_target;    /* cublasSetSmCountTarget; -1 = unset */
    pthread_mutex_t mtx;
};
#define C163_HANDLE_MAGIC 0x0163C113u

/* ---- cublasLt matmul descriptor ------------------------------------------ */
struct c163_lt_desc {
    int   magic;              /* C163_DESC_MAGIC */
    int   compute_type;       /* c163_compute_t (DescCreate arg) */
    int   scale_type;         /* cudaDataType   (DescCreate arg) */
    int   transa, transb;     /* c163_operation_t; default N */
    int   epilogue;           /* cublasLtEpilogue_t; default DEFAULT(1) */
    const void *bias;         /* BIAS_POINTER */
    int   pointer_mode;       /* default HOST */
    int   sm_count_target;    /* -1 = unset */
    int   bias_data_type;     /* -1 = follow scale_type */
    int   fast_accum;         /* default 0 */
};
#define C163_DESC_MAGIC 0x0163D5C7u

/* ---- cublasLt matrix layout descriptor ------------------------------------ */
struct c163_lt_layout {
    int      magic;           /* C163_LAYOUT_MAGIC */
    int      type;            /* cudaDataType (LayoutCreate arg) */
    int      order;           /* C163_ORDER_COL (default) / ROW */
    uint64_t rows, cols;
    int64_t  ld;
    int32_t  batch_count;     /* default 1 */
    int64_t  strided_offset;  /* default 0 (elements) */
};
#define C163_LAYOUT_MAGIC 0x0163A497u

/* ---- cublasLt preference descriptor --------------------------------------- */
struct c163_lt_pref {
    int    magic;             /* C163_PREF_MAGIC */
    size_t max_workspace_bytes; /* default 0 */
    int    min_alignment_a, min_alignment_b;
    int    min_alignment_c, min_alignment_d;
    int    search_mode;
    int    reduction_scheme_mask;
    float  max_waves_count;
    int    impl_mask;
};
#define C163_PREF_MAGIC 0x0163EF3u

/* our algo "kind" stored in cublasLtMatmulAlgo_t.data[0] */
#define C163_ALGO_KIND_NATIVE 1u

/* ---- core API (cublas163_core.c) ------------------------------------------ */

/* Handle lifecycle (shared by classic + Lt surfaces). Handles are pointers
 * (public opaque-pointer shape); the struct definition is in this header. */
c163_status_t c163_handle_create(c163_handle_t *out);
c163_status_t c163_handle_destroy(c163_handle_t h);
c163_handle_t c163_handle_validate(void *h); /* NULL if bad magic */

/* The GEMM dispatch — the heart of the independence proof.
 *
 * Semantics = the PUBLIC cublas GEMM contract (column-major; op(A) m×k,
 * op(B) k×n, C/D m×n; D = alpha*op(A)op(B) + beta*C [+ bias]):
 *   - atype/btype/ctype: cudaDataType of the STORED matrices;
 *   - compute: cublasComputeType_t (only 32F/32F_PEDANTIC served in v1);
 *   - row_a..row_d: 1 = row-major storage (classic cublas is col-major —
 *     callers pass 0; the Lt surface maps CUBLASLT_ORDER_ROW here);
 *   - bias: per-logical-ROW-i vector of the OUTPUT type (cublasLt BIAS
 *     epilogue semantics; NULL = none). fp16/bf16: passed to the kernel
 *     (native, added in the fp32 accumulator before output rounding —
 *     same order as the official epilogue). fp32: the kernel has no bias
 *     param, so the caller runs GEMM(beta=0) then c163_bias_add (the
 *     rounding sequence matches the official epilogue for fp32 output —
 *     acc is already fp32, one rounding of (acc+bias));
 *   - batch/strides: NOT here — callers loop (launch per batch item with
 *     pointer offsets); recorded as a perf boundary (official does one
 *     batched launch).
 * Returns C163_STATUS_* ; unsupported combos → C163_STATUS_NOT_SUPPORTED
 * (honest — never silently compute something else).
 */
c163_status_t c163_gemm(const void *A, const void *B, const void *C,
                        void *D, int m, int n, int k, int lda, int ldb,
                        int ldc, int ldd, int trans_a, int trans_b,
                        int row_a, int row_b, int row_c, int row_d,
                        float alpha, float beta, const void *bias,
                        int atype, int btype, int ctype, int compute,
                        void *stream /* raw CUstream or NULL */);

/* bias broadcast add for fp32 outputs: D[i,j] += bias[i] (column-major
 * D, ld = ldd). Own kernel (clean-room; fp32 only — half types use the
 * kernels' native bias). */
c163_status_t c163_bias_add(float *D, const float *bias, int m, int n,
                            int ldd, void *stream);

/* ---- SA-0167: strided-batched single launch (OQ-39) ----------------------
 * The GEMM dispatch above, PLUS the strided-batch contract (public cublas:
 * batch i uses A + i*strideA, B + i*strideB, C/D + i*strideC — ELEMENT
 * units; stride 0 = broadcast slice is legal). ONE launch: grid.z =
 * batchCount, the kernel selects the slice via blockIdx.z (base pointers
 * offset by z*stride before indexing — cublas163_batched_kernel.cu, OWN
 * new kernels derived from our own clean-room GEMM designs). Each output
 * element is computed by exactly one thread with the same arithmetic as a
 * single-GEMM launch -> BIT-IDENTICAL to the per-item loop (deterministic;
 * SA-0167 digest A/B probe verifies). No bias (the classic batched surface
 * carries none; Lt batch>1+bias stays a recorded NOT_SUPPORTED boundary).
 * batchCount must be >= 1 and <= C163_GRID_Z_MAX; callers fall back to the
 * loop otherwise (honest, recorded). Validation mirrors c163_gemm. */
c163_status_t c163_gemm_batched(const void *A, const void *B, const void *C,
                                void *D, int m, int n, int k, int lda,
                                int ldb, int ldc, int ldd, int trans_a,
                                int trans_b, int row_a, int row_b, int row_c,
                                int row_d, float alpha, float beta,
                                long long strideA, long long strideB,
                                long long strideC, int batchCount,
                                int atype, int btype, int ctype, int compute,
                                void *stream /* raw CUstream or NULL */);

/* driver grid.z ceiling (public contract; all archs) */
#define C163_GRID_Z_MAX 65535

/* ---- kernel-asset flag layout (MUST match the inherited kernels verbatim:
 * src/kernels/gemm_launcher.h GemmFlag + gemm_half_launcher.h
 * GemmHalfFlag — two-translation-unit contract, recorded pitfall class) */
#define C163_FLAG_TRANS_A   (1 << 0)
#define C163_FLAG_TRANS_B   (1 << 1)
#define C163_FLAG_ROW_A     (1 << 2)
#define C163_FLAG_ROW_B     (1 << 3)
#define C163_FLAG_ROW_C     (1 << 4)
#define C163_FLAG_ROW_D     (1 << 5)
#define C163_FLAG_BIAS      (1 << 6)

/* kernel function names (extern "C" in the inherited sources) */
#define C163_KFN_F32    "gemm_sgemm_fp32"
#define C163_KFN_F16    "gemm_f16_f32acc"
#define C163_KFN_BF16   "gemm_bf16_f32acc"
#define C163_KFN_GEMV_ROW_F16  "gemv_row_f16_f32acc"
#define C163_KFN_GEMV_ROW_BF16 "gemv_row_bf16_f32acc"
#define C163_KFN_GEMV_COL_F16  "gemv_col_f16_f32acc"
#define C163_KFN_GEMV_COL_BF16 "gemv_col_bf16_f32acc"
#define C163_KFN_BIAS_ADD      "c163_bias_add_col"
/* SA-0167 batched kernels (cublas163_batched_kernel.cu — OWN, derived from
 * our own clean-room GEMM designs; parameter order = packing in
 * cublas163_core.c, verbatim two-TU contract) */
#define C163_KFN_F32_BATCHED   "c163_gemm_sgemm_batched"
#define C163_KFN_F16_BATCHED   "c163_gemm_f16_batched"
#define C163_KFN_BF16_BATCHED  "c163_gemm_bf16_batched"
/* SA-0170 pipelined kernels (cublas163_pipe_kernel.cu — OWN new kernels:
 * cp.async 2-stage pipeline, OUR independent design; fast-path storage =
 * A/B K-contiguous, host-admitted; BIT-IDENTICAL to the inherited kernels —
 * parameter order = packing in cublas163_core.c, verbatim two-TU contract) */
#define C163_KFN_PIPE64_F16    "c163_gemm_pipe_f16_64"
#define C163_KFN_PIPE64_BF16   "c163_gemm_pipe_bf16_64"
#define C163_KFN_PIPE32_F16    "c163_gemm_pipe_f16_32"
#define C163_KFN_PIPE32_BF16   "c163_gemm_pipe_bf16_32"

/* SA-0170 small-shape dispatch: 64x64-tile block counts below this use the
 * 32x32 tile variant (occupancy-starved grids — SA-0167 RC-1/RC-6: the
 * k/v_proj class = 8 blocks). Threshold = 20, EMPIRICAL (SA-0170 threshold
 * scan, scan/20261218-234557): pipe32 wins at blocks64 = 8/12/16
 * (18.4/26.6/27.6 us vs pipe64 33.5/34.8/33.9), pipe64 wins from
 * blocks64 = 24 up (36.9 vs 39.9) — crossover in (16, 24), set at 20.
 * Rationale: pipe32 quadruples the block count but halves arithmetic
 * intensity (4KB/K-tile for 64K FLOP vs 8KB for 256K); it only pays while
 * the grid cannot fill the SMs. Same K-order arithmetic as the 64x64
 * variant (bit-identical per output element — digest A/B verified). */
#define C163_PIPE_TILE_SMALL   32
#define C163_PIPE_SMALL_BLOCKS 20

/* tiling constants (MUST match the inherited kernels — same contract) */
#define C163_TILE_M_F32   128
#define C163_TILE_N_F32   128
#define C163_BLOCK_X_F32  16
#define C163_BLOCK_Y_F32  16
#define C163_TILE_M_HALF  64
#define C163_TILE_N_HALF  64
#define C163_BLOCK_HALF   128
#define C163_GEMV_BLOCK   256

#endif /* CUBLAS163_INTERNAL_H */
