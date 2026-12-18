/*
 * cublas163_core.c — SA-0163 compat libcublas: core services.
 *
 *   - ocrt bootstrap: the compat libs compile the ocrt sources directly
 *     (SA-0158 libcudart-build precedent) — the driver is ocrt's only
 *     NVIDIA dependency (its dlopen; sanctioned architecture). This file
 *     adds NO dl* of its own.
 *   - kernel assets: embedded cubins (sm_89) —
 *       gemm163_fp32.cubin  <- src/kernels/gemm_kernel.cu      (inherited)
 *       gemm163_half.cubin  <- src/kernels/gemm_half_kernel.cu (inherited)
 *       gemm163_bias.cubin  <- cublas163_bias_kernel.cu         (own, new)
 *     loaded via ocrtModuleLoadData, functions via ocrtGetFunction,
 *     launched via ocrtLaunchKernel (SA-0156 services; SA-0160 engine
 *     precedent: the driver accepts cubin images directly).
 *   - dispatch: public cublas GEMM contract (column-major; D =
 *     alpha*op(A)op(B) + beta*C [+ bias per output row]). Inherited
 *     kernels' flag layout / tiling constants are mirrored VERBATIM in
 *     cublas163_internal.h (two-TU contract — recorded pitfall class).
 *
 * Clean room: kernel ALGORITHMS are inherited clean-room assets (taskbook
 * §〇 decision 3); this host wiring is fresh on ocrt; no official cublas
 * handle/code is touched or linked (red line 2). Unsupported combos return
 * C163_STATUS_NOT_SUPPORTED — honest, never silently wrong (SA-0160
 * failure taxonomy: a checked entry point maps errors, it does not wall).
 */
#include "cublas163_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* debug switch (TEST-ONLY aid, off by default): OCRT_C163_DEBUG=1 prints
 * the failing step + raw driver code — the first-call failure diagnosis
 * needed a look at the ACTUAL code torch reported as "<unknown>". */
#define C163_DEBUG_PRINT(...)                                               \
    do {                                                                   \
        if (getenv("OCRT_C163_DEBUG")) {                                   \
            fprintf(stderr, "C163-DEBUG " __VA_ARGS__);                    \
            fputc('\n', stderr);                                           \
        }                                                                  \
    } while (0)

/* ---- embedded cubins (objcopy -I binary; symbol names derive from the
 * file names — the build script fixes them) -------------------------------- */
extern const unsigned char _binary_gemm163_fp32_cubin_start[];
extern const unsigned char _binary_gemm163_fp32_cubin_end[];
extern const unsigned char _binary_gemm163_half_cubin_start[];
extern const unsigned char _binary_gemm163_half_cubin_end[];
extern const unsigned char _binary_gemm163_bias_cubin_start[];
extern const unsigned char _binary_gemm163_bias_cubin_end[];
/* SA-0167: batched kernels (OQ-39 single strided-batched launch) */
extern const unsigned char _binary_gemm163_batched_cubin_start[];
extern const unsigned char _binary_gemm163_batched_cubin_end[];
/* SA-0170: pipelined kernels (device GEMM efficiency — cp.async 2-stage,
 * own independent design; fast-path storage = A/B K-contiguous) */
extern const unsigned char _binary_gemm163_pipe_cubin_start[];
extern const unsigned char _binary_gemm163_pipe_cubin_end[];

#define CUBIN_LEN(a, b) ((size_t)((b) - (a)))

/* ---- kernel cache ---------------------------------------------------------- */
struct c163_kernels {
    int ok;                    /* 1 = all modules+functions resolved */
    int err;                   /* ocrt result of the failing step */
    ocrt_module mod_fp32, mod_half, mod_bias;
    ocrt_function f32;
    ocrt_function f16, bf16;
    ocrt_function gemv_row_f16, gemv_row_bf16;
    ocrt_function gemv_col_f16, gemv_col_bf16;
    ocrt_function bias_add;
    /* SA-0167 batched (OQ-39): one launch covers the whole batch via
     * grid.z (cublas163_batched_kernel.cu) */
    ocrt_module mod_batched;
    ocrt_function f32b, f16b, bf16b;
    /* SA-0170 pipelined (device GEMM efficiency): cp.async 2-stage,
     * fast-path storage admission; 64x64 + 32x32 variants
     * (cublas163_pipe_kernel.cu) */
    ocrt_module mod_pipe;
    ocrt_function pipe64_f16, pipe64_bf16, pipe32_f16, pipe32_bf16;
};
static struct c163_kernels g_k;
static pthread_once_t g_k_once = PTHREAD_ONCE_INIT;

static ocrt_result c163_load_one(ocrt_module *mod, ocrt_function *fn,
                                 const unsigned char *img, size_t len,
                                 const char *fname) {
    ocrt_result rc = ocrtModuleLoadData(mod, img);
    if (rc != OCRT_SUCCESS) {
        return rc;
    }
    rc = ocrtGetFunction(fn, *mod, fname);
    if (rc != OCRT_SUCCESS) {
        ocrtModuleUnload(*mod);
        *mod = NULL;
    }
    (void)len; /* the driver takes NUL-terminated text or an image; cubin
                * blobs are length-prefixed only for our own bookkeeping —
                * ocrtModuleLoadData's contract: buffer valid for the call. */
    return rc;
}

static void c163_kernels_init(void) {
    ocrt_result rc = ocrtInit();
    if (rc != OCRT_SUCCESS) {
        C163_DEBUG_PRINT("ocrtInit rc=%d", (int)rc);
        g_k.err = (int)rc;
        return;
    }
    rc = c163_load_one(&g_k.mod_fp32, &g_k.f32,
                       _binary_gemm163_fp32_cubin_start,
                       CUBIN_LEN(_binary_gemm163_fp32_cubin_start,
                                 _binary_gemm163_fp32_cubin_end),
                       C163_KFN_F32);
    if (rc == OCRT_SUCCESS) {
        rc = c163_load_one(&g_k.mod_half, &g_k.f16,
                           _binary_gemm163_half_cubin_start,
                           CUBIN_LEN(_binary_gemm163_half_cubin_start,
                                     _binary_gemm163_half_cubin_end),
                           C163_KFN_F16);
    }
    if (rc == OCRT_SUCCESS) {
        struct { const char *name; ocrt_function *slot; } lookups[] = {
            { C163_KFN_BF16,          &g_k.bf16          },
            { C163_KFN_GEMV_ROW_F16,  &g_k.gemv_row_f16 },
            { C163_KFN_GEMV_ROW_BF16, &g_k.gemv_row_bf16 },
            { C163_KFN_GEMV_COL_F16,  &g_k.gemv_col_f16 },
            { C163_KFN_GEMV_COL_BF16, &g_k.gemv_col_bf16 },
        };
        for (size_t i = 0; i < sizeof(lookups) / sizeof(lookups[0]); ++i) {
            rc = ocrtGetFunction(lookups[i].slot, g_k.mod_half,
                                 lookups[i].name);
            if (rc != OCRT_SUCCESS) {
                break;
            }
        }
    }
    if (rc == OCRT_SUCCESS) {
        rc = c163_load_one(&g_k.mod_bias, &g_k.bias_add,
                           _binary_gemm163_bias_cubin_start,
                           CUBIN_LEN(_binary_gemm163_bias_cubin_start,
                                     _binary_gemm163_bias_cubin_end),
                           C163_KFN_BIAS_ADD);
    }
    /* SA-0167 batched cubin: NON-FATAL — if it fails to load, the batched
     * dispatch reports NOT_SUPPORTED and the caller falls back to the
     * per-item loop (SA-0163 behavior: correct, slower). The single-GEMM
     * path must never depend on the batched asset. (Separate result var:
     * a batched failure must not poison `rc` — that would fail the whole
     * init and with it the single-GEMM path.) */
    if (rc == OCRT_SUCCESS) {
        ocrt_result brc = c163_load_one(&g_k.mod_batched, &g_k.f32b,
                                        _binary_gemm163_batched_cubin_start,
                                        CUBIN_LEN(_binary_gemm163_batched_cubin_start,
                                                  _binary_gemm163_batched_cubin_end),
                                        C163_KFN_F32_BATCHED);
        if (brc == OCRT_SUCCESS) {
            brc = ocrtGetFunction(&g_k.f16b, g_k.mod_batched,
                                  C163_KFN_F16_BATCHED);
        }
        if (brc == OCRT_SUCCESS) {
            brc = ocrtGetFunction(&g_k.bf16b, g_k.mod_batched,
                                  C163_KFN_BF16_BATCHED);
        }
        if (brc != OCRT_SUCCESS) {
            C163_DEBUG_PRINT("batched cubin load FAILED rc=%d "
                             "(batched dispatch -> loop fallback)",
                             (int)brc);
            g_k.f32b = NULL;
            g_k.f16b = NULL;
            g_k.bf16b = NULL;
            if (g_k.mod_batched) {
                ocrtModuleUnload(g_k.mod_batched);
                g_k.mod_batched = NULL;
            }
        }
    }
    /* SA-0170 pipelined cubin: NON-FATAL (same pattern as batched) — load
     * failure -> the pipelined dispatch reports NOT_SUPPORTED and c163_gemm
     * falls back to the inherited kernel (SA-0163 behavior: correct,
     * slower). The single-GEMM path must never depend on the pipe asset. */
    if (rc == OCRT_SUCCESS) {
        ocrt_result prc = c163_load_one(&g_k.mod_pipe, &g_k.pipe64_f16,
                                        _binary_gemm163_pipe_cubin_start,
                                        CUBIN_LEN(_binary_gemm163_pipe_cubin_start,
                                                  _binary_gemm163_pipe_cubin_end),
                                        C163_KFN_PIPE64_F16);
        if (prc == OCRT_SUCCESS) {
            prc = ocrtGetFunction(&g_k.pipe64_bf16, g_k.mod_pipe,
                                  C163_KFN_PIPE64_BF16);
        }
        if (prc == OCRT_SUCCESS) {
            prc = ocrtGetFunction(&g_k.pipe32_f16, g_k.mod_pipe,
                                  C163_KFN_PIPE32_F16);
        }
        if (prc == OCRT_SUCCESS) {
            prc = ocrtGetFunction(&g_k.pipe32_bf16, g_k.mod_pipe,
                                  C163_KFN_PIPE32_BF16);
        }
        if (prc != OCRT_SUCCESS) {
            C163_DEBUG_PRINT("pipe cubin load FAILED rc=%d "
                             "(GEMM dispatch -> inherited kernel fallback)",
                             (int)prc);
            g_k.pipe64_f16 = NULL;
            g_k.pipe64_bf16 = NULL;
            g_k.pipe32_f16 = NULL;
            g_k.pipe32_bf16 = NULL;
            if (g_k.mod_pipe) {
                ocrtModuleUnload(g_k.mod_pipe);
                g_k.mod_pipe = NULL;
            }
        }
    }
    if (rc != OCRT_SUCCESS) {
        g_k.err = (int)rc;
        C163_DEBUG_PRINT("kernels_init FAILED rc=%d", (int)rc);
        return;
    }
    g_k.ok = 1;
    C163_DEBUG_PRINT("kernels_init OK (fp32=%p f16=%p bf16=%p bias=%p "
                     "batched f32=%p f16=%p bf16=%p)",
                     (void *)g_k.f32, (void *)g_k.f16, (void *)g_k.bf16,
                     (void *)g_k.bias_add, (void *)g_k.f32b,
                     (void *)g_k.f16b, (void *)g_k.bf16b);
}

static int c163_ensure(void) {
    if (!g_k.ok) {
        pthread_once(&g_k_once, c163_kernels_init);
    }
    return g_k.ok;
}

/* ---- handle lifecycle ------------------------------------------------------ */
c163_status_t c163_handle_create(c163_handle_t *out) {
    if (!out) {
        return C163_STATUS_INVALID_VALUE;
    }
    struct c163_handle *h = (struct c163_handle *)calloc(
        1, sizeof(*h));
    if (!h) {
        return C163_STATUS_ALLOC_FAILED;
    }
    h->magic = C163_HANDLE_MAGIC;
    h->stream = NULL;              /* legacy NULL stream (trace: torch) */
    h->workspace = NULL;
    h->workspace_size = 0;
    h->math_mode = C163_DEFAULT_MATH;
    h->pointer_mode = C163_POINTER_MODE_HOST;
    h->sm_count_target = -1;
    if (pthread_mutex_init(&h->mtx, NULL) != 0) {
        free(h);
        return C163_STATUS_ALLOC_FAILED;
    }
    *out = h;
    return C163_STATUS_SUCCESS;
}

c163_status_t c163_handle_destroy(c163_handle_t h) {
    struct c163_handle *v = (struct c163_handle *)c163_handle_validate(h);
    if (!v) {
        return C163_STATUS_INVALID_VALUE;
    }
    pthread_mutex_destroy(&v->mtx);
    free(v);
    return C163_STATUS_SUCCESS;
}

c163_handle_t c163_handle_validate(void *hv) {
    struct c163_handle *v = (struct c163_handle *)hv;
    if (!v || v->magic != C163_HANDLE_MAGIC) {
        return NULL;
    }
    return v;
}

/* ---- launch helper: borrow the caller's raw stream, launch, release --------
 * OQ-9 identity: cudaStream_t IS the driver CUstream — wrap, launch, release
 * (SA-0157 bridge). NULL = legacy NULL stream (no borrow).
 * SA-0167: gz parameter added (strided-batched single launch, OQ-39); all
 * pre-existing callers pass 1 (behavior unchanged for them). */
static c163_status_t c163_launch(ocrt_function fn, unsigned gx, unsigned gy,
                                 unsigned gz, unsigned bx, unsigned by,
                                 void **params, void *stream) {
    if (!c163_ensure()) {
        return (c163_status_t)(g_k.err ? g_k.err
                                       : C163_STATUS_NOT_INITIALIZED);
    }
    ocrt_result rc = ocrtThreadEnsureCtx();
    if (rc != OCRT_SUCCESS) {
        C163_DEBUG_PRINT("EnsureCtx rc=%d", (int)rc);
        return (c163_status_t)rc;
    }
    ocrt_stream wrapped = NULL;
    if (stream) {
        rc = ocrtStreamBorrow(&wrapped, stream);
        if (rc != OCRT_SUCCESS) {
            C163_DEBUG_PRINT("Borrow rc=%d", (int)rc);
            return (c163_status_t)rc;
        }
    }
    rc = ocrtLaunchKernel(fn, gx, gy, gz, bx, by, 1, 0, wrapped, params,
                          NULL);
    if (wrapped) {
        ocrtStreamRelease(wrapped);
    }
    if (rc != OCRT_SUCCESS) {
        C163_DEBUG_PRINT("LaunchKernel fn=%p grid=(%u,%u,%u) block=(%u,%u) "
                         "stream=%p rc=%d",
                         (void *)fn, gx, gy, gz, bx, by, stream, (int)rc);
    }
    return (c163_status_t)rc;
}

/* ---- element size table ---------------------------------------------------- */
static int c163_type_size(int t) {
    switch (t) {
    case C163_R_32F:  return 4;
    case C163_R_16F:  return 2;
    case C163_R_16BF: return 2;
    case C163_R_64F:  return 8;
    default:          return 0;
    }
}

/* compute types we serve (true-fp32 / fp32-accumulation semantics) */
static int c163_compute_ok(int compute) {
    return compute == C163_COMPUTE_32F || compute == C163_COMPUTE_32F_PEDANTIC;
}

/* SA-0170 A/B switch (probe aid; SA-0167 batched-switch precedent):
 * OCRT_C163_PIPE — unset/1 = pipelined fast path ON (64x64 + small-shape
 * 32x32 dispatch); 2 = ON, small dispatch OFF (64x64 only); 0 = OFF
 * (inherited kernel = SA-0163 behavior). Benign first-read race (single
 * int; every thread computes the same value — no torn state). */
static int c163_pipe_env_mode(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("OCRT_C163_PIPE");
        v = 1;
        if (e && e[0] == '0') {
            v = 0;
        } else if (e && e[0] == '2') {
            v = 2;
        }
    }
    return v;
}

/* ---- the dispatch ------------------------------------------------------------ */
c163_status_t c163_gemm(const void *A, const void *B, const void *C, void *D,
                        int m, int n, int k, int lda, int ldb, int ldc,
                        int ldd, int trans_a, int trans_b, int row_a,
                        int row_b, int row_c, int row_d, float alpha,
                        float beta, const void *bias, int atype, int btype,
                        int ctype, int compute, void *stream) {
    /* Ensure the kernel assets BEFORE any g_k.* field is read: the launch
     * calls below pass g_k.<fn> as an ARGUMENT — evaluated before
     * c163_launch's internal lazy init runs — so the very first call would
     * pass NULL (measured: driver 400 INVALID_HANDLE on the first GEMM of
     * the process; retry worked because the field was then set). Recorded
     * as a pitfall: lazy-init gates must run before field reads, not
     * inside the callee that receives the field by value. */
    if (!c163_ensure()) {
        return (c163_status_t)(g_k.err ? g_k.err
                                       : C163_STATUS_NOT_INITIALIZED);
    }
    /* --- validation (public BLAS contract; minimal honest checks) --- */
    if (m < 0 || n < 0 || k < 0) {
        return C163_STATUS_INVALID_VALUE;
    }
    if (m == 0 || n == 0 || k == 0) {
        return C163_STATUS_SUCCESS; /* BLAS convention: empty = no-op */
    }
    if (!D) {
        return C163_STATUS_INVALID_VALUE;
    }
    if (alpha != 0.0f && (!A || !B)) {
        return C163_STATUS_INVALID_VALUE;
    }
    if (beta != 0.0f && !C) {
        return C163_STATUS_INVALID_VALUE;
    }
    /* stored-matrix leading dimensions (column-major default):
     * stored A = trans_a ? k×m : m×k  -> ld >= rows(stored) */
    if (lda < (trans_a ? k : m) || lda < 1) {
        return C163_STATUS_INVALID_VALUE;
    }
    if (ldb < (trans_b ? n : k) || ldb < 1) {
        return C163_STATUS_INVALID_VALUE;
    }
    if (ldc < m || ldd < m || ldc < 1 || ldd < 1) {
        return C163_STATUS_INVALID_VALUE;
    }
    /* --- supported matrix (v1 minimal proof; honest NOT_SUPPORTED beyond) --- */
    if (!c163_compute_ok(compute)) {
        return C163_STATUS_NOT_SUPPORTED;
    }
    const int sa = c163_type_size(atype);
    const int sb = c163_type_size(btype);
    const int sc = c163_type_size(ctype);
    if (!sa || !sb || !sc) {
        return C163_STATUS_NOT_SUPPORTED;
    }
    if (atype != btype || atype != ctype) {
        /* mixed-type GEMM (e.g. fp16 in / fp32 out) is a recorded boundary */
        return C163_STATUS_NOT_SUPPORTED;
    }

    int flags = 0;
    if (trans_a) flags |= C163_FLAG_TRANS_A;
    if (trans_b) flags |= C163_FLAG_TRANS_B;
    if (row_a)   flags |= C163_FLAG_ROW_A;
    if (row_b)   flags |= C163_FLAG_ROW_B;
    if (row_c)   flags |= C163_FLAG_ROW_C;
    if (row_d)   flags |= C163_FLAG_ROW_D;

    if (atype == C163_R_32F) {
        /* fp32: inherited gemm_sgemm_fp32 (Kahan-compensated fp32 FMA —
         * true-fp32 semantics == CUBLAS_COMPUTE_32F with TF32 off).
         * No native bias: beta must be 0 when bias != NULL (caller
         * contract enforced by the Lt surface; classic has no bias). */
        if (bias) {
            if (beta != 0.0f) {
                return C163_STATUS_INVALID_VALUE; /* bias+beta: boundary */
            }
        }
        const void *a_ptr = A, *b_ptr = B, *c_ptr = C;
        void *d_ptr = D;
        int mm = m, nn = n, kk = k;
        int la = lda, lb = ldb, lc = ldc, ld = ldd;
        float al = alpha, be = beta;
        void *params[] = { &a_ptr, &b_ptr, &c_ptr, &d_ptr, &mm, &nn, &kk,
                           &la, &lb, &lc, &ld, &flags, &al, &be };
        unsigned gx = (unsigned)((n + C163_TILE_N_F32 - 1) / C163_TILE_N_F32);
        unsigned gy = (unsigned)((m + C163_TILE_M_F32 - 1) / C163_TILE_M_F32);
        c163_status_t rc = c163_launch(g_k.f32, gx, gy, 1, C163_BLOCK_X_F32,
                                       C163_BLOCK_Y_F32, params, stream);
        if (rc != C163_STATUS_SUCCESS) {
            return rc;
        }
        if (bias) {
            rc = c163_bias_add((float *)D, (const float *)bias, m, n, ldd,
                               stream);
            if (rc != C163_STATUS_SUCCESS) {
                return rc;
            }
        }
        return C163_STATUS_SUCCESS;
    }

    if (atype == C163_R_16F || atype == C163_R_16BF) {
        /* fp16/bf16: inherited WMMA kernels with NATIVE fp32-accumulation
         * bias (gemm_*_f32acc) + GEMV paths for m==1 / n==1 (decode
         * hot shapes — selection logic mirrors the inherited launcher's
         * documented dispatch: m==1 -> gemv_col, n==1 -> gemv_row,
         * else WMMA; grid rules per the launcher reference). */
        const int is_f16 = (atype == C163_R_16F);
        if (bias) {
            flags |= C163_FLAG_BIAS;
        }
        const void *a_ptr = A, *b_ptr = B, *c_ptr = C, *bias_ptr = bias;
        void *d_ptr = D;
        int mm = m, nn = n, kk = k;
        int la = lda, lb = ldb, lc = ldc, ld = ldd;
        float al = alpha, be = beta;
        void *params[] = { &a_ptr, &b_ptr, &c_ptr, &d_ptr, &bias_ptr,
                           &mm, &nn, &kk, &la, &lb, &lc, &ld, &flags,
                           &al, &be };
        ocrt_function fn;
        unsigned gx = 1, gy = 1, bx = C163_BLOCK_HALF, by = 1;
        if (m == 1) {
            fn = is_f16 ? g_k.gemv_col_f16 : g_k.gemv_col_bf16;
            /* kernel GemvColHalfBody: b_contig = (row_b == trans_b) */
            const int b_contig = (row_b == trans_b);
            gx = b_contig ? (unsigned)n
                          : (unsigned)((n + C163_GEMV_BLOCK - 1) /
                                       C163_GEMV_BLOCK);
            bx = C163_GEMV_BLOCK;
        } else if (n == 1) {
            fn = is_f16 ? g_k.gemv_row_f16 : g_k.gemv_row_bf16;
            /* kernel GemvRowHalfBody: a_contig = (row_a != trans_a) */
            const int a_contig = (row_a != trans_a);
            gx = a_contig ? (unsigned)m
                          : (unsigned)((m + C163_GEMV_BLOCK - 1) /
                                       C163_GEMV_BLOCK);
            bx = C163_GEMV_BLOCK;
        } else {
            /* SA-0170: pipelined fast path (cublas163_pipe_kernel.cu) —
             * model-hot storage: A/B stored with K CONTIGUOUS (torch
             * F.linear -> Lt TRANSA=T/TRANSB=N/COL; mm(x, w.t()) ->
             * classic T/N; SA-0163 trace facts). Admission:
             *   (row_a != trans_a) && (row_b == trans_b)
             *     = K-contiguous storage for BOTH operands (the two
             *     admitted (trans,row) combos per operand reduce to the
             *     kernel's fast addressing a[gi*lda+gk] / b[gj*ldb+gk]);
             *   lda % 8 == 0 && ldb % 8 == 0
             *     = 16B cp.async chunk alignment along K (8 bf16/fp16);
             *   A/B 16B-aligned base pointers.
             * BIT-IDENTICAL to the inherited kernel (same per-element
             * mma sequence; cp.async zero-fill == inherited OOB->0;
             * digest A/B probe verifies). Any admission failure / env
             * off / cubin load failure -> inherited kernel below
             * (honest fallback, recorded boundary for non-K-contiguous
             * storage, e.g. torch.mm(a, b) both-row-major (N,N)). */
            const int pipe_mode = c163_pipe_env_mode();
            if (pipe_mode && g_k.pipe64_f16 && g_k.pipe64_bf16 &&
                g_k.pipe32_f16 && g_k.pipe32_bf16 &&
                (row_a != trans_a) && (row_b == trans_b) &&
                (lda % 8 == 0) && (ldb % 8 == 0) &&
                (((uintptr_t)A & 15u) == 0) &&
                (((uintptr_t)B & 15u) == 0)) {
                const unsigned b64 =
                    ((unsigned)((n + 63) / 64)) *
                    ((unsigned)((m + 63) / 64));
                if (pipe_mode == 1 && b64 < C163_PIPE_SMALL_BLOCKS) {
                    fn = is_f16 ? g_k.pipe32_f16 : g_k.pipe32_bf16;
                    gx = (unsigned)((n + C163_PIPE_TILE_SMALL - 1) /
                                    C163_PIPE_TILE_SMALL);
                    gy = (unsigned)((m + C163_PIPE_TILE_SMALL - 1) /
                                    C163_PIPE_TILE_SMALL);
                } else {
                    fn = is_f16 ? g_k.pipe64_f16 : g_k.pipe64_bf16;
                    gx = (unsigned)((n + C163_TILE_N_HALF - 1) /
                                    C163_TILE_N_HALF);
                    gy = (unsigned)((m + C163_TILE_M_HALF - 1) /
                                    C163_TILE_M_HALF);
                }
                return c163_launch(fn, gx, gy, 1, C163_BLOCK_HALF, 1, params,
                                   stream);
            }
            fn = is_f16 ? g_k.f16 : g_k.bf16;
            gx = (unsigned)((n + C163_TILE_N_HALF - 1) / C163_TILE_N_HALF);
            gy = (unsigned)((m + C163_TILE_M_HALF - 1) / C163_TILE_M_HALF);
        }
        return c163_launch(fn, gx, gy, 1, bx, by, params, stream);
    }

    /* fp64 / complex / int / fp8: recorded boundary (assets noted for
     * SA-0164: gemm_dgemm_fp64 / gemm_3m / gemm_complex exist inherited) */
    return C163_STATUS_NOT_SUPPORTED;
}

/* ---- bias broadcast add (own kernel; fp32 outputs) -------------------------- */
c163_status_t c163_bias_add(float *D, const float *bias, int m, int n,
                            int ldd, void *stream) {
    if (!D || !bias || m <= 0 || n <= 0) {
        return C163_STATUS_INVALID_VALUE;
    }
    if (!c163_ensure()) {
        return (c163_status_t)(g_k.err ? g_k.err
                                       : C163_STATUS_NOT_INITIALIZED);
    }
    const long long total = (long long)m * (long long)n;
    unsigned blocks = (unsigned)((total + 255) / 256);
    if (blocks == 0) {
        blocks = 1;
    }
    float *d_ptr = D;
    const float *b_ptr = bias;
    int mm = m, nn = n, ld = ldd;
    void *params[] = { &d_ptr, &b_ptr, &mm, &nn, &ld };
    return c163_launch(g_k.bias_add, blocks, 1, 1, 256, 1, params, stream);
}

/* ---- SA-0167: strided-batched single launch (OQ-39) ------------------------
 * ONE kernel covers the whole batch: grid.z = batchCount, the kernel picks
 * the slice via blockIdx.z (base + z*stride, element units — the public
 * cublas strided-batched contract; stride 0 = broadcast). Validation
 * MIRRORS c163_gemm (kept side-by-side rather than refactored into it —
 * minimal-diff discipline on SA-0163 code; the checks are the same public
 * BLAS contract). Bit-identity to the per-item loop: each output element is
 * computed by one thread with the inherited design's exact arithmetic
 * (cublas163_batched_kernel.cu header comment; digest A/B probe verifies).
 *
 * NOT_SUPPORTED returns (honest — the caller falls back to the loop):
 *   - batchCount out of [1, C163_GRID_Z_MAX] (driver grid.z ceiling);
 *   - the batched cubin failed to load (recorded at init, non-fatal);
 *   - unsupported compute/type combo (same admission as c163_gemm). */
c163_status_t c163_gemm_batched(const void *A, const void *B, const void *C,
                                void *D, int m, int n, int k, int lda,
                                int ldb, int ldc, int ldd, int trans_a,
                                int trans_b, int row_a, int row_b, int row_c,
                                int row_d, float alpha, float beta,
                                long long strideA, long long strideB,
                                long long strideC, int batchCount,
                                int atype, int btype, int ctype, int compute,
                                void *stream) {
    /* Ensure BEFORE any g_k.* field read (SA-0163 pitfall 7: launch args
     * are evaluated before the callee's lazy init). */
    if (!c163_ensure()) {
        return (c163_status_t)(g_k.err ? g_k.err
                                       : C163_STATUS_NOT_INITIALIZED);
    }
    /* --- validation (mirrors c163_gemm; public BLAS contract) --- */
    if (m < 0 || n < 0 || k < 0) {
        return C163_STATUS_INVALID_VALUE;
    }
    if (batchCount < 1) {
        return C163_STATUS_INVALID_VALUE;
    }
    if (batchCount > C163_GRID_Z_MAX) {
        return C163_STATUS_NOT_SUPPORTED; /* driver grid.z ceiling */
    }
    if (m == 0 || n == 0 || k == 0) {
        return C163_STATUS_SUCCESS; /* BLAS convention: empty = no-op */
    }
    if (!D) {
        return C163_STATUS_INVALID_VALUE;
    }
    if (alpha != 0.0f && (!A || !B)) {
        return C163_STATUS_INVALID_VALUE;
    }
    if (beta != 0.0f && !C) {
        return C163_STATUS_INVALID_VALUE;
    }
    if (lda < (trans_a ? k : m) || lda < 1) {
        return C163_STATUS_INVALID_VALUE;
    }
    if (ldb < (trans_b ? n : k) || ldb < 1) {
        return C163_STATUS_INVALID_VALUE;
    }
    if (ldc < m || ldd < m || ldc < 1 || ldd < 1) {
        return C163_STATUS_INVALID_VALUE;
    }
    if (!c163_compute_ok(compute)) {
        return C163_STATUS_NOT_SUPPORTED;
    }
    const int sa = c163_type_size(atype);
    const int sb = c163_type_size(btype);
    const int sc = c163_type_size(ctype);
    if (!sa || !sb || !sc) {
        return C163_STATUS_NOT_SUPPORTED;
    }
    if (atype != btype || atype != ctype) {
        return C163_STATUS_NOT_SUPPORTED; /* mixed-type: recorded boundary */
    }

    int flags = 0;
    if (trans_a) flags |= C163_FLAG_TRANS_A;
    if (trans_b) flags |= C163_FLAG_TRANS_B;
    if (row_a)   flags |= C163_FLAG_ROW_A;
    if (row_b)   flags |= C163_FLAG_ROW_B;
    if (row_c)   flags |= C163_FLAG_ROW_C;
    if (row_d)   flags |= C163_FLAG_ROW_D;
    /* no BIAS flag: the classic batched surface carries no bias */

    if (atype == C163_R_32F) {
        if (!g_k.f32b) {
            return C163_STATUS_NOT_SUPPORTED; /* cubin load failed */
        }
        const void *a_ptr = A, *b_ptr = B, *c_ptr = C;
        void *d_ptr = D;
        int mm = m, nn = n, kk = k;
        int la = lda, lb = ldb, lc = ldc, ld = ldd;
        float al = alpha, be = beta;
        long long sA = strideA, sB = strideB, sC = strideC;
        void *params[] = { &a_ptr, &b_ptr, &c_ptr, &d_ptr, &mm, &nn, &kk,
                           &la, &lb, &lc, &ld, &flags, &al, &be,
                           &sA, &sB, &sC };
        unsigned gx = (unsigned)((n + C163_TILE_N_F32 - 1) / C163_TILE_N_F32);
        unsigned gy = (unsigned)((m + C163_TILE_M_F32 - 1) / C163_TILE_M_F32);
        return c163_launch(g_k.f32b, gx, gy, (unsigned)batchCount,
                           C163_BLOCK_X_F32, C163_BLOCK_Y_F32, params,
                           stream);
    }

    if (atype == C163_R_16F || atype == C163_R_16BF) {
        const int is_f16 = (atype == C163_R_16F);
        ocrt_function fn = is_f16 ? g_k.f16b : g_k.bf16b;
        if (!fn) {
            return C163_STATUS_NOT_SUPPORTED; /* cubin load failed */
        }
        const void *a_ptr = A, *b_ptr = B, *c_ptr = C;
        const void *bias_ptr = NULL; /* batched surface: no bias */
        void *d_ptr = D;
        int mm = m, nn = n, kk = k;
        int la = lda, lb = ldb, lc = ldc, ld = ldd;
        float al = alpha, be = beta;
        long long sA = strideA, sB = strideB, sC = strideC;
        void *params[] = { &a_ptr, &b_ptr, &c_ptr, &d_ptr, &bias_ptr,
                           &mm, &nn, &kk, &la, &lb, &lc, &ld, &flags,
                           &al, &be, &sA, &sB, &sC };
        unsigned gx = (unsigned)((n + C163_TILE_N_HALF - 1) / C163_TILE_N_HALF);
        unsigned gy = (unsigned)((m + C163_TILE_M_HALF - 1) / C163_TILE_M_HALF);
        return c163_launch(fn, gx, gy, (unsigned)batchCount,
                           C163_BLOCK_HALF, 1, params, stream);
    }

    return C163_STATUS_NOT_SUPPORTED;
}
