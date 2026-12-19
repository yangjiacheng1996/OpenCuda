/*
 * cublas174_trsm.c — SA-0174 compat libcublas: REAL fp32 triangular solve
 * (trsm) — the cublasStrsmBatched / cublasStrsm_v2 promotion.
 *
 * WHY (SA-0174 discovery chain):
 *   torch.linalg.solve_triangular (Qwen3.5 chunked-prefill UT-transform)
 *   dispatches -> at::cuda::blas::trsmBatched (C++ wrapper in libtorch_cuda)
 *   -> cublasStrsmBatched (C API).  After the SA-0174 gap fill made the whole
 *   torch linalg stack DLOPEN cleanly (cusolver 102 + libtorch_cuda_linalg 87
 *   symbols), the solve reached RUNTIME and hit the SA-0163 stub tier:
 *     CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling cublasStrsmBatched
 *   So the unlock requires a REAL batched triangular solve — this file is that
 *   (the SA-0163 stub tier was DESIGNED for exactly this on-demand promotion:
 *   cublas163_stubs.c "a consumer that calls one gets a visible error ... when
 *   SA-0164 promotes a family to the real tier"; OQ-42 "stub 族按需晋升").
 *
 * GRAY-ZONE NOTE (red line 5, reported to PM): cublasStrsmBatched /
 *   cublasStrsm_v2 were SA-0163 STUB-tier symbols (return NOT_SUPPORTED).
 *   Promoting them to REAL changes those two symbols' behaviour and removes
 *   their two C163_STUB lines from cublas163_stubs.c (duplicate-definition
 *   avoidance).  This is the sanctioned stub->real promotion path, NOT a
 *   change to any REAL-tier symbol; the default GEMM path is untouched
 *   (regression must stay green).  Full-chain verified + reported for PM.
 *
 * SCOPE (honest): fp32 ONLY (the model's UT-transform dtype).  The fp64 /
 *   complex trsm family (cublasDtrsmBatched / Ctrsm / Ztrsm / *trsm_v2) stays
 *   in the stub tier (NOT_SUPPORTED) — recorded boundary; torch's fp32
 *   solve_triangular does not touch them.  Device-pointer-mode alpha is a
 *   recorded NOT_SUPPORTED boundary (torch uses host pointer mode — SA-0163
 *   trace: 0 PointerMode calls).
 *
 * CLEAN ROOM: substitution algorithm = textbook numerical linear algebra from
 *   the public BLAS/LAPACK trsm specification; signatures/enums transcribed
 *   from the public cublas_api.h; kernel = cublas174_trsm_kernel.cu (OWN).  No
 *   official implementation observed.  No dl*, no forward, no CUDA includes.
 */
#include "cublas163_internal.h"

#include <stdio.h>
#include <stdlib.h>

/* ---- transcribed public enum TYPES (cublas_api.h:102-106) -----------------
 * cublas163_types.h (SA-0163) predates the trsm surface and does not define
 * these three; transcribed here LOCALLY (purely additive — no edit to the
 * existing types header).  C enums are int-sized in the SysV ABI, so
 * `typedef int` is ABI-faithful for these single-byte-range enums. */
typedef int cublasSideMode_t;    /* cublas_api.h:106 */
typedef int cublasFillMode_t;    /* cublas_api.h:102 */
typedef int cublasDiagType_t;    /* cublas_api.h:104 */

/* ---- transcribed public enum VALUES --------------------------------------- */
/* cublasSideMode_t (:106) */
#define C163_SIDE_LEFT   0
#define C163_SIDE_RIGHT  1
/* cublasFillMode_t (:102) */
#define C163_FILL_LOWER  0
#define C163_FILL_UPPER  1
#define C163_FILL_FULL   2
/* cublasDiagType_t (:104) */
#define C163_DIAG_NON_UNIT 0
#define C163_DIAG_UNIT     1
/* cublasOperation_t: C163_OP_N(0)/C163_OP_T(1)/C163_OP_C(2) in
 * cublas163_types.h — C (conj-transpose) == T for real fp32. */

/* ---- kernel asset (embedded cubin, OWN design) ---------------------------- */
extern const unsigned char _binary_gemm174_trsm_cubin_start[];
extern const unsigned char _binary_gemm174_trsm_cubin_end[];

#define C163_KFN_TRSM_LEFT  "c163_trsm_left_fp32"
#define C163_KFN_TRSM_RIGHT "c163_trsm_right_fp32"
#define C163_TRSM_BLOCK     256

static struct {
    int ok;
    int err;
    ocrt_module mod;
    ocrt_function left, right;
} g_trsm;
static pthread_once_t g_trsm_once = PTHREAD_ONCE_INIT;

static void g_trsm_init(void) {
    ocrt_result rc = ocrtInit();          /* idempotent (ocrt.h:58) */
    if (rc != OCRT_SUCCESS) { g_trsm.err = (int)rc; return; }
    rc = ocrtModuleLoadData(&g_trsm.mod, _binary_gemm174_trsm_cubin_start);
    if (rc == OCRT_SUCCESS) {
        rc = ocrtGetFunction(&g_trsm.left, g_trsm.mod, C163_KFN_TRSM_LEFT);
    }
    if (rc == OCRT_SUCCESS) {
        rc = ocrtGetFunction(&g_trsm.right, g_trsm.mod, C163_KFN_TRSM_RIGHT);
    }
    if (rc != OCRT_SUCCESS) {
        g_trsm.err = (int)rc;
        if (g_trsm.mod) { ocrtModuleUnload(g_trsm.mod); g_trsm.mod = NULL; }
        return;
    }
    g_trsm.ok = 1;
}

static int g_trsm_ensure(void) {
    if (!g_trsm.ok) pthread_once(&g_trsm_once, g_trsm_init);
    return g_trsm.ok;
}

/* ---- debug param log (OCRT_C163_DEBUG — the discovery instrument) --------- */
#define C163_TRSM_LOG(...)                                                    \
    do {                                                                       \
        if (getenv("OCRT_C163_DEBUG")) {                                       \
            fprintf(stderr, "C163-TRSM " __VA_ARGS__);                         \
            fputc('\n', stderr);                                               \
        }                                                                      \
    } while (0)

/* ---- snapshot the handle state trsm needs --------------------------------- */
struct c163_trsm_state {
    void *stream;
    int   pointer_mode;
};
static c163_status_t c163_trsm_snapshot(cublasHandle_t h,
                                        struct c163_trsm_state *st) {
    c163_handle_t v = c163_handle_validate(h);
    if (!v) return C163_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&v->mtx);
    st->stream = v->stream;
    st->pointer_mode = v->pointer_mode;
    pthread_mutex_unlock(&v->mtx);
    return C163_STATUS_SUCCESS;
}

/* ---- the launch (mirror cublas163_core.c c163_launch; own copy keeps the
 * change additive — no edit to the core file) -------------------------------- */
static c163_status_t c163_trsm_launch(ocrt_function fn, unsigned gx,
                                      void **params, void *stream) {
    if (!g_trsm_ensure()) {
        return (c163_status_t)(g_trsm.err ? g_trsm.err
                                          : C163_STATUS_NOT_INITIALIZED);
    }
    ocrt_result rc = ocrtThreadEnsureCtx();
    if (rc != OCRT_SUCCESS) return (c163_status_t)rc;
    ocrt_stream wrapped = NULL;
    if (stream) {
        rc = ocrtStreamBorrow(&wrapped, stream);
        if (rc != OCRT_SUCCESS) return (c163_status_t)rc;
    }
    rc = ocrtLaunchKernel(fn, gx, 1, 1, C163_TRSM_BLOCK, 1, 1, 0, wrapped,
                          params, NULL);
    if (wrapped) ocrtStreamRelease(wrapped);
    return (c163_status_t)rc;
}

/* ---- materialize a batched pointer array to HOST --------------------------
 * DISCOVERY (SA-0174, verified via cuPointerGetAttribute MEMORY_TYPE): torch's
 * at::cuda::blas::trsmBatched passes the cublasStrsmBatched/v2 pointer arrays
 * A[]/B[] as DEVICE arrays of device pointers — NOT the classic "host array of
 * device pointers" the cublas docs describe.  A host-side deref of A[b]
 * therefore SEGFAULTS (the array itself lives in device memory).  The official
 * cublas (a GPU library) reads the device array fine; a host implementation
 * must first bring the array home.
 *
 * This helper makes the array host-readable EITHER WAY (robust to both
 * conventions): if `arr` is device memory, DtoH-copy its n_entries pointers
 * into a fresh host buffer (*owned_out = that buffer, caller frees); if it is
 * already host memory (classic contract) or the query fails, return it in
 * place (*owned_out = NULL, nothing to free). */
static const void *c163_mat_ptr_array(const void *arr, size_t n_entries,
                                      void **owned_out) {
    *owned_out = NULL;
    unsigned int memType = 0;
    ocrt_result prc = ocrtPointerGetAttribute(
        2 /* CU_POINTER_ATTRIBUTE_MEMORY_TYPE */, &memType, (void *)arr);
    if (prc == OCRT_SUCCESS && memType == 2 /* CU_MEMORYTYPE_DEVICE */) {
        size_t bytes = n_entries * sizeof(void *);
        void *h = malloc(bytes);
        if (!h) return NULL;
        if (ocrtThreadEnsureCtx() != OCRT_SUCCESS) { free(h); return NULL; }
        ocrt_result mrc =
            ocrtMemcpy(h, arr, bytes, OCRT_MEMCPY_DEVICE_TO_HOST);
        if (mrc != OCRT_SUCCESS) { free(h); return NULL; }
        *owned_out = h;
        return h;
    }
    return arr;   /* host array (classic contract) — use in place */
}

/* ---- shared validation + dispatch for one (batched) trsm call ------------
 * `Aarr`/`Barr` are arrays of batchCount device pointers (v2 passes a
 * 1-element view).  Returns the first error, or SUCCESS. */
static c163_status_t c163_trsm_common(
        cublasHandle_t h, int side, int uplo, int trans, int diag,
        int m, int n, const float *alpha,
        const float *const *Aarr, int lda,
        float *const *Barr, int ldb, int batchCount) {
    struct c163_trsm_state st;
    c163_status_t rc = c163_trsm_snapshot(h, &st);
    if (rc != C163_STATUS_SUCCESS) return rc;

    /* --- validation (public BLAS trsm contract) --- */
    if (side != C163_SIDE_LEFT && side != C163_SIDE_RIGHT)
        return C163_STATUS_INVALID_VALUE;
    if (uplo != C163_FILL_LOWER && uplo != C163_FILL_UPPER)
        return C163_STATUS_INVALID_VALUE;   /* FULL is not a trsm fill mode */
    /* public CUBLAS_OP_* are N(0)/T(1)/C(2) only — C (conj-transpose) == T
     * for real fp32; C163_OP_CONJG(3) is an internal extra, NOT public. */
    if (trans != C163_OP_N && trans != C163_OP_T && trans != C163_OP_C)
        return C163_STATUS_INVALID_VALUE;
    if (diag != C163_DIAG_NON_UNIT && diag != C163_DIAG_UNIT)
        return C163_STATUS_INVALID_VALUE;
    if (m < 0 || n < 0) return C163_STATUS_INVALID_VALUE;
    if (batchCount < 0) return C163_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || batchCount == 0)
        return C163_STATUS_SUCCESS;         /* BLAS empty = no-op */
    if (!alpha) return C163_STATUS_INVALID_VALUE;
    if (st.pointer_mode == C163_POINTER_MODE_DEVICE)
        return C163_STATUS_NOT_SUPPORTED;   /* recorded boundary (torch=host) */
    /* leading dims: op(A) is m x m (side L) or n x n (side R); B is m x n */
    if (lda < (side == C163_SIDE_LEFT ? m : n) || lda < 1)
        return C163_STATUS_INVALID_VALUE;
    if (ldb < m || ldb < 1)
        return C163_STATUS_INVALID_VALUE;
    if (!Aarr || !Barr) return C163_STATUS_INVALID_VALUE;

    const float a = *alpha;                 /* host pointer mode (validated) */
    const int transA = (trans != C163_OP_N) ? 1 : 0;   /* C == T for real fp32 */
    const int unit = (diag == C163_DIAG_UNIT) ? 1 : 0;
    /* effUplo = triangular direction of op(A): trans flips lower<->upper */
    const int effUplo = transA ? (uplo == C163_FILL_LOWER ? C163_FILL_UPPER
                                                          : C163_FILL_LOWER)
                               : uplo;

    C163_TRSM_LOG("side=%d uplo=%d trans=%d diag=%d m=%d n=%d alpha=%g "
                  "lda=%d ldb=%d batch=%d -> effUplo=%d transA=%d unit=%d",
                  side, uplo, trans, diag, m, n, (double)a, lda, ldb,
                  batchCount, effUplo, transA, unit);

    if (!g_trsm_ensure()) {
        return (c163_status_t)(g_trsm.err ? g_trsm.err
                                          : C163_STATUS_NOT_INITIALIZED);
    }

    /* Materialize the pointer arrays to host (torch passes them as DEVICE
     * arrays of device pointers — see c163_mat_ptr_array; a host deref of a
     * device array segfaults).  Robust to BOTH conventions: device array ->
     * DtoH copy into a fresh host buffer; host array -> used in place. */
    void *ownA = NULL, *ownB = NULL;
    const float *const *h_A = (const float *const *)c163_mat_ptr_array(
        Aarr, (size_t)batchCount, &ownA);
    float *const *h_B = (float *const *)c163_mat_ptr_array(
        Barr, (size_t)batchCount, &ownB);
    if (!h_A || !h_B) {
        if (ownA) free(ownA);
        if (ownB) free(ownB);
        return C163_STATUS_ALLOC_FAILED;
    }
    C163_TRSM_LOG("ptr-arrays materialized: Aarr=%p(h_A=%p owned=%p) "
                  "Barr=%p(h_B=%p owned=%p)",
                  (const void *)Aarr, (const void *)h_A, ownA,
                  (const void *)Barr, (const void *)h_B, ownB);

    /* --- per-batch loop (correctness-first; batchCount launches — a single
     * strided-batched launch is a recorded perf boundary; the pointer-array
     * interface carries no stride).  Each launch solves ONE batch's triangular
     * system in place (the solution overwrites B). --- */
    for (int b = 0; b < batchCount; ++b) {
        const float *Ab = h_A[b];
        float *Bb = h_B[b];
        if (!Ab || !Bb) {
            if (ownA) free(ownA);
            if (ownB) free(ownB);
            return C163_STATUS_INVALID_VALUE;
        }
        int mm = m, nn = n, la = lda, lb = ldb;
        float al = a;
        int eu = effUplo, un = unit, ta = transA;
        const float *a_ptr = Ab;
        float *b_ptr = Bb;
        void *params[] = { &mm, &nn, &al, (void *)&a_ptr, &la,
                           (void *)&b_ptr, &lb, &eu, &un, &ta };
        c163_status_t lrc;
        if (side == C163_SIDE_LEFT) {
            unsigned gx = (unsigned)((n + C163_TRSM_BLOCK - 1) /
                                     C163_TRSM_BLOCK);
            lrc = c163_trsm_launch(g_trsm.left, gx, params, st.stream);
        } else {
            unsigned gx = (unsigned)((m + C163_TRSM_BLOCK - 1) /
                                     C163_TRSM_BLOCK);
            lrc = c163_trsm_launch(g_trsm.right, gx, params, st.stream);
        }
        if (lrc != C163_STATUS_SUCCESS) {
            if (ownA) free(ownA);
            if (ownB) free(ownB);
            return lrc;
        }
    }
    if (ownA) free(ownA);
    if (ownB) free(ownB);
    return C163_STATUS_SUCCESS;
}

/* ---- public entry points (signatures transcribed from cublas_api.h) ------- */

cublasStatus_t cublasStrsmBatched(cublasHandle_t handle,
                                  cublasSideMode_t side,
                                  cublasFillMode_t uplo,
                                  cublasOperation_t trans,
                                  cublasDiagType_t diag,
                                  int m, int n,
                                  const float *alpha,
                                  const float *const A[],
                                  int lda,
                                  float *const B[],
                                  int ldb,
                                  int batchCount) {
    return c163_trsm_common(handle, (int)side, (int)uplo, (int)trans,
                            (int)diag, m, n, alpha,
                            (const float *const *)A, lda,
                            (float *const *)B, ldb, batchCount);
}

cublasStatus_t cublasStrsm_v2(cublasHandle_t handle,
                              cublasSideMode_t side,
                              cublasFillMode_t uplo,
                              cublasOperation_t trans,
                              cublasDiagType_t diag,
                              int m, int n,
                              const float *alpha,
                              const float *A,
                              int lda,
                              float *B,
                              int ldb) {
    /* single-system view: one batch, A/B are single device pointers */
    const float *const Aarr[1] = { A };
    float *const Barr[1] = { B };
    return c163_trsm_common(handle, (int)side, (int)uplo, (int)trans,
                            (int)diag, m, n, alpha, Aarr, lda, Barr, ldb, 1);
}
