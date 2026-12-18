/*
 * cublas163_classic.c — SA-0163 compat libcublas: the CLASSIC surface.
 *
 * Exported under version node libcublas.so.13 (libcublas163.map) — the node
 * name torch's versioned relocations require (SA-0163 forensics F4:
 * cublasCreate_v2@libcublas.so.13 & co.; F5: lazy binding — symbols torch
 * references but never calls in the traced path stay unexported).
 *
 * Surface = the Stage-1-traced hot set + cheap lifecycle (taskbook: minimal
 * proof, no full-surface chase):
 *   traced compute: cublasSgemm_v2, cublasSgemmStridedBatched,
 *                   cublasGemmEx, cublasGemmStridedBatchedEx
 *   traced state:   cublasCreate_v2, cublasSetStream_v2,
 *                   cublasSetWorkspace_v2, cublasSetMathMode,
 *                   cublasGetMathMode
 *   cheap lifecycle (honest, traced-adjacent): Destroy_v2, GetStream_v2,
 *                   Set/GetPointerMode_v2, Set/GetSmCountTarget,
 *                   GetVersion_v2, SgemmEx
 *
 * Handle model: ONE struct serves classic + Lt (trace fact: torch passes
 * the cublasHandle_t pointer to cublasLt* entry points). No official handle
 * is ever touched (red line 2: no coupling, no forward, no dl*).
 *
 * Error model (SA-0160 taxonomy — these are CHECKED entry points; torch's
 * C10 wrapper consumes the status): bad handle → INVALID_VALUE; unsupported
 * combo → NOT_SUPPORTED; nothing is silently approximated.
 */
#include "cublas163_internal.h"

#include <stdlib.h>

/* ---- helpers ---------------------------------------------------------------- */

static c163_handle_t need_handle(cublasHandle_t h) {
    return c163_handle_validate(h);
}

/* snapshot the mutable state we need for a compute call (handle-locked) */
struct c163_call_state {
    void *stream;
    int   pointer_mode;
};
static c163_status_t snapshot(cublasHandle_t h, struct c163_call_state *st) {
    c163_handle_t v = need_handle(h);
    if (!v) {
        return C163_STATUS_INVALID_VALUE;
    }
    pthread_mutex_lock(&v->mtx);
    st->stream = v->stream;
    st->pointer_mode = v->pointer_mode;
    pthread_mutex_unlock(&v->mtx);
    return C163_STATUS_SUCCESS;
}

/* alpha/beta: host pointer mode serves host floats; DEVICE pointer mode is
 * a recorded boundary (torch never sets it — trace: 0 PointerMode calls). */
static c163_status_t host_scales(cublasHandle_t h, const void *alpha,
                                 const void *beta, float *al, float *be) {
    struct c163_call_state st;
    c163_status_t rc = snapshot(h, &st);
    if (rc != C163_STATUS_SUCCESS) {
        return rc;
    }
    if (st.pointer_mode == C163_POINTER_MODE_DEVICE) {
        return C163_STATUS_NOT_SUPPORTED; /* boundary, recorded */
    }
    if (alpha) *al = *(const float *)alpha; else *al = 1.0f;
    if (beta)  *be = *(const float *)beta;  else *be = 0.0f;
    return C163_STATUS_SUCCESS;
}

static int type_elemsize(int t) {
    switch (t) {
    case C163_R_32F:  return 4;
    case C163_R_16F:  return 2;
    case C163_R_16BF: return 2;
    case C163_R_64F:  return 8;
    default:          return 0;
    }
}

/* SA-0167 A/B switch (probe aid): OCRT_C163_BATCHED=0 forces the per-item
 * loop (the SA-0163 path) — the digest A/B probe uses it to prove the
 * single strided-batched launch is BIT-IDENTICAL to the loop. Default =
 * batched. Benign data race on the first read (every thread computes the
 * same value; no torn state — single int). */
static int c163_batched_env_ok(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("OCRT_C163_BATCHED");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v;
}

/* batched GEMM: SA-0167 (OQ-39) — ONE strided-batched launch covers the
 * whole batch (grid.z = batchCount; cublas163_batched_kernel.cu, own new
 * kernels derived from our own clean-room GEMM designs). Falls back to the
 * per-item loop (SA-0163 path, correctness-identical) when:
 *   - OCRT_C163_BATCHED=0 (A/B probe switch),
 *   - batchCount == 1 (already a single GEMM),
 *   - batchCount > the driver grid.z ceiling,
 *   - half types with m==1 or n==1 (the per-item GEMV path is faster for
 *     those shapes; batched GEMV is not a hot path — decode GEMV is
 *     non-batched),
 *   - c163_gemm_batched reports NOT_SUPPORTED (e.g. batched cubin failed
 *     to load — honest fallback, recorded at init).
 * The batched launch is BIT-IDENTICAL to the loop (each output element:
 * one thread, inherited arithmetic; digest A/B probe verifies). */
static c163_status_t gemm_batched_loop(
        cublasHandle_t h, int transa, int transb, int m, int n, int k,
        const void *A, int Atype, int lda, long long strideA,
        const void *B, int Btype, int ldb, long long strideB,
        const void *beta, void *C, int Ctype, int ldc, long long strideC,
        int batchCount, int compute, int algo_unused, const void *alpha) {
    (void)algo_unused; /* algo is a HINT; single-kernel dispatch */
    struct c163_call_state st;
    c163_status_t rc = snapshot(h, &st);
    if (rc != C163_STATUS_SUCCESS) return rc;
    float al, be;
    rc = host_scales(h, alpha, beta, &al, &be);
    if (rc != C163_STATUS_SUCCESS) return rc;
    if (batchCount < 0) return C163_STATUS_INVALID_VALUE;
    if (batchCount == 0) return C163_STATUS_SUCCESS; /* BLAS no-op */
    const int es = type_elemsize(Atype);
    if (!es || Atype != Btype || Atype != Ctype)
        return C163_STATUS_NOT_SUPPORTED;
    /* ---- SA-0167 fast path: single strided-batched launch ---- */
    const int half_gemv_shape =
        (Atype != C163_R_32F) && (m == 1 || n == 1);
    if (batchCount > 1 && c163_batched_env_ok() &&
        !half_gemv_shape && batchCount <= C163_GRID_Z_MAX) {
        rc = c163_gemm_batched(A, B, beta == NULL ? NULL : C, C, m, n, k,
                               lda, ldb, ldc, ldc, transa, transb, 0, 0, 0, 0,
                               al, be, strideA, strideB, strideC, batchCount,
                               Atype, Btype, Ctype, compute, st.stream);
        if (rc == C163_STATUS_SUCCESS) return C163_STATUS_SUCCESS;
        if (rc != C163_STATUS_NOT_SUPPORTED) return rc; /* real error */
        /* NOT_SUPPORTED -> fall through to the loop (recorded boundary) */
    }
    /* ---- SA-0163 path: per-item loop (fallback; correctness-identical) ---- */
    for (int i = 0; i < batchCount; ++i) {
        const char *a = (const char *)A + (size_t)i * (size_t)strideA * es;
        const char *b = (const char *)B + (size_t)i * (size_t)strideB * es;
        char *c = (char *)C + (size_t)i * (size_t)strideC * es;
        rc = c163_gemm(a, b, (beta == NULL ? NULL : (const void *)c),
                       c, m, n, k, lda, ldb, ldc, ldc, transa, transb,
                       0, 0, 0, 0, al, be, NULL, Atype, Btype, Ctype,
                       compute, st.stream);
        if (rc != C163_STATUS_SUCCESS) return rc;
    }
    return C163_STATUS_SUCCESS;
}

/* ---- lifecycle -------------------------------------------------------------- */

cublasStatus_t cublasCreate_v2(cublasHandle_t *handle) {
    if (!handle) return C163_STATUS_INVALID_VALUE;
    return c163_handle_create(handle);
}

cublasStatus_t cublasDestroy_v2(cublasHandle_t handle) {
    return c163_handle_destroy(handle);
}

cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, cudaStream_t s) {
    c163_handle_t v = need_handle(handle);
    if (!v) return C163_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&v->mtx);
    v->stream = s; /* OQ-9: cudaStream_t IS the driver CUstream — stored raw */
    pthread_mutex_unlock(&v->mtx);
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasGetStream_v2(cublasHandle_t handle, cudaStream_t *s) {
    c163_handle_t v = need_handle(handle);
    if (!v || !s) return C163_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&v->mtx);
    *s = v->stream;
    pthread_mutex_unlock(&v->mtx);
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasSetWorkspace_v2(cublasHandle_t handle, void *ws,
                                     size_t bytes) {
    c163_handle_t v = need_handle(handle);
    if (!v) return C163_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&v->mtx);
    v->workspace = ws;          /* stored; our kernels need no workspace */
    v->workspace_size = bytes;  /* (accepted, unused — recorded) */
    pthread_mutex_unlock(&v->mtx);
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode) {
    c163_handle_t v = need_handle(handle);
    if (!v) return C163_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&v->mtx);
    v->math_mode = (int)mode;
    pthread_mutex_unlock(&v->mtx);
    /* NOTE: the mode is stored and reflected; the fp32 kernel is true-fp32
     * regardless (TF32/emu modes are a recorded boundary — SA-0164). */
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasGetMathMode(cublasHandle_t handle, cublasMath_t *mode) {
    c163_handle_t v = need_handle(handle);
    if (!v || !mode) return C163_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&v->mtx);
    *mode = (cublasMath_t)v->math_mode;
    pthread_mutex_unlock(&v->mtx);
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasSetPointerMode_v2(cublasHandle_t handle,
                                       cublasPointerMode_t mode) {
    c163_handle_t v = need_handle(handle);
    if (!v) return C163_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&v->mtx);
    v->pointer_mode = (int)mode;
    pthread_mutex_unlock(&v->mtx);
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasGetPointerMode_v2(cublasHandle_t handle,
                                       cublasPointerMode_t *mode) {
    c163_handle_t v = need_handle(handle);
    if (!v || !mode) return C163_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&v->mtx);
    *mode = (cublasPointerMode_t)v->pointer_mode;
    pthread_mutex_unlock(&v->mtx);
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasSetSmCountTarget(cublasHandle_t handle, int n) {
    c163_handle_t v = need_handle(handle);
    if (!v) return C163_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&v->mtx);
    v->sm_count_target = n; /* stored; our single-kernel dispatch ignores it */
    pthread_mutex_unlock(&v->mtx);
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasGetSmCountTarget(cublasHandle_t handle, int *n) {
    c163_handle_t v = need_handle(handle);
    if (!v || !n) return C163_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&v->mtx);
    *n = v->sm_count_target;
    pthread_mutex_unlock(&v->mtx);
    return C163_STATUS_SUCCESS;
}

/* Version generation we emulate (public CUBLAS_VERSION macro, cublas_api.h
 * :82-86: 13*10000+1*100+1). torch never calls this in the traced path;
 * the value keeps version-checking consumers on a consistent generation. */
cublasStatus_t cublasGetVersion_v2(cublasHandle_t handle, int *version) {
    c163_handle_t v = need_handle(handle);
    if (!v || !version) return C163_STATUS_INVALID_VALUE;
    *version = 130101;
    return C163_STATUS_SUCCESS;
}

/* ---- compute ---------------------------------------------------------------- */

cublasStatus_t cublasSgemm_v2(cublasHandle_t handle, cublasOperation_t transa,
                              cublasOperation_t transb, int m, int n, int k,
                              const float *alpha, const float *A, int lda,
                              const float *B, int ldb, const float *beta,
                              float *C, int ldc) {
    struct c163_call_state st;
    c163_status_t rc = snapshot(handle, &st);
    if (rc != C163_STATUS_SUCCESS) return rc;
    float al, be;
    rc = host_scales(handle, alpha, beta, &al, &be);
    if (rc != C163_STATUS_SUCCESS) return rc;
    return c163_gemm(A, B, C, C, m, n, k, lda, ldb, ldc, ldc, transa,
                     transb, 0, 0, 0, 0, al, be, NULL, C163_R_32F,
                     C163_R_32F, C163_R_32F, C163_COMPUTE_32F, st.stream);
}

cublasStatus_t cublasSgemmStridedBatched(
        cublasHandle_t handle, cublasOperation_t transa,
        cublasOperation_t transb, int m, int n, int k, const float *alpha,
        const float *A, int lda, long long strideA, const float *B, int ldb,
        long long strideB, const float *beta, float *C, int ldc,
        long long strideC, int batchCount) {
    return gemm_batched_loop(handle, transa, transb, m, n, k, A, C163_R_32F,
                             lda, strideA, B, C163_R_32F, ldb, strideB,
                             beta, C, C163_R_32F, ldc, strideC, batchCount,
                             C163_COMPUTE_32F, C163_GEMM_DEFAULT, alpha);
}

cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t transa,
                            cublasOperation_t transb, int m, int n, int k,
                            const void *alpha, const void *A,
                            cudaDataType_t Atype, int lda, const void *B,
                            cudaDataType_t Btype, int ldb, const void *beta,
                            void *C, cudaDataType_t Ctype, int ldc,
                            cublasComputeType_t computeType,
                            int algo) {
    struct c163_call_state st;
    c163_status_t rc = snapshot(handle, &st);
    if (rc != C163_STATUS_SUCCESS) return rc;
    float al, be;
    rc = host_scales(handle, alpha, beta, &al, &be);
    if (rc != C163_STATUS_SUCCESS) return rc;
    /* algo: a HINT in the public contract — our single-kernel dispatch
     * accepts any value (DEFAULT/-1 included); no algo-specific paths. */
    (void)algo;
    return c163_gemm(A, B, C, C, m, n, k, lda, ldb, ldc, ldc, transa,
                     transb, 0, 0, 0, 0, al, be, NULL, (int)Atype, (int)Btype,
                     (int)Ctype, (int)computeType, st.stream);
}

cublasStatus_t cublasGemmStridedBatchedEx(
        cublasHandle_t handle, cublasOperation_t transa,
        cublasOperation_t transb, int m, int n, int k, const void *alpha,
        const void *A, cudaDataType_t Atype, int lda, long long strideA,
        const void *B, cudaDataType_t Btype, int ldb, long long strideB,
        const void *beta, void *C, cudaDataType_t Ctype, int ldc,
        long long strideC, int batchCount, cublasComputeType_t computeType,
        int algo) {
    (void)algo;
    return gemm_batched_loop(handle, transa, transb, m, n, k, A, (int)Atype,
                             lda, strideA, B, (int)Btype, ldb, strideB, beta,
                             C, (int)Ctype, ldc, strideC, batchCount,
                             (int)computeType, C163_GEMM_DEFAULT, alpha);
}

cublasStatus_t cublasSgemmEx(cublasHandle_t handle, cublasOperation_t transa,
                             cublasOperation_t transb, int m, int n, int k,
                             const void *alpha, const void *A,
                             cudaDataType_t Atype, int lda, const void *B,
                             cudaDataType_t Btype, int ldb, const void *beta,
                             void *C, cudaDataType_t Ctype, int ldc) {
    struct c163_call_state st;
    c163_status_t rc = snapshot(handle, &st);
    if (rc != C163_STATUS_SUCCESS) return rc;
    float al, be;
    rc = host_scales(handle, alpha, beta, &al, &be);
    if (rc != C163_STATUS_SUCCESS) return rc;
    /* SgemmEx carries no computeType — fp32-accumulation semantics. */
    return c163_gemm(A, B, C, C, m, n, k, lda, ldb, ldc, ldc, transa,
                     transb, 0, 0, 0, 0, al, be, NULL, (int)Atype, (int)Btype,
                     (int)Ctype, C163_COMPUTE_32F, st.stream);
}
