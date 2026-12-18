/*
 * sa0163_trace_shim.c — SA-0163 Stage-1 TRACE shim (TEST-ONLY observer).
 *
 * Purpose: answer the Stage-1 question EMPIRICALLY — which cublas / cublasLt
 * symbols does torch.matmul/mm/bmm/linear/addmm actually call on this build
 * (torch 2.14.1+cu130, RTX 4070, WSL), and with what arguments (classic
 * GemmEx vs cublasLtMatmul path, compute types, layouts, epilogues, handle
 * lifecycle)?
 *
 * Method (SA-0160 obs-shim precedent — TEST-ONLY exception to the zero-dl*
 * rule; this file is a probe, NOT product code and never ships in the
 * compat surface):
 *   LD_PRELOAD this shim next to the OFFICIAL stack. Every interposed symbol
 *   logs its call + key arguments to stderr, then FORWARDS to the official
 *   implementation resolved with dlsym(RTLD_NEXT, name) — the official wheel
 *   libs are already in the global scope (libtorch_cuda DT_NEEDED), so the
 *   forwarded call executes the real cublas and the workload runs unchanged.
 *
 * Clean-room note: signatures/enums transcribed from the PUBLIC headers
 * (cublas_api.h / cublasLt.h / library_types.h, CUDA 13.0.88) — declarations
 * only. No official implementation observed beyond its public outputs.
 *
 * Build:  gcc -std=gnu11 -O2 -fPIC -shared -o libsa0163_trace_shim.so \
 *           sa0163_trace_shim.c -ldl -pthread
 * Usage:  LD_PRELOAD=./libsa0163_trace_shim.so python sa0163_trace_workload.py
 *         (stderr = the trace; grep 'SA0163-TRACE')
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- public-type transcriptions (opaque; ABI = int / pointer) ---------- */
typedef int         cb_status_t;   /* cublasStatus_t   (cublas_api.h:89)   */
typedef void       *cb_handle_t;   /* cublasHandle_t   (cublas_api.h:237)  */
typedef void       *lt_handle_t;   /* cublasLtHandle_t (cublasLt.h:67)     */
typedef void       *lt_desc_t;     /* cublasLtMatmulDesc_t                 */
typedef void       *lt_layout_t;   /* cublasLtMatrixLayout_t               */
typedef void       *lt_pref_t;     /* cublasLtMatmulPreference_t           */
typedef void       *stream_t;      /* cudaStream_t == CUstream (OQ-9)      */

/* cublasLtMatmulAlgo_t -- semi-opaque, data[8] u64 (cublasLt.h:113-115).
 * Passed BY POINTER in AlgoInit / AlgoCheck / AlgoConfig-Set / AlgoConfig-Get
 * / Heuristic -- no by-value struct ABI concerns in this shim. */
typedef struct { uint64_t data[8]; } lt_algo_t;

/* cublasLtMatmulHeuristicResult_t (cublasLt.h:2222-2245) */
typedef struct {
    lt_algo_t   algo;
    size_t      workspaceSize;
    cb_status_t state;
    float       wavesCount;
    int         reserved[4];
} lt_heur_result_t;

/* ---- trace log ---------------------------------------------------------- */
static pthread_mutex_t g_mx = PTHREAD_MUTEX_INITIALIZER;

static void trace(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void trace(const char *fmt, ...) {
    va_list ap;
    pthread_mutex_lock(&g_mx);
    fprintf(stderr, "SA0163-TRACE ");
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    pthread_mutex_unlock(&g_mx);
}

/* ---- forwarding (TEST-ONLY: dlopen the OFFICIAL wheel libs BY PATH) -----
 * Why not dlsym(RTLD_NEXT): python dlopens libtorch_cuda (RTLD_LOCAL group),
 * so the official cublas/cublasLt are NOT in the global scope and RTLD_NEXT
 * from a preloaded shim cannot see them (measured: dlsym NULL -> the first
 * trace run aborted; sa0163_debug3/4 evidence). The shim therefore dlopens
 * the wheel libs from $SA0163_WHEEL_LIBDIR (set by the runner) and resolves
 * the real implementations from those handles. The forwarded call runs the
 * REAL official cublas, so the workload executes unchanged.
 * NOTE: this dl* usage is the SA-0160 obs-shim TEST-ONLY exception — the
 * product compat layer never does this (it implements directly on ocrt). */
static void *g_wheel_h[2]; /* 0 = libcublas.so.13, 1 = libcublasLt.so.13 */

static void *wheel_handle(int idx) {
    const char *soname = idx == 0 ? "libcublas.so.13" : "libcublasLt.so.13";
    if (!g_wheel_h[idx]) {
        char path[1024];
        const char *dir = getenv("SA0163_WHEEL_LIBDIR");
        if (!dir || !*dir) {
            fprintf(stderr, "SA0163-TRACE FATAL: SA0163_WHEEL_LIBDIR unset\n");
            abort();
        }
        snprintf(path, sizeof(path), "%s/%s", dir, soname);
        g_wheel_h[idx] = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!g_wheel_h[idx]) {
            fprintf(stderr, "SA0163-TRACE FATAL: dlopen(%s): %s\n", path,
                    dlerror());
            abort();
        }
    }
    return g_wheel_h[idx];
}

#define FWD_GET(name, idx)                                                  \
    ({                                                                     \
        static void *p_ ## name = NULL;                                    \
        if (!p_ ## name) {                                                 \
            p_ ## name = dlsym(wheel_handle(idx), #name);                  \
            if (!p_ ## name) {                                             \
                fprintf(stderr, "SA0163-TRACE FATAL: dlsym(%s) failed\n",  \
                        #name);                                            \
                abort();                                                   \
            }                                                              \
        }                                                                  \
        p_ ## name;                                                        \
    })

/* ---- recorded cublasLt descriptor state (for Matmul-time dump) ----------
 * The shim sees every SetAttribute the caller makes; we remember the key
 * ones per descriptor pointer and dump them when cublasLtMatmul runs.
 * Linear-scan table (probe-grade; workload creates a handful of descs). */
#define REC_MAX 64
typedef struct {
    void  *obj;      /* desc or layout pointer */
    int    kind;     /* 0 = matmul desc, 1 = matrix layout */
    int    attr;
    long long value; /* first 8 bytes of the attribute buffer, sign-kept */
    void  *ptr;      /* pointer-valued attrs (bias pointer etc.) */
} lt_rec_t;
static lt_rec_t g_rec[REC_MAX];
static int g_nrec = 0;

static void rec_set(void *obj, int kind, int attr, const void *buf, size_t n) {
    pthread_mutex_lock(&g_mx);
    if (g_nrec < REC_MAX) {
        lt_rec_t *r = &g_rec[g_nrec++];
        r->obj = obj; r->kind = kind; r->attr = attr;
        r->value = 0; r->ptr = NULL;
        if (buf && n >= (size_t)sizeof(long long)) {
            long long v;
            memcpy(&v, buf, sizeof(v));
            r->value = v;
        } else if (buf && n > 0) {
            long long v = 0;
            memcpy(&v, buf, n);
            r->value = v;
        }
        /* pointer-valued attrs: BIAS_POINTER(8), EPILOGUE_AUX_POINTER(11) */
        if (buf && ((kind == 0 && (attr == 8 || attr == 11))))
            r->ptr = *(void *const *)buf;
    }
    pthread_mutex_unlock(&g_mx);
}

static void rec_clear(void *obj, int kind) {
    pthread_mutex_lock(&g_mx);
    for (int i = 0; i < g_nrec; ++i) {
        if (g_rec[i].obj == obj && g_rec[i].kind == kind) {
            g_rec[i] = g_rec[--g_nrec]; /* swap-remove; probe-grade order */
            --i;
        }
    }
    pthread_mutex_unlock(&g_mx);
}

static void rec_dump(const char *tag, void *obj, int kind) {
    /* snapshot under the lock, log AFTER releasing — trace() takes g_mx too
     * (non-recursive): logging while holding it self-deadlocked the first
     * trace run at the linear_fp32 section (recorded as a pitfall). */
    lt_rec_t snap[REC_MAX];
    int nsnap = 0;
    pthread_mutex_lock(&g_mx);
    for (int i = 0; i < g_nrec; ++i) {
        const lt_rec_t *r = &g_rec[i];
        if (r->obj == obj && r->kind == kind && nsnap < REC_MAX)
            snap[nsnap++] = *r;
    }
    pthread_mutex_unlock(&g_mx);
    for (int i = 0; i < nsnap; ++i)
        trace("  %s obj=%p attr=%d value=0x%llx ptr=%p", tag, obj,
              snap[i].attr, snap[i].value, snap[i].ptr);
}

/* attr name hints for readable logs (values per public cublasLt.h) */
static const char *desc_attr_name(int a) {
    switch (a) {
    case 0: return "COMPUTE_TYPE";
    case 1: return "SCALE_TYPE";
    case 2: return "POINTER_MODE";
    case 3: return "TRANSA";
    case 4: return "TRANSB";
    case 5: return "TRANSC";
    case 6: return "FILL_MODE";
    case 7: return "EPILOGUE";
    case 8: return "BIAS_POINTER";
    case 10: return "BIAS_BATCH_STRIDE";
    case 11: return "EPILOGUE_AUX_POINTER";
    case 15: return "SM_COUNT_TARGET";
    case 25: return "FAST_ACCUM";
    case 26: return "BIAS_DATA_TYPE";
    default: return "?";
    }
}
static const char *layout_attr_name(int a) {
    switch (a) {
    case 0: return "TYPE";
    case 1: return "ORDER";
    case 2: return "ROWS";
    case 3: return "COLS";
    case 4: return "LD";
    case 5: return "BATCH_COUNT";
    case 6: return "STRIDED_BATCH_OFFSET";
    case 7: return "PLANE_OFFSET";
    case 8: return "BATCH_MODE";
    default: return "?";
    }
}
static const char *pref_attr_name(int a) {
    switch (a) {
    case 0: return "SEARCH_MODE";
    case 1: return "MAX_WORKSPACE_BYTES";
    case 3: return "REDUCTION_SCHEME_MASK";
    case 5: return "MIN_ALIGNMENT_A_BYTES";
    case 6: return "MIN_ALIGNMENT_B_BYTES";
    case 7: return "MIN_ALIGNMENT_C_BYTES";
    case 8: return "MIN_ALIGNMENT_D_BYTES";
    case 9: return "MAX_WAVES_COUNT";
    case 12: return "IMPL_MASK";
    default: return "?";
    }
}
static const char *algo_conf_attr_name(int a) {
    switch (a) {
    case 0: return "CONFIG_ID";
    case 1: return "TILE_ID";
    case 2: return "SPLITK_NUM";
    case 3: return "REDUCTION_SCHEME";
    case 4: return "CTA_SWIZZLING";
    case 5: return "CUSTOM_OPTION";
    case 6: return "STAGES_ID";
    case 7: return "INNER_SHAPE_ID";
    case 8: return "CLUSTER_SHAPE_ID";
    default: return "?";
    }
}

static void log_f2(const char *tag, const void *p) { /* host float peek */
    float f;
    memcpy(&f, p, sizeof(f));
    trace("  %s float=%g (0x%08llx)", tag, (double)f,
          (unsigned long long)*(const uint32_t *)p);
}

/* ========================================================================
 * classic cublas surface (cublas_api.h signatures)
 * ====================================================================== */

cb_status_t cublasCreate_v2(cb_handle_t *handle) {
    typedef cb_status_t (*fn_t)(cb_handle_t *);
    fn_t f = (fn_t)FWD_GET(cublasCreate_v2, 0);
    cb_status_t r = f(handle);
    trace("cublasCreate_v2 -> %d handle=%p", r, handle ? *handle : NULL);
    return r;
}

cb_status_t cublasDestroy_v2(cb_handle_t handle) {
    typedef cb_status_t (*fn_t)(cb_handle_t);
    fn_t f = (fn_t)FWD_GET(cublasDestroy_v2, 0);
    cb_status_t r = f(handle);
    trace("cublasDestroy_v2 handle=%p -> %d", handle, r);
    return r;
}

cb_status_t cublasSetStream_v2(cb_handle_t handle, stream_t s) {
    typedef cb_status_t (*fn_t)(cb_handle_t, stream_t);
    fn_t f = (fn_t)FWD_GET(cublasSetStream_v2, 0);
    cb_status_t r = f(handle, s);
    trace("cublasSetStream_v2 handle=%p stream=%p -> %d", handle, s, r);
    return r;
}

cb_status_t cublasGetStream_v2(cb_handle_t handle, stream_t *s) {
    typedef cb_status_t (*fn_t)(cb_handle_t, stream_t *);
    fn_t f = (fn_t)FWD_GET(cublasGetStream_v2, 0);
    cb_status_t r = f(handle, s);
    trace("cublasGetStream_v2 handle=%p -> %d stream=%p", handle, r,
          s ? *s : NULL);
    return r;
}

cb_status_t cublasSetWorkspace_v2(cb_handle_t handle, void *ws, size_t n) {
    typedef cb_status_t (*fn_t)(cb_handle_t, void *, size_t);
    fn_t f = (fn_t)FWD_GET(cublasSetWorkspace_v2, 0);
    cb_status_t r = f(handle, ws, n);
    trace("cublasSetWorkspace_v2 handle=%p ws=%p bytes=%zu -> %d", handle,
          ws, n, r);
    return r;
}

cb_status_t cublasSetMathMode(cb_handle_t handle, int mode) {
    typedef cb_status_t (*fn_t)(cb_handle_t, int);
    fn_t f = (fn_t)FWD_GET(cublasSetMathMode, 0);
    cb_status_t r = f(handle, mode);
    trace("cublasSetMathMode handle=%p mode=%d -> %d", handle, mode, r);
    return r;
}

cb_status_t cublasGetMathMode(cb_handle_t handle, int *mode) {
    typedef cb_status_t (*fn_t)(cb_handle_t, int *);
    fn_t f = (fn_t)FWD_GET(cublasGetMathMode, 0);
    cb_status_t r = f(handle, mode);
    trace("cublasGetMathMode handle=%p -> %d mode=%d", handle, r,
          mode ? *mode : -1);
    return r;
}

cb_status_t cublasSetPointerMode_v2(cb_handle_t handle, int mode) {
    typedef cb_status_t (*fn_t)(cb_handle_t, int);
    fn_t f = (fn_t)FWD_GET(cublasSetPointerMode_v2, 0);
    cb_status_t r = f(handle, mode);
    trace("cublasSetPointerMode_v2 handle=%p mode=%d -> %d", handle, mode, r);
    return r;
}

cb_status_t cublasGetPointerMode_v2(cb_handle_t handle, int *mode) {
    typedef cb_status_t (*fn_t)(cb_handle_t, int *);
    fn_t f = (fn_t)FWD_GET(cublasGetPointerMode_v2, 0);
    cb_status_t r = f(handle, mode);
    trace("cublasGetPointerMode_v2 handle=%p -> %d mode=%d", handle, r,
          mode ? *mode : -1);
    return r;
}

cb_status_t cublasSetSmCountTarget(cb_handle_t handle, int n) {
    typedef cb_status_t (*fn_t)(cb_handle_t, int);
    fn_t f = (fn_t)FWD_GET(cublasSetSmCountTarget, 0);
    cb_status_t r = f(handle, n);
    trace("cublasSetSmCountTarget handle=%p n=%d -> %d", handle, n, r);
    return r;
}

cb_status_t cublasGetSmCountTarget(cb_handle_t handle, int *n) {
    typedef cb_status_t (*fn_t)(cb_handle_t, int *);
    fn_t f = (fn_t)FWD_GET(cublasGetSmCountTarget, 0);
    cb_status_t r = f(handle, n);
    trace("cublasGetSmCountTarget handle=%p -> %d n=%d", handle, r,
          n ? *n : -1);
    return r;
}

cb_status_t cublasGetVersion_v2(cb_handle_t handle, int *version) {
    typedef cb_status_t (*fn_t)(cb_handle_t, int *);
    fn_t f = (fn_t)FWD_GET(cublasGetVersion_v2, 0);
    cb_status_t r = f(handle, version);
    trace("cublasGetVersion_v2 handle=%p -> %d version=%d", handle, r,
          version ? *version : -1);
    return r;
}

cb_status_t cublasGemmEx(cb_handle_t handle, int transa, int transb, int m,
                         int n, int k, const void *alpha, const void *A,
                         int Atype, int lda, const void *B, int Btype,
                         int ldb, const void *beta, void *C, int Ctype,
                         int ldc, int computeType, int algo) {
    typedef cb_status_t (*fn_t)(cb_handle_t, int, int, int, int, int,
                                const void *, const void *, int, int,
                                const void *, int, int, const void *, void *,
                                int, int, int, int);
    fn_t f = (fn_t)FWD_GET(cublasGemmEx, 0);
    trace("cublasGemmEx handle=%p transa=%d transb=%d m=%d n=%d k=%d "
          "A=%p(Atype=%d,lda=%d) B=%p(Btype=%d,ldb=%d) C=%p(Ctype=%d,ldc=%d) "
          "compute=%d algo=%d",
          handle, transa, transb, m, n, k, A, Atype, lda, B, Btype, ldb, C,
          Ctype, ldc, computeType, algo);
    if (alpha) log_f2("alpha", alpha);
    if (beta)  log_f2("beta", beta);
    cb_status_t r = f(handle, transa, transb, m, n, k, alpha, A, Atype, lda,
                      B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo);
    trace("cublasGemmEx -> %d", r);
    return r;
}

cb_status_t cublasGemmStridedBatchedEx(
        cb_handle_t handle, int transa, int transb, int m, int n, int k,
        const void *alpha, const void *A, int Atype, int lda,
        long long strideA, const void *B, int Btype, int ldb,
        long long strideB, const void *beta, void *C, int Ctype, int ldc,
        long long strideC, int batchCount, int computeType, int algo) {
    typedef cb_status_t (*fn_t)(cb_handle_t, int, int, int, int, int,
                                const void *, const void *, int, int,
                                long long, const void *, int, int, long long,
                                const void *, void *, int, int, long long,
                                int, int, int);
    fn_t f = (fn_t)FWD_GET(cublasGemmStridedBatchedEx, 0);
    trace("cublasGemmStridedBatchedEx handle=%p transa=%d transb=%d m=%d "
          "n=%d k=%d A=%p(Atype=%d,lda=%d,sA=%lld) B=%p(Btype=%d,ldb=%d,"
          "sB=%lld) C=%p(Ctype=%d,ldc=%d,sC=%lld) batch=%d compute=%d "
          "algo=%d",
          handle, transa, transb, m, n, k, A, Atype, lda, strideA, B, Btype,
          ldb, strideB, C, Ctype, ldc, strideC, batchCount, computeType,
          algo);
    if (alpha) log_f2("alpha", alpha);
    if (beta)  log_f2("beta", beta);
    cb_status_t r = f(handle, transa, transb, m, n, k, alpha, A, Atype, lda,
                      strideA, B, Btype, ldb, strideB, beta, C, Ctype, ldc,
                      strideC, batchCount, computeType, algo);
    trace("cublasGemmStridedBatchedEx -> %d", r);
    return r;
}

cb_status_t cublasSgemm_v2(cb_handle_t handle, int transa, int transb, int m,
                           int n, int k, const float *alpha, const float *A,
                           int lda, const float *B, int ldb,
                           const float *beta, float *C, int ldc) {
    typedef cb_status_t (*fn_t)(cb_handle_t, int, int, int, int, int,
                                const float *, const float *, int,
                                const float *, int, const float *, float *,
                                int);
    fn_t f = (fn_t)FWD_GET(cublasSgemm_v2, 0);
    trace("cublasSgemm_v2 handle=%p transa=%d transb=%d m=%d n=%d k=%d "
          "lda=%d ldb=%d ldc=%d A=%p B=%p C=%p alpha=%g beta=%g",
          handle, transa, transb, m, n, k, lda, ldb, ldc, (void *)A,
          (void *)B, (void *)C, alpha ? (double)*alpha : 0.0,
          beta ? (double)*beta : 0.0);
    cb_status_t r = f(handle, transa, transb, m, n, k, alpha, A, lda, B,
                      ldb, beta, C, ldc);
    trace("cublasSgemm_v2 -> %d", r);
    return r;
}

cb_status_t cublasSgemmStridedBatched(
        cb_handle_t handle, int transa, int transb, int m, int n, int k,
        const float *alpha, const float *A, int lda, long long strideA,
        const float *B, int ldb, long long strideB, const float *beta,
        float *C, int ldc, long long strideC, int batchCount) {
    typedef cb_status_t (*fn_t)(cb_handle_t, int, int, int, int, int,
                                const float *, const float *, int, long long,
                                const float *, int, long long, const float *,
                                float *, int, long long, int);
    fn_t f = (fn_t)FWD_GET(cublasSgemmStridedBatched, 0);
    trace("cublasSgemmStridedBatched handle=%p transa=%d transb=%d m=%d "
          "n=%d k=%d lda=%d sA=%lld ldb=%d sB=%lld ldc=%d sC=%lld batch=%d "
          "alpha=%g beta=%g",
          handle, transa, transb, m, n, k, lda, strideA, ldb, strideB, ldc,
          strideC, batchCount, alpha ? (double)*alpha : 0.0,
          beta ? (double)*beta : 0.0);
    cb_status_t r = f(handle, transa, transb, m, n, k, alpha, A, lda,
                      strideA, B, ldb, strideB, beta, C, ldc, strideC,
                      batchCount);
    trace("cublasSgemmStridedBatched -> %d", r);
    return r;
}

cb_status_t cublasSgemmEx(cb_handle_t handle, int transa, int transb, int m,
                          int n, int k, const void *alpha, const void *A,
                          int Atype, int lda, const void *B, int Btype,
                          int ldb, const void *beta, void *C, int Ctype,
                          int ldc) {
    typedef cb_status_t (*fn_t)(cb_handle_t, int, int, int, int, int,
                                const void *, const void *, int, int,
                                const void *, int, int, const void *, void *,
                                int, int);
    fn_t f = (fn_t)FWD_GET(cublasSgemmEx, 0);
    trace("cublasSgemmEx handle=%p transa=%d transb=%d m=%d n=%d k=%d "
          "Atype=%d lda=%d Btype=%d ldb=%d Ctype=%d ldc=%d",
          handle, transa, transb, m, n, k, Atype, lda, Btype, ldb, Ctype,
          ldc);
    cb_status_t r = f(handle, transa, transb, m, n, k, alpha, A, Atype, lda,
                      B, Btype, ldb, beta, C, Ctype, ldc);
    trace("cublasSgemmEx -> %d", r);
    return r;
}

/* ========================================================================
 * cublasLt surface (cublasLt.h signatures)
 * ====================================================================== */

cb_status_t cublasLtCreate(lt_handle_t *h) {
    typedef cb_status_t (*fn_t)(lt_handle_t *);
    fn_t f = (fn_t)FWD_GET(cublasLtCreate, 1);
    cb_status_t r = f(h);
    trace("cublasLtCreate -> %d handle=%p", r, h ? *h : NULL);
    return r;
}

cb_status_t cublasLtDestroy(lt_handle_t h) {
    typedef cb_status_t (*fn_t)(lt_handle_t);
    fn_t f = (fn_t)FWD_GET(cublasLtDestroy, 1);
    cb_status_t r = f(h);
    trace("cublasLtDestroy handle=%p -> %d", h, r);
    return r;
}

size_t cublasLtGetVersion(void) {
    typedef size_t (*fn_t)(void);
    fn_t f = (fn_t)FWD_GET(cublasLtGetVersion, 1);
    size_t v = f();
    trace("cublasLtGetVersion -> %zu", v);
    return v;
}

cb_status_t cublasLtMatmulDescCreate(lt_desc_t *d, int computeType,
                                     int scaleType) {
    typedef cb_status_t (*fn_t)(lt_desc_t *, int, int);
    fn_t f = (fn_t)FWD_GET(cublasLtMatmulDescCreate, 1);
    cb_status_t r = f(d, computeType, scaleType);
    trace("cublasLtMatmulDescCreate -> %d desc=%p compute=%d scale=%d", r,
          d ? *d : NULL, computeType, scaleType);
    return r;
}

cb_status_t cublasLtMatmulDescDestroy(lt_desc_t d) {
    typedef cb_status_t (*fn_t)(lt_desc_t);
    fn_t f = (fn_t)FWD_GET(cublasLtMatmulDescDestroy, 1);
    cb_status_t r = f(d);
    trace("cublasLtMatmulDescDestroy desc=%p -> %d", d, r);
    rec_clear(d, 0);
    return r;
}

cb_status_t cublasLtMatmulDescSetAttribute(lt_desc_t d, int attr,
                                           const void *buf, size_t n) {
    typedef cb_status_t (*fn_t)(lt_desc_t, int, const void *, size_t);
    fn_t f = (fn_t)FWD_GET(cublasLtMatmulDescSetAttribute, 1);
    cb_status_t r = f(d, attr, buf, n);
    trace("cublasLtMatmulDescSetAttribute desc=%p attr=%d(%s) n=%zu -> %d",
          d, attr, desc_attr_name(attr), n, r);
    rec_set(d, 0, attr, buf, n);
    return r;
}

cb_status_t cublasLtMatmulDescGetAttribute(lt_desc_t d, int attr, void *buf,
                                           size_t n, size_t *written) {
    typedef cb_status_t (*fn_t)(lt_desc_t, int, void *, size_t, size_t *);
    fn_t f = (fn_t)FWD_GET(cublasLtMatmulDescGetAttribute, 1);
    cb_status_t r = f(d, attr, buf, n, written);
    trace("cublasLtMatmulDescGetAttribute desc=%p attr=%d(%s) -> %d", d,
          attr, desc_attr_name(attr), r);
    return r;
}

cb_status_t cublasLtMatrixLayoutCreate(lt_layout_t *l, int type,
                                       uint64_t rows, uint64_t cols,
                                       int64_t ld) {
    typedef cb_status_t (*fn_t)(lt_layout_t *, int, uint64_t, uint64_t,
                                int64_t);
    fn_t f = (fn_t)FWD_GET(cublasLtMatrixLayoutCreate, 1);
    cb_status_t r = f(l, type, rows, cols, ld);
    trace("cublasLtMatrixLayoutCreate -> %d layout=%p type=%d rows=%llu "
          "cols=%llu ld=%lld",
          r, l ? *l : NULL, type, (unsigned long long)rows,
          (unsigned long long)cols, (long long)ld);
    return r;
}

cb_status_t cublasLtMatrixLayoutDestroy(lt_layout_t l) {
    typedef cb_status_t (*fn_t)(lt_layout_t);
    fn_t f = (fn_t)FWD_GET(cublasLtMatrixLayoutDestroy, 1);
    cb_status_t r = f(l);
    trace("cublasLtMatrixLayoutDestroy layout=%p -> %d", l, r);
    rec_clear(l, 1);
    return r;
}

cb_status_t cublasLtMatrixLayoutSetAttribute(lt_layout_t l, int attr,
                                             const void *buf, size_t n) {
    typedef cb_status_t (*fn_t)(lt_layout_t, int, const void *, size_t);
    fn_t f = (fn_t)FWD_GET(cublasLtMatrixLayoutSetAttribute, 1);
    cb_status_t r = f(l, attr, buf, n);
    trace("cublasLtMatrixLayoutSetAttribute layout=%p attr=%d(%s) n=%zu "
          "-> %d",
          l, attr, layout_attr_name(attr), n, r);
    rec_set(l, 1, attr, buf, n);
    return r;
}

cb_status_t cublasLtMatrixLayoutGetAttribute(lt_layout_t l, int attr,
                                             void *buf, size_t n,
                                             size_t *written) {
    typedef cb_status_t (*fn_t)(lt_layout_t, int, void *, size_t, size_t *);
    fn_t f = (fn_t)FWD_GET(cublasLtMatrixLayoutGetAttribute, 1);
    cb_status_t r = f(l, attr, buf, n, written);
    trace("cublasLtMatrixLayoutGetAttribute layout=%p attr=%d(%s) -> %d", l,
          attr, layout_attr_name(attr), r);
    return r;
}

cb_status_t cublasLtMatmulPreferenceCreate(lt_pref_t *p) {
    typedef cb_status_t (*fn_t)(lt_pref_t *);
    fn_t f = (fn_t)FWD_GET(cublasLtMatmulPreferenceCreate, 1);
    cb_status_t r = f(p);
    trace("cublasLtMatmulPreferenceCreate -> %d pref=%p", r, p ? *p : NULL);
    return r;
}

cb_status_t cublasLtMatmulPreferenceDestroy(lt_pref_t p) {
    typedef cb_status_t (*fn_t)(lt_pref_t);
    fn_t f = (fn_t)FWD_GET(cublasLtMatmulPreferenceDestroy, 1);
    cb_status_t r = f(p);
    trace("cublasLtMatmulPreferenceDestroy pref=%p -> %d", p, r);
    return r;
}

cb_status_t cublasLtMatmulPreferenceSetAttribute(lt_pref_t p, int attr,
                                                 const void *buf, size_t n) {
    typedef cb_status_t (*fn_t)(lt_pref_t, int, const void *, size_t);
    fn_t f = (fn_t)FWD_GET(cublasLtMatmulPreferenceSetAttribute, 1);
    cb_status_t r = f(p, attr, buf, n);
    trace("cublasLtMatmulPreferenceSetAttribute pref=%p attr=%d(%s) n=%zu "
          "-> %d",
          p, attr, pref_attr_name(attr), n, r);
    return r;
}

cb_status_t cublasLtMatmulPreferenceGetAttribute(lt_pref_t p, int attr,
                                                 void *buf, size_t n,
                                                 size_t *written) {
    typedef cb_status_t (*fn_t)(lt_pref_t, int, void *, size_t, size_t *);
    fn_t f = (fn_t)FWD_GET(cublasLtMatmulPreferenceGetAttribute, 1);
    cb_status_t r = f(p, attr, buf, n, written);
    trace("cublasLtMatmulPreferenceGetAttribute pref=%p attr=%d(%s) -> %d",
          p, attr, pref_attr_name(attr), r);
    return r;
}

cb_status_t cublasLtMatmulAlgoInit(lt_handle_t h, int computeType,
                                   int scaleType, int Atype, int Btype,
                                   int Ctype, int Dtype, int algoId,
                                   lt_algo_t *algo) {
    typedef cb_status_t (*fn_t)(lt_handle_t, int, int, int, int, int, int,
                                int, lt_algo_t *);
    fn_t f = (fn_t)FWD_GET(cublasLtMatmulAlgoInit, 1);
    cb_status_t r = f(h, computeType, scaleType, Atype, Btype, Ctype, Dtype,
                      algoId, algo);
    trace("cublasLtMatmulAlgoInit -> %d compute=%d scale=%d A=%d B=%d "
          "C=%d D=%d algoId=%d algo.data0=0x%llx",
          r, computeType, scaleType, Atype, Btype, Ctype, Dtype, algoId,
          algo ? (unsigned long long)algo->data[0] : 0ull);
    return r;
}

cb_status_t cublasLtMatmulAlgoCheck(lt_handle_t h, lt_desc_t d,
                                    lt_layout_t Al, lt_layout_t Bl,
                                    lt_layout_t Cl, lt_layout_t Dl,
                                    const lt_algo_t *algo,
                                    lt_heur_result_t *result) {
    typedef cb_status_t (*fn_t)(lt_handle_t, lt_desc_t, lt_layout_t,
                                lt_layout_t, lt_layout_t, lt_layout_t,
                                const lt_algo_t *, lt_heur_result_t *);
    fn_t f = (fn_t)FWD_GET(cublasLtMatmulAlgoCheck, 1);
    cb_status_t r = f(h, d, Al, Bl, Cl, Dl, algo, result);
    trace("cublasLtMatmulAlgoCheck -> %d ws=%zu state=%d waves=%g", r,
          result ? result->workspaceSize : 0,
          result ? (int)result->state : -1,
          result ? (double)result->wavesCount : -1.0);
    return r;
}

cb_status_t cublasLtMatmulAlgoConfigSetAttribute(lt_algo_t *algo, int attr,
                                                 const void *buf, size_t n) {
    typedef cb_status_t (*fn_t)(lt_algo_t *, int, const void *, size_t);
    fn_t f = (fn_t)FWD_GET(cublasLtMatmulAlgoConfigSetAttribute, 1);
    cb_status_t r = f(algo, attr, buf, n);
    trace("cublasLtMatmulAlgoConfigSetAttribute attr=%d(%s) n=%zu -> %d",
          attr, algo_conf_attr_name(attr), n, r);
    return r;
}

cb_status_t cublasLtMatmulAlgoConfigGetAttribute(const lt_algo_t *algo,
                                                 int attr, void *buf,
                                                 size_t n, size_t *written) {
    typedef cb_status_t (*fn_t)(const lt_algo_t *, int, void *, size_t,
                                size_t *);
    fn_t f = (fn_t)FWD_GET(cublasLtMatmulAlgoConfigGetAttribute, 1);
    cb_status_t r = f(algo, attr, buf, n, written);
    trace("cublasLtMatmulAlgoConfigGetAttribute attr=%d(%s) -> %d", attr,
          algo_conf_attr_name(attr), r);
    return r;
}

cb_status_t cublasLtMatmulAlgoGetHeuristic(
        lt_handle_t h, lt_desc_t d, lt_layout_t Al, lt_layout_t Bl,
        lt_layout_t Cl, lt_layout_t Dl, lt_pref_t pref, int requestedCount,
        lt_heur_result_t *results, int *returnCount) {
    typedef cb_status_t (*fn_t)(lt_handle_t, lt_desc_t, lt_layout_t,
                                lt_layout_t, lt_layout_t, lt_layout_t,
                                lt_pref_t, int, lt_heur_result_t *, int *);
    fn_t f = (fn_t)FWD_GET(cublasLtMatmulAlgoGetHeuristic, 1);
    cb_status_t r = f(h, d, Al, Bl, Cl, Dl, pref, requestedCount, results,
                      returnCount);
    trace("cublasLtMatmulAlgoGetHeuristic requested=%d -> %d returned=%d",
          requestedCount, r, returnCount ? *returnCount : -1);
    if (r == 0 && results && returnCount) {
        for (int i = 0; i < *returnCount && i < 4; ++i)
            trace("  heur[%d] ws=%zu state=%d waves=%g algo0=0x%llx", i,
                  results[i].workspaceSize, (int)results[i].state,
                  (double)results[i].wavesCount,
                  (unsigned long long)results[i].algo.data[0]);
    }
    return r;
}

cb_status_t cublasLtMatmul(lt_handle_t h, lt_desc_t d, const void *alpha,
                           const void *A, lt_layout_t Al, const void *B,
                           lt_layout_t Bl, const void *beta, const void *C,
                           lt_layout_t Cl, void *D, lt_layout_t Dl,
                           const lt_algo_t *algo, void *ws, size_t wsBytes,
                           stream_t stream) {
    typedef cb_status_t (*fn_t)(lt_handle_t, lt_desc_t, const void *,
                                const void *, lt_layout_t, const void *,
                                lt_layout_t, const void *, const void *,
                                lt_layout_t, void *, lt_layout_t,
                                const lt_algo_t *, void *, size_t, stream_t);
    fn_t f = (fn_t)FWD_GET(cublasLtMatmul, 1);
    trace("cublasLtMatmul handle=%p desc=%p A=%p Adesc=%p B=%p Bdesc=%p "
          "C=%p Cdesc=%p D=%p Ddesc=%p ws=%p wsBytes=%zu stream=%p "
          "algo0=0x%llx",
          h, d, A, (void *)Al, B, (void *)Bl, C, (void *)Cl, D, (void *)Dl,
          ws, wsBytes, stream,
          algo ? (unsigned long long)algo->data[0] : 0ull);
    if (alpha) log_f2("alpha", alpha);
    if (beta)  log_f2("beta", beta);
    rec_dump("desc-attr", d, 0);
    rec_dump("Adesc-attr", Al, 1);
    rec_dump("Bdesc-attr", Bl, 1);
    rec_dump("Cdesc-attr", Cl, 1);
    rec_dump("Ddesc-attr", Dl, 1);
    cb_status_t r = f(h, d, alpha, A, Al, B, Bl, beta, C, Cl, D, Dl, algo,
                      ws, wsBytes, stream);
    trace("cublasLtMatmul -> %d", r);
    return r;
}
