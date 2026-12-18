/*
 * ocrt_oq_probe.c — SA-0157 pre-experiment probe: OQ-9 (handle identity)
 * + OQ-12 (thread model) + sticky last-error semantics nail-down.
 *
 * ⚠ TEST-ONLY OBSERVER — NOT part of the foundation.
 *   Deliberately links the official libcudart (to observe official runtime
 *   behavior) AND dlopens libcuda.so.1 (to observe official driver
 *   behavior with runtime-created handles). Both are observation channels
 *   (AGENTS.md §6); nothing here is foundation code.
 *
 * Questions answered (record in docs/understanding/compat/mem.md):
 *   OQ-9 : is cudaStream_t the same handle as CUstream? cudaEvent_t ≟
 *          CUevent? (header evidence: driver_types.h:2998/3003 typedef the
 *          runtime handles AS the driver struct pointers; this probe tests
 *          it at RUNTIME by cross-API acceptance.)
 *   OQ-12: is the current context per-thread? does the official runtime
 *          lazily bind the primary context per thread? what is the
 *          driver-only per-thread binding pattern?
 *   OQ-4 : exact sticky last-error semantics of the official runtime
 *          (which calls record; Get resets / Peek doesn't; per-thread
 *          isolation; does a success clear?).
 *
 * Exit code 0 = probe completed. Results are RECORDED; only the
 * handle-identity axes carry hard expectations (reject-vs-accept).
 */
#include <cuda_runtime.h>

#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- minimal driver table (TEST-ONLY; explicit versioned names per
 * pitfall ⑥ — every name below verified against `nm -D libcuda.so.1`
 * and the public cuda.h alias table on CUDA 13, 2026-12-18) ---- */
typedef int drv_result;
typedef int drv_device;

typedef drv_result (*fn_cuInit)(unsigned);
typedef drv_result (*fn_cuCtxGetCurrent)(void **pctx);
typedef drv_result (*fn_cuCtxSetCurrent)(void *ctx);
typedef drv_result (*fn_cuDeviceGet)(drv_device *dev, int ordinal);
typedef drv_result (*fn_cuDevicePrimaryCtxRetain)(void **pctx, drv_device dev);
typedef drv_result (*fn_cuDevicePrimaryCtxRelease_v2)(drv_device dev);
typedef drv_result (*fn_cuStreamCreate)(void **phStream, unsigned flags);
typedef drv_result (*fn_cuStreamDestroy_v2)(void *hStream);
typedef drv_result (*fn_cuStreamSynchronize)(void *hStream);
typedef drv_result (*fn_cuStreamQuery)(void *hStream);
typedef drv_result (*fn_cuEventCreate)(void **phEvent, unsigned flags);
typedef drv_result (*fn_cuEventRecord)(void *hEvent, void *hStream);
typedef drv_result (*fn_cuEventSynchronize)(void *hEvent);
typedef drv_result (*fn_cuEventQuery)(void *hEvent);
typedef drv_result (*fn_cuEventDestroy_v2)(void *hEvent);
typedef drv_result (*fn_cuPointerGetAttribute)(void *data, int attribute,
                                               uintptr_t ptr);

static struct {
    void *h;
    fn_cuInit cuInit;
    fn_cuCtxGetCurrent cuCtxGetCurrent;
    fn_cuCtxSetCurrent cuCtxSetCurrent;
    fn_cuDeviceGet cuDeviceGet;
    fn_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain;
    fn_cuDevicePrimaryCtxRelease_v2 cuDevicePrimaryCtxRelease_v2;
    fn_cuStreamCreate cuStreamCreate;
    fn_cuStreamDestroy_v2 cuStreamDestroy_v2;
    fn_cuStreamSynchronize cuStreamSynchronize;
    fn_cuStreamQuery cuStreamQuery;
    fn_cuEventCreate cuEventCreate;
    fn_cuEventRecord cuEventRecord;
    fn_cuEventSynchronize cuEventSynchronize;
    fn_cuEventQuery cuEventQuery;
    fn_cuEventDestroy_v2 cuEventDestroy_v2;
    fn_cuPointerGetAttribute cuPointerGetAttribute;
} D;

static int drv_load(void)
{
    static const char *names[] = {
        "cuInit", "cuCtxGetCurrent", "cuCtxSetCurrent", "cuDeviceGet",
        "cuDevicePrimaryCtxRetain", "cuDevicePrimaryCtxRelease_v2",
        "cuStreamCreate", "cuStreamDestroy_v2", "cuStreamSynchronize",
        "cuStreamQuery", "cuEventCreate", "cuEventRecord",
        "cuEventSynchronize", "cuEventQuery", "cuEventDestroy_v2",
        "cuPointerGetAttribute", /* base name verified: nm -D shows base
                                  * only, no _v2 (cuda.h:14357) */
    };
    void **slots[] = {
        (void **)&D.cuInit, (void **)&D.cuCtxGetCurrent,
        (void **)&D.cuCtxSetCurrent, (void **)&D.cuDeviceGet,
        (void **)&D.cuDevicePrimaryCtxRetain,
        (void **)&D.cuDevicePrimaryCtxRelease_v2,
        (void **)&D.cuStreamCreate, (void **)&D.cuStreamDestroy_v2,
        (void **)&D.cuStreamSynchronize, (void **)&D.cuStreamQuery,
        (void **)&D.cuEventCreate, (void **)&D.cuEventRecord,
        (void **)&D.cuEventSynchronize, (void **)&D.cuEventQuery,
        (void **)&D.cuEventDestroy_v2, (void **)&D.cuPointerGetAttribute,
    };
    const char *paths[] = { "libcuda.so.1", "/usr/lib/wsl/lib/libcuda.so.1" };

    for (size_t p = 0; p < sizeof(paths) / sizeof(paths[0]); p++) {
        D.h = dlopen(paths[p], RTLD_LAZY | RTLD_LOCAL);
        if (D.h == NULL) continue;
        int ok = 1;
        for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
            *slots[i] = dlsym(D.h, names[i]);
            if (*slots[i] == NULL) {
                fprintf(stderr, "oq_probe: missing driver symbol %s\n", names[i]);
                ok = 0;
                break;
            }
        }
        if (ok) return 0;
        dlclose(D.h);
        D.h = NULL;
    }
    return -1;
}

#define INFO(...)  do { printf("  "); printf(__VA_ARGS__); printf("\n"); fflush(stdout); } while (0)

static int g_identity_fails = 0;

/* Handle-identity axis: driver/runtime must ACCEPT the foreign handle.
 * Rejection would show up as an error code (e.g. 400 INVALID_HANDLE). */
static void check_accepted(const char *axis, int code, int expect_success)
{
    int ok = expect_success ? (code == 0) : (code != 0);
    if (!ok) g_identity_fails++;
    INFO("%-58s code=%-4d %s", axis, code, ok ? "ACCEPTED" : "**REJECTED**");
}

/* ---- OQ-12 / sticky thread-body data --------------------------------- */
static void *g_thread_ctx_before;   /* cuCtxGetCurrent result, thread start */
static int  g_thread_malloc_ret;    /* cudaMalloc result in thread          */
static void *g_thread_ctx_after;    /* cuCtxGetCurrent after cudaMalloc     */
static int  g_thread_peek_after_err;/* PeekAtLastError inside thread        */
static int  g_thread_main_peek;     /* main-thread Peek while thread errs   */

static void *thread_ctx_probe(void *arg)
{
    (void)arg;
    void *cur = (void *)1;
    drv_result r;

    /* OQ-12b: fresh thread, no CUDA call yet — is a current context
     * inherited? (expect: NULL — per-thread state) */
    r = D.cuCtxGetCurrent(&cur);
    INFO("[OQ-12b] thread cuCtxGetCurrent: r=%d cur=%s", r,
         cur == NULL ? "NULL" : "non-NULL");
    g_thread_ctx_before = cur;

    /* OQ-12c: official runtime call inside the thread — does it
     * lazily bind a current context? (expect: yes, the primary ctx) */
    {
        void *p = NULL;
        cudaError_t e = cudaMalloc(&p, 1024);
        g_thread_malloc_ret = (int)e;
        INFO("[OQ-12c] thread cudaMalloc(1024): ret=%d", (int)e);
        if (e == cudaSuccess && p != NULL) cudaFree(p);

        cur = (void *)1;
        r = D.cuCtxGetCurrent(&cur);
        INFO("[OQ-12c] thread cuCtxGetCurrent after cudaMalloc: r=%d cur=%s",
             r, cur == NULL ? "NULL" : "non-NULL");
        g_thread_ctx_after = cur;
    }

    /* OQ-12d: driver-only per-thread binding pattern (the design the
     * compat thread model will use): retain primary + set current →
     * current non-NULL; set NULL → current NULL again. */
    {
        drv_device dev;
        void *prim = NULL, *cur2 = (void *)1;
        D.cuDeviceGet(&dev, 0);
        r = D.cuDevicePrimaryCtxRetain(&prim, dev);
        INFO("[OQ-12d] thread retain primary: r=%d prim=%s", r,
             prim == NULL ? "NULL" : "non-NULL");
        r = D.cuCtxSetCurrent(prim);
        INFO("[OQ-12d] thread set current:    r=%d", r);
        cur2 = (void *)1;
        D.cuCtxGetCurrent(&cur2);
        INFO("[OQ-12d] thread current now:    %s",
             cur2 == NULL ? "NULL" : "non-NULL");
        D.cuCtxSetCurrent(NULL);
        cur2 = (void *)1;
        D.cuCtxGetCurrent(&cur2);
        INFO("[OQ-12d] thread after set NULL: %s",
             cur2 == NULL ? "NULL" : "non-NULL");
        D.cuDevicePrimaryCtxRelease_v2(dev);
    }

    /* Sticky per-thread isolation: produce an error in THIS thread,
     * observe the thread's own Peek; the main thread's Peek is read by
     * the parent after joining (g_thread_main_peek). */
    {
        cudaError_t e = cudaFree((void *)(uintptr_t)0x10);
        INFO("[sticky-E5] thread cudaFree(0x10): ret=%d", (int)e);
        g_thread_peek_after_err = (int)cudaPeekAtLastError();
        (void)cudaGetLastError(); /* clean up this thread's sticky */
    }
    return NULL;
}

int main(void)
{
    int runtime_v = 0;

    setvbuf(stdout, NULL, _IOLBF, 0);
    printf("== SA-0157 pre-experiment probe: OQ-9 handle identity + "
           "OQ-12 thread model + sticky semantics ==\n");
    printf("   (TEST-ONLY observer: links cudart + dlopens libcuda)\n");

    if (drv_load() != 0) { printf("PROBE FAIL: driver load\n"); return 1; }
    cudaRuntimeGetVersion(&runtime_v);
    INFO("cudart version=%d", runtime_v);

    /* Prime both sides: runtime auto-init + driver init (idempotent). */
    if (cudaFree(NULL) != cudaSuccess) { printf("PROBE FAIL: cudaFree(NULL)\n"); return 1; }
    D.cuInit(0u);

    /* ================================================================ */
    printf("\n[OQ-9] handle identity (runtime handles ↔ driver handles)\n");

    /* 9a: runtime stream consumed by the driver API */
    {
        cudaStream_t s = NULL;
        cudaError_t e = cudaStreamCreate(&s);
        INFO("cudaStreamCreate: ret=%d s=%s", (int)e, s ? "non-NULL" : "NULL");
        check_accepted("driver cuStreamSynchronize(runtime stream)",
                       (int)D.cuStreamSynchronize((void *)s), 1);
        /* query on an empty stream: 0 (success) or 600 (not ready) both
         * prove acceptance; only a handle-rejection code would not. */
        {
            int q = (int)D.cuStreamQuery((void *)s);
            INFO("driver cuStreamQuery(runtime stream):                code=%-4d %s",
                 q, (q == 0 || q == 600) ? "ACCEPTED" : "**REJECTED**");
            if (!(q == 0 || q == 600)) g_identity_fails++;
        }
        INFO("cudaStreamDestroy(runtime stream): ret=%d", (int)cudaStreamDestroy(s));
    }

    /* 9b: driver stream consumed by the runtime API (incl. destroy) */
    {
        void *cs = NULL;
        drv_result r = D.cuStreamCreate(&cs, 0u);
        INFO("cuStreamCreate: r=%d cs=%s", r, cs ? "non-NULL" : "NULL");
        check_accepted("runtime cudaStreamSynchronize(driver stream)",
                       (int)cudaStreamSynchronize((cudaStream_t)cs), 1);
        INFO("runtime cudaStreamDestroy(driver stream): ret=%d",
             (int)cudaStreamDestroy((cudaStream_t)cs));
    }

    /* 9c: events, both directions + mixed elapsed */
    {
        cudaEvent_t ce = NULL;
        void *cd = NULL;
        float ms = -1.0f;

        INFO("cudaEventCreate: ret=%d", (int)cudaEventCreate(&ce));
        check_accepted("driver cuEventQuery(runtime event, unrecorded)",
                       (int)D.cuEventQuery((void *)ce), 1);
        INFO("driver cuEventRecord(runtime event, NULL stream): r=%d",
             (int)D.cuEventRecord((void *)ce, NULL));
        check_accepted("driver cuEventSynchronize(runtime event)",
                       (int)D.cuEventSynchronize((void *)ce), 1);

        INFO("cuEventCreate: r=%d", (int)D.cuEventCreate(&cd, 0u));
        INFO("runtime cudaEventRecord(driver event, NULL stream): ret=%d",
             (int)cudaEventRecord((cudaEvent_t)cd, NULL));
        check_accepted("runtime cudaEventSynchronize(driver event)",
                       (int)cudaEventSynchronize((cudaEvent_t)cd), 1);

        /* mixed pair: one runtime event + one driver event, both
         * recorded on the legacy stream → elapsed must be meaningful.
         * (Sequence the call BEFORE reading ms — printf argument
         * evaluation order is unspecified in C.) */
        {
            cudaError_t er = cudaEventElapsedTime(&ms, (cudaEvent_t)cd, ce);
            INFO("runtime cudaEventElapsedTime(mixed runtime+driver events): ret=%d ms=%f",
                 (int)er, (double)ms);
            INFO("  (ret=0 + ms >= 0 → the runtime accepted the driver "
                 "handle for timestamp math)");
        }

        INFO("cudaEventDestroy(runtime event): ret=%d", (int)cudaEventDestroy(ce));
        INFO("cuEventDestroy_v2(driver event): r=%d", (int)D.cuEventDestroy_v2(cd));
    }

    /* ================================================================ */
    printf("\n[OQ-12] thread model (per-thread current context?)\n");

    /* 12a: main thread — after runtime use, is a context current? is it
     * the primary context (handle equality)? */
    {
        void *cur = NULL, *prim = NULL;
        drv_device dev;
        D.cuDeviceGet(&dev, 0);
        D.cuDevicePrimaryCtxRetain(&prim, dev);
        D.cuCtxGetCurrent(&cur);
        INFO("[OQ-12a] main cuCtxGetCurrent after runtime use: %s",
             cur == NULL ? "NULL" : "non-NULL");
        INFO("[OQ-12a] main current == retained primary ctx:  %s",
             (cur != NULL && cur == prim) ? "YES (same handle)" : "no/differ");
        D.cuDevicePrimaryCtxRelease_v2(dev); /* balance our retain */
    }

    /* 12b/c/d + sticky-E5: worker thread */
    {
        pthread_t t;
        pthread_create(&t, NULL, thread_ctx_probe, NULL);
        pthread_join(t, NULL);
        /* main-thread sticky must be untouched by the thread's error */
        g_thread_main_peek = (int)cudaPeekAtLastError();
        INFO("[sticky-E5] main-thread Peek while worker had an error: %d "
             "(0 → per-thread isolation)", g_thread_main_peek);
        (void)cudaGetLastError(); /* clean */
    }

    /* ================================================================ */
    printf("\n[OQ-4] sticky last-error semantics (official runtime)\n");
    {
        /* E1: does a synchronous call's error become sticky? */
        cudaError_t e1 = cudaFree((void *)(uintptr_t)0x10);
        cudaError_t g1 = cudaGetLastError();
        INFO("E1 cudaFree(0x10) ret=%d ; cudaGetLastError → %d", (int)e1, (int)g1);

        /* E2: after Get (which resets), Peek must be clean */
        cudaError_t p2 = cudaPeekAtLastError();
        INFO("E2 cudaPeekAtLastError after Get: %d (expect 0 if Get reset)", (int)p2);

        /* E3: set an error again; does a SUCCESSFUL call clear it? */
        e1 = cudaFree((void *)(uintptr_t)0x10);
        {
            void *p = NULL;
            cudaError_t em = cudaMalloc(&p, 64);
            if (em == cudaSuccess) cudaFree(p);
            cudaError_t p3 = cudaPeekAtLastError();
            INFO("E3 after bogus free, successful cudaMalloc ret=%d; "
                 "Peek → %d (%s)", (int)em, (int)p3,
                 p3 != 0 ? "sticky SURVIVES success" : "success CLEARED it");
        }

        /* E4: Get returns the error and resets; Peek then clean */
        {
            cudaError_t g4 = cudaGetLastError();
            cudaError_t p4 = cudaPeekAtLastError();
            INFO("E4 cudaGetLastError → %d ; Peek after → %d", (int)g4, (int)p4);
        }

        /* E6: does an invalid-argument call record sticky? */
        {
            void *p = (void *)0x1234;
            cudaError_t e6 = cudaMalloc(NULL, 64); /* NULL out-param */
            cudaError_t g6 = cudaGetLastError();
            INFO("E6 cudaMalloc(NULL,64) ret=%d ; GetLastError → %d "
                 "(p untouched=%s)", (int)e6, (int)g6,
                 (p == (void *)0x1234) ? "yes" : "NO");
            (void)p;
        }

        /* E7: invalid memcpy kind — official code + sticky */
        {
            void *dev = NULL;
            uint8_t host[16] = {0};
            cudaMalloc(&dev, 16);
            cudaError_t e7 = cudaMemcpy(dev, host, 16, (enum cudaMemcpyKind)99);
            cudaError_t g7 = cudaGetLastError();
            INFO("E7 cudaMemcpy(kind=99) ret=%d ; GetLastError → %d", (int)e7, (int)g7);
            cudaFree(dev);
        }

        /* E8: does cudaMemGetInfo(NULL, NULL) record? (NULL out-param) */
        {
            cudaError_t e8 = cudaMemGetInfo(NULL, NULL);
            cudaError_t g8 = cudaGetLastError();
            INFO("E8 cudaMemGetInfo(NULL,NULL) ret=%d ; GetLastError → %d",
                 (int)e8, (int)g8);
            (void)cudaGetLastError();
        }

        /* E9: cudaMalloc(0) — success + NULL, and sticky state after */
        {
            void *p = (void *)0x5678;
            cudaError_t e9 = cudaMalloc(&p, 0);
            cudaError_t g9 = cudaPeekAtLastError();
            INFO("E9 cudaMalloc(&p,0) ret=%d p=%s ; Peek → %d",
                 (int)e9, p == NULL ? "NULL" : "non-NULL(!)", (int)g9);
            (void)cudaGetLastError();
        }
    }

    /* ================================================================ */
    printf("\n[OQ-13] cuPointerGetAttribute(MEMORY_TYPE) acceptance "
           "(basis for cudaMemcpyDefault inference)\n");
    {
        /* The public doc is silent on whether PLAIN (unregistered) host
         * pointers are accepted by the MEMORY_TYPE query. The official
         * runtime's Default direction DOES accept plain host pointers
         * (SA-0157 compat probe P9: official Default H2D/D2H with stack
         * buffers → 0). This experiment records what the driver query
         * itself accepts, so the compat inference design rests on data: */
        void *hp = malloc(64);
        void *dp = NULL, *pp = NULL;
        int stack_arr[16];
        cudaMalloc(&dp, 64);
        cudaHostAlloc(&pp, 64, cudaHostAllocDefault);

        struct { const char *label; void *ptr; } cases[] = {
            { "plain malloc host",    hp },
            { "stack array host",     stack_arr },
            { "cudaMalloc device",    dp },
            { "cudaHostAlloc pinned", pp },
        };
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
            int type = -12345;
            drv_result r = D.cuPointerGetAttribute(&type, 2 /*MEMORY_TYPE*/,
                                                   (uintptr_t)cases[i].ptr);
            INFO("%-24s r=%-4d type=%d %s", cases[i].label, (int)r,
                 (r == 0) ? type : -1,
                 (r == 0) ? "(HOST=1 DEVICE=2)" : "(rejected)");
        }
        free(hp);
        cudaFree(dp);
        cudaFreeHost(pp);
    }

    /* ================================================================ */
    printf("\n[OQ-14] cudaMemGetInfo NULL-combination behavior "
           "(compat parity target)\n");
    {
        /* SA-0157 sticky E8 observed: official cudaMemGetInfo(NULL,NULL)
         * → 0 (lenient!). Record the full combination matrix + whether
         * the non-NULL output was actually written, so compat can mirror
         * it exactly. */
        size_t f1 = 12345, t1 = 54321;
        cudaError_t e;

        e = cudaMemGetInfo(NULL, NULL);
        INFO("(NULL,  NULL ) → ret=%d", (int)e);

        f1 = 12345; t1 = 54321;
        e = cudaMemGetInfo(&f1, NULL);
        INFO("(&f,    NULL ) → ret=%d  f written=%s (f=%zu)", (int)e,
             (f1 != 12345) ? "yes" : "NO", f1);

        f1 = 12345; t1 = 54321;
        e = cudaMemGetInfo(NULL, &t1);
        INFO("(NULL,  &t   ) → ret=%d  t written=%s (t=%zu)", (int)e,
             (t1 != 54321) ? "yes" : "NO", t1);

        f1 = 12345; t1 = 54321;
        e = cudaMemGetInfo(&f1, &t1);
        INFO("(&f,    &t   ) → ret=%d  f=%zu t=%zu", (int)e, f1, t1);
        (void)cudaGetLastError();
    }

    /* ================================================================ */
    printf("\n== summary ==\n");
    if (g_identity_fails == 0) {
        INFO("OQ-9: ALL cross-API handle axes ACCEPTED → cudaStream_t/cudaEvent_t"
             " ARE the driver CUstream/CUevent handles (no runtime-private wrapper)");
    } else {
        INFO("OQ-9: %d handle axis/axes REJECTED → runtime wraps handles privately"
             " (compat needs a handle registry!)", g_identity_fails);
    }
    INFO("OQ-12/OQ-4: see [OQ-12] and [OQ-4] records above (thread model +"
         " sticky semantics nailed for mem.md)");
    printf("OQ probe done.\n");
    return g_identity_fails == 0 ? 0 : 1;
}
