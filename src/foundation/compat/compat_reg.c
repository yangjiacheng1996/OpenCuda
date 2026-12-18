/*
 * compat_reg.c — OpenCuda independent foundation: CUDA runtime
 *                compatibility layer, SA-0159 (T-foundation-pytorch-mem-e2e)
 *                internal __cuda* family (T2 bookkeeping + 2 internal gates).
 *
 * Contents (declarations + provenance in ocrt_compat.h's SA-0159 section):
 *   T2 host-side bookkeeping (NO driver calls — must run inside dlopen
 *   constructors, before any runtime init):
 *     __cudaRegisterFatBinary / __cudaRegisterFatBinaryEnd /
 *     __cudaRegisterVar / __cudaRegisterFunction / __cudaUnregisterFatBinary
 *       — the nvcc fatbin registration family (crt/host_runtime.h:189-256).
 *     __cudaGetKernel — registry lookup (crt/device_functions.h:2930).
 *     __cudaPushCallConfiguration / __cudaPopCallConfiguration
 *       — per-thread launch-config stack (crt/device_functions.h:2924,
 *       crt/host_runtime.h:86).
 *   T3 gates (SA-0160 boundary):
 *     __cudaLaunchKernel — the internal launch wall (801).
 *     __cudaInitModule   — char-returning internal symbol (char)1.
 *
 * Design rationale (clean-room):
 *   nvcc-compiled device code registers fatbin images and host stubs from
 *   ELF constructors at library-load time (the registration macros in
 *   crt/host_runtime.h are public and show the call pattern:
 *   RegisterFatBinary → callbacks → RegisterFunction/Var → FatBinaryEnd;
 *   atexit → UnregisterFatBinary). Under the default lazy module loading
 *   (public documentation: CUDA_MODULE_LOADING), registration is host-side
 *   bookkeeping — kernel materialization is deferred to first use. This
 *   file implements the bookkeeping half faithfully:
 *     - the fatbin image is NOT parsed/validated (the official parses it;
 *       unobservable to callers beyond handle round-trip — documented
 *       divergence);
 *     - the registration token IS the internal record pointer (opaque to
 *       callers, stable for the record's lifetime);
 *     - __cudaGetKernel hit → token (NOT a device kernel handle — launch is
 *       gated; SA-0160 replaces tokens with real kernel handles);
 *     - miss → 98 cudaErrorInvalidDeviceFunction (probe P4: official
 *       returns 98 for an unregistered address; the official also writes
 *       the out-param — this build writes NULL pending the x159 probe X4
 *       value comparison).
 *   The launch-config stack mirrors the official per-thread push/pop
 *   semantics visible in the crt headers: push stores (grid, block,
 *   sharedMem, stream); pop returns them (probe P5: exact round-trip,
 *   push→0, empty-pop→52 cudaErrorMissingConfiguration + sticky).
 *
 * Thread safety: one static-init pthread mutex guards the record list
 * (constructors run serialized under the loader lock, but later runtime
 * registrations are not guaranteed serialized). The config stack is
 * _Thread_local (per-thread, matching the official's per-thread semantics
 * observed via the crt headers' usage).
 */
#include "ocrt_compat.h"
#include "compat_internal.h"
#include "compat_gate_internal.h"
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>

/* ---- registration table (process-lifetime; freed only on Unregister) -- */

typedef struct reg_func_st {
    struct reg_func_st *next;
    const void *host_fun;    /* host stub address — __cudaGetKernel lookup key */
    const char *device_name; /* borrowed: registration macros pass string
                              * literals / static storage (process-lifetime) */
} reg_func;

typedef struct reg_var_st {
    struct reg_var_st *next;
    const void *host_var;
    const char *device_name;
} reg_var;

typedef struct reg_rec_st {
    struct reg_rec_st *next;
    const void *fatbin;  /* borrowed fatCubin image pointer (opaque) */
    int ended;           /* set by __cudaRegisterFatBinaryEnd */
    reg_func *funcs;
    reg_var *vars;
} reg_rec;

static reg_rec *g_recs;
static pthread_mutex_t g_reg_mtx = PTHREAD_MUTEX_INITIALIZER;

/* Caller holds g_reg_mtx. The token IS the (void**)-cast record pointer. */
static reg_rec *reg_find_locked(void **token)
{
    reg_rec *r;
    for (r = g_recs; r != NULL; r = r->next) {
        if ((void **)r == token) return r;
    }
    return NULL;
}

/* ---- T2: fatbin registration bookkeeping ------------------------------- */

void **__cudaRegisterFatBinary(void *fatCubin)
{
    reg_rec *r = (reg_rec *)calloc(1, sizeof(*r));
    if (r == NULL) return NULL; /* OOM: NULL is this build's only honest
                                 * failure signal (official OOM behavior
                                 * unprobed — documented) */
    r->fatbin = fatCubin;
    pthread_mutex_lock(&g_reg_mtx);
    r->next = g_recs;
    g_recs = r;
    pthread_mutex_unlock(&g_reg_mtx);
    return (void **)r;
}

void __cudaRegisterFatBinaryEnd(void **fatCubinHandle)
{
    reg_rec *r;
    pthread_mutex_lock(&g_reg_mtx);
    r = reg_find_locked(fatCubinHandle);
    if (r != NULL) r->ended = 1;
    pthread_mutex_unlock(&g_reg_mtx);
}

void __cudaRegisterVar(void **fatCubinHandle, char *hostVar,
                       char *deviceAddress, const char *deviceName,
                       int ext, size_t size, int constant, int global)
{
    reg_rec *r;
    reg_var *v;
    (void)deviceAddress; (void)ext; (void)size;
    (void)constant; (void)global;
    pthread_mutex_lock(&g_reg_mtx);
    r = reg_find_locked(fatCubinHandle);
    if (r != NULL) {
        v = (reg_var *)calloc(1, sizeof(*v));
        if (v != NULL) { /* void return (host_runtime.h:201) = no error
                          * channel; OOM silently drops the record —
                          * documented */
            v->next = r->vars;
            v->host_var = hostVar;
            v->device_name = deviceName;
            r->vars = v;
        }
    }
    pthread_mutex_unlock(&g_reg_mtx);
}

void __cudaRegisterFunction(void **fatCubinHandle, const char *hostFun,
                            char *deviceFun, const char *deviceName,
                            int thread_limit, void *tid, void *bid,
                            void *bDim, void *gDim, void *wSize)
{
    reg_rec *r;
    reg_func *f;
    (void)deviceFun; (void)thread_limit; (void)tid; (void)bid;
    (void)bDim; (void)gDim; (void)wSize;
    pthread_mutex_lock(&g_reg_mtx);
    r = reg_find_locked(fatCubinHandle);
    if (r != NULL) {
        f = (reg_func *)calloc(1, sizeof(*f));
        if (f != NULL) { /* void return — same OOM note as RegisterVar */
            f->next = r->funcs;
            f->host_fun = hostFun;
            f->device_name = deviceName;
            r->funcs = f;
        }
    }
    pthread_mutex_unlock(&g_reg_mtx);
}

void __cudaUnregisterFatBinary(void **fatCubinHandle)
{
    reg_rec **pp;
    reg_func *f;
    reg_var *v;
    /* atexit-safe by construction: pure host-side frees, no driver calls. */
    pthread_mutex_lock(&g_reg_mtx);
    for (pp = &g_recs; *pp != NULL; pp = &(*pp)->next) {
        if ((void **)(*pp) == fatCubinHandle) {
            reg_rec *r = *pp;
            *pp = r->next;
            for (f = r->funcs; f != NULL; ) {
                reg_func *nf = f->next; free(f); f = nf;
            }
            for (v = r->vars; v != NULL; ) {
                reg_var *nv = v->next; free(v); v = nv;
            }
            free(r);
            break;
        }
    }
    pthread_mutex_unlock(&g_reg_mtx);
}

/* ---- T2: kernel registry lookup ---------------------------------------- */

cudaError_t __cudaGetKernel(cudaKernel_t *kernelPtr, const void *entryFuncAddr)
{
    reg_rec *hit = NULL;
    reg_func *f;

    if (kernelPtr == NULL) {
        /* unprobed edge (official behavior unknown); parameter-error norm */
        return cudaErrorInvalidValue;
    }
    pthread_mutex_lock(&g_reg_mtx);
    for (reg_rec *r = g_recs; r != NULL && hit == NULL; r = r->next) {
        for (f = r->funcs; f != NULL; f = f->next) {
            if (f->host_fun == entryFuncAddr) { hit = r; break; }
        }
    }
    if (hit != NULL) {
        /* Opaque token = the record pointer. NOT a device kernel handle —
         * launch is gated (SA-0160 replaces this with a real handle). */
        *kernelPtr = (cudaKernel_t)(uintptr_t)hit;
    } else {
        /* Probe X4 (2026-12-18): the official ECHOES the queried address
         * into the out-param on miss (out == input 0x1234 observed) —
         * transcribed observed behavior; ret = 98. */
        *kernelPtr = (cudaKernel_t)(uintptr_t)entryFuncAddr;
    }
    pthread_mutex_unlock(&g_reg_mtx);
    return hit != NULL ? cudaSuccess : cudaErrorInvalidDeviceFunction;
}

/* ---- T2: per-thread launch-config stack -------------------------------- */

/* v1 depth cap: torch's nvcc stubs push exactly one config per launch site
 * (depth 1); the official's depth limit is unprobed. 64 is generous for any
 * observed usage; overflow silently drops (documented). */
#define X159_CFG_DEPTH 64

typedef struct {
    struct dim3 grid;
    struct dim3 block;
    size_t sharedMem;
    cudaStream_t stream;
} x159_cfg;

static _Thread_local x159_cfg g_cfg[X159_CFG_DEPTH];
static _Thread_local int g_cfg_depth;

unsigned __cudaPushCallConfiguration(struct dim3 gridDim,
                                     struct dim3 blockDim,
                                     size_t sharedMem,
                                     cudaStream_t stream)
{
    /* Probe P5: official push → 0. */
    if (g_cfg_depth < X159_CFG_DEPTH) {
        g_cfg[g_cfg_depth].grid      = gridDim;
        g_cfg[g_cfg_depth].block     = blockDim;
        g_cfg[g_cfg_depth].sharedMem = sharedMem;
        g_cfg[g_cfg_depth].stream    = stream;
        g_cfg_depth++;
    }
    return 0;
}

cudaError_t __cudaPopCallConfiguration(struct dim3 *gridDim,
                                       struct dim3 *blockDim,
                                       size_t *sharedMem,
                                       void *stream)
{
    x159_cfg c;

    if (g_cfg_depth <= 0) {
        /* Probe P5: official empty-pop → 52 cudaErrorMissingConfiguration,
         * recorded into sticky (the P5 run's final cudaGetLastError showed
         * 52). Parity: return + record. */
        compat_record(cudaErrorMissingConfiguration);
        return cudaErrorMissingConfiguration;
    }
    c = g_cfg[--g_cfg_depth];
    /* NULL-output guards are this build's v1 edge convention (unprobed;
     * callers per the crt headers always pass valid addresses). */
    if (gridDim != NULL)  *gridDim  = c.grid;
    if (blockDim != NULL) *blockDim = c.block;
    if (sharedMem != NULL) *sharedMem = c.sharedMem;
    if (stream != NULL)   *(cudaStream_t *)stream = c.stream;
    return cudaSuccess;
}

/* ---- T3 internal gates (SA-0160 boundary) ------------------------------ */

cudaError_t __cudaLaunchKernel(cudaKernel_t, struct dim3, struct dim3,
                               void **, size_t, cudaStream_t)
{
    /* The internal launch wall — SA-0160 (compat-launch) territory. */
    COMPAT_GATE("__cudaLaunchKernel");
}

char __cudaInitModule(void **fatCubinHandle)
{
    /* GATE: char-returning internal symbol (host_runtime.h:223); semantics
     * not publicly documented; unreachable on the memory path (only
     * libtorch_cuda_linalg references it — outside the eager closure).
     * (char)1 = "not initialized" failure signal within the 1-byte ABI. */
    static int traced = 0;
    (void)fatCubinHandle;
    if (!traced) { traced = 1; compat159_gate_trace("__cudaInitModule"); }
    return (char)1;
}
