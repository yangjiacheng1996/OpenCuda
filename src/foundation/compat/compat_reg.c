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

struct reg_rec_st; /* fwd (SA-0160: reg_func carries a record back-pointer) */

typedef struct reg_func_st {
    struct reg_func_st *next;
    struct reg_func_st *hn_host;  /* SA-0162 (OQ-33): hash chain by host_fun */
    struct reg_func_st *hn_node;  /* SA-0162 (OQ-33): hash chain by node addr */
    struct reg_rec_st *rec;     /* SA-0160: owning record (token → record) */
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

/* ---- SA-0162 (OQ-33): registry hash indexes ---------------------------
 *
 * WHY: the SA-0161 timing decomposition (llm-feasibility-probe.md §2.4)
 * measured the per-launch registry walk (compat160_reg_lookup_token /
 * _stub): O(n) over the function-node list — torch n=23718 — and POSITION-
 * DEPENDENT (fill +25.5us node-at-tail / softmax +8.4us mid / add ≈0 head;
 * no cache). Fix: two chained hash indexes over the SAME nodes. The record
 * list stays the source of truth (insert/remove keep both in sync); the
 * hashes are pure accelerators for the two PER-LAUNCH lookups.
 * (__cudaGetKernel deliberately keeps its list walk: it runs once per
 * launch site — the nvcc stub caches the token statically — so it is not
 * an OQ-33 hot path, and leaving it byte-identical keeps the SA-0159 X4
 * axis untouched.)
 *
 * BEHAVIOR-PARITY ARGUMENT (why first-match is unchanged): records and
 * funcs are both PREPENDED, so the old scans visited nodes in exact
 * reverse order of global insertion (a record's funcs were all inserted
 * after the record itself; newer records' funcs later). The bucket chains
 * are also prepended → the same reverse order. For any key, the first
 * chain hit therefore equals the first list-scan hit — including the
 * hypothetical duplicate-key case (registration keys are unique static
 * storage in practice; the argument holds regardless).
 *
 * THREAD MODEL: unchanged — every hash operation runs under the SAME
 * g_reg_mtx as the list operations (SA-0160 model: per-thread ctx + sticky
 * TLS coexist; the mt probe 4/0 is the regression evidence).
 *
 * SIZE: 65536 buckets per key (static BSS, 2 × 512 KB): torch n=23718 →
 * mean chain < 0.4; function addresses / malloc'd nodes are ≥16-byte
 * aligned (constant low bits), so the multiplicative finalizer below
 * spreads them. No growth logic at this scale — the registry size is fixed
 * by the loaded fatbin set (bounded; OQ-34 lifetime contract unchanged). */
#define REG_HASH_BITS 16
#define REG_HASH_SIZE (1u << REG_HASH_BITS)
#define REG_HASH_MASK (REG_HASH_SIZE - 1u)

static reg_func *g_hash_host[REG_HASH_SIZE];
static reg_func *g_hash_node[REG_HASH_SIZE];

/* Multiplicative finalizer (murmur2-style mix): pointers differ in low
 * bits only; the xor-shift + odd-constant multiply spreads them across
 * all 64 bits before the bucket mask. */
static unsigned reg_hash_ptr(const void *p)
{
    uintptr_t v = (uintptr_t)p;
    v ^= v >> 33;
    v *= 0xff51afd7ed558ccdULL;
    v ^= v >> 33;
    return (unsigned)v;
}

/* Caller holds g_reg_mtx. Insert at BOTH bucket heads (newest-first
 * order — see the parity argument above). */
static void reg_hash_insert(reg_func *f)
{
    unsigned hb = reg_hash_ptr(f->host_fun) & REG_HASH_MASK;
    unsigned nb = reg_hash_ptr((const void *)f) & REG_HASH_MASK;
    f->hn_host = g_hash_host[hb];
    g_hash_host[hb] = f;
    f->hn_node = g_hash_node[nb];
    g_hash_node[nb] = f;
}

/* Caller holds g_reg_mtx. Unlink from both chains (before free — the
 * node address may be reused by a later malloc). */
static void reg_hash_remove(reg_func *f)
{
    unsigned hb = reg_hash_ptr(f->host_fun) & REG_HASH_MASK;
    unsigned nb = reg_hash_ptr((const void *)f) & REG_HASH_MASK;
    reg_func **pp = &g_hash_host[hb];
    while (*pp != NULL) {
        if (*pp == f) { *pp = f->hn_host; break; }
        pp = &(*pp)->hn_host;
    }
    pp = &g_hash_node[nb];
    while (*pp != NULL) {
        if (*pp == f) { *pp = f->hn_node; break; }
        pp = &(*pp)->hn_node;
    }
}

/* Caller holds g_reg_mtx. O(1)-bucket walk; NULL key → NULL (matches the
 * old scans: lookup_stub/lookup_token returned 0 for NULL keys). */
static reg_func *reg_find_host_locked(const void *host_fun)
{
    reg_func *f;
    if (host_fun == NULL) return NULL;
    for (f = g_hash_host[reg_hash_ptr(host_fun) & REG_HASH_MASK];
         f != NULL; f = f->hn_host) {
        if (f->host_fun == host_fun) return f;
    }
    return NULL;
}

static reg_func *reg_find_node_locked(const void *node)
{
    reg_func *f;
    if (node == NULL) return NULL;
    for (f = g_hash_node[reg_hash_ptr(node) & REG_HASH_MASK];
         f != NULL; f = f->hn_node) {
        if ((const void *)f == node) return f;
    }
    return NULL;
}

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
            f->rec = r; /* SA-0160: token back-pointer (launch resolves it) */
            f->host_fun = hostFun;
            f->device_name = deviceName;
            r->funcs = f;
            reg_hash_insert(f); /* SA-0162 (OQ-33): O(1) lookup indexes */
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
                reg_func *nf = f->next;
                reg_hash_remove(f); /* SA-0162 (OQ-33): unlink before free */
                free(f); f = nf;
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
    reg_func *hitf = NULL; /* SA-0160: the matched FUNCTION node (token) */
    reg_func *f;

    if (kernelPtr == NULL) {
        /* unprobed edge (official behavior unknown); parameter-error norm */
        return cudaErrorInvalidValue;
    }
    pthread_mutex_lock(&g_reg_mtx);
    for (reg_rec *r = g_recs; r != NULL && hit == NULL; r = r->next) {
        for (f = r->funcs; f != NULL; f = f->next) {
            if (f->host_fun == entryFuncAddr) { hit = r; hitf = f; break; }
        }
    }
    if (hit != NULL) {
        /* SA-0160 token upgrade (this file's design note: "SA-0160 replaces
         * tokens with real kernel handles"): the token is now the matched
         * FUNCTION node — per-kernel identity, which a record can hold many
         * of; the real launch engine maps token → materialized driver
         * function handle. Still opaque to callers (nvcc stubs round-trip
         * it; nothing else consumes it). */
        *kernelPtr = (cudaKernel_t)(uintptr_t)hitf;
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

/* ---- T3 internal gates → SA-0160 launch policy (this file's design
 *      note designated __cudaLaunchKernel "SA-0160 territory") ---------- */

cudaError_t __cudaLaunchKernel(cudaKernel_t kernel, struct dim3 gridDim,
                               struct dim3 blockDim,
                               void **args, size_t sharedMem,
                               cudaStream_t stream)
{
    /* SA-0159 legacy behavior preserved verbatim for regression/forensics
     * (x159 X7 gate contract): one-shot trace + 801, no sticky. */
    if (compat160_launch_mode() == COMPAT160_MODE_LEGACY801) {
        COMPAT_GATE("__cudaLaunchKernel");
    }
    /* Default (REAL) / WALL: policy + engine in compat_launch.c — a launch
     * this build cannot execute aborts loudly instead of returning into a
     * value-discarding caller (OQ-28 silent wall). */
    return compat160_internal_launch(kernel, gridDim, blockDim, args,
                                     sharedMem, stream);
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

/* ====================================================================
 * SA-0160 launch-support accessors (PURE ADDITIONS — no existing
 * function above changed behavior; the registry lock/table are reused
 * as-is). Consumed by compat_launch.c's materialization engine.
 *
 * Borrowed-pointer contract: all outputs point into registry-owned
 * storage (record / function node / fatbin blob / device-name string)
 * that stays valid until __cudaUnregisterFatBinary for the owning
 * record — same lifetime assumption the registration macros already
 * make (string literals / static storage, process-lifetime).
 * ==================================================================== */

/* Look up a registered function by host stub address (the public
 * cudaLaunchKernel path: func = host entry-function pointer, the same
 * key __cudaGetKernel uses). Returns 1 + fills outputs, 0 = miss.
 * key_out = the function-node pointer == the __cudaGetKernel token
 * (launch-cache key; stable for the node's lifetime).
 * SA-0162 (OQ-33): O(1) bucket walk replaces the O(n) list walk —
 * behavior-identical first-match (parity argument: reg_hash header
 * note); outputs still filled under g_reg_mtx (borrowed-pointer
 * contract unchanged). */
int compat160_reg_lookup_stub(const void *host_fun,
                              const void **fatbin_out,
                              const char **name_out,
                              const void **key_out)
{
    int found = 0;

    if (host_fun == NULL) return 0;
    pthread_mutex_lock(&g_reg_mtx);
    {
        reg_func *f = reg_find_host_locked(host_fun);
        if (f != NULL) {
            if (fatbin_out != NULL) *fatbin_out = f->rec->fatbin;
            if (name_out   != NULL) *name_out   = f->device_name;
            if (key_out    != NULL) *key_out    = (const void *)f;
            found = 1;
        }
    }
    pthread_mutex_unlock(&g_reg_mtx);
    return found;
}

/* Resolve a __cudaGetKernel token (SA-0160: the function node) to its
 * launch data. A stale/forged token (e.g. the miss
 * echo of an unregistered address) yields 0 → the caller loud-walls.
 * Returns 1 + fills outputs, 0 = unresolved.
 * SA-0162 (OQ-33): O(1) bucket walk replaces the O(n) list walk —
 * behavior-identical first-match (parity argument: reg_hash header
 * note); outputs still filled under g_reg_mtx (borrowed-pointer
 * contract unchanged). */
int compat160_reg_lookup_token(cudaKernel_t token,
                               const void **fatbin_out,
                               const char **name_out,
                               const void **key_out)
{
    const void *tok = (const void *)(uintptr_t)token;
    int found = 0;

    if (tok == NULL) return 0;
    pthread_mutex_lock(&g_reg_mtx);
    {
        reg_func *f = reg_find_node_locked(tok);
        if (f != NULL) {
            if (fatbin_out != NULL) *fatbin_out = f->rec->fatbin;
            if (name_out   != NULL) *name_out   = f->device_name;
            if (key_out    != NULL) *key_out    = tok;
            found = 1;
        }
    }
    pthread_mutex_unlock(&g_reg_mtx);
    return found;
}
