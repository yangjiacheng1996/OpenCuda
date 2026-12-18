/*
 * compat_mem.c — OpenCuda independent foundation: CUDA runtime
 *                COMPATIBILITY layer, memory family implementation
 *                (SA-0157 / T-foundation-compat-mem).
 *
 * Layering (AGENTS.md v2 §1 "两端一箱"):
 *
 *   framework ──official names──▶ THIS FILE (compat: official symbol
 *                                 names + runtime-style semantics)
 *                                    │  ocrtMalloc/Free/Memcpy/...
 *                                    ▼
 *                                 ocrt service layer (own names,
 *                                 src/foundation/ocrt/)
 *                                    │  dlopen+dlsym (only layer that
 *                                    ▼ touches the dynamic loader)
 *                              libcuda.so.1 (public driver interface)
 *
 * This file contains NO driver calls and NO dynamic-loader calls of its
 * own — everything goes through ocrt. It also includes NO official
 * headers: the signatures in ocrt_compat.h are transcriptions of the
 * public specification (clean-room, AGENTS.md §2; per-entry line
 * references live in that header).
 *
 * Runtime-style semantics implemented here (each one differentially
 * verified against the official library by tests/ocrt_compat_mem_probe.c;
 * record in docs/understanding/compat/mem.md §3):
 *
 *   1. auto-init        — the official runtime lazily initializes on the
 *                         first call (OQ-2); ocrt requires explicit init,
 *                         so every entry point runs compat_ensure_init().
 *   2. size-0 malloc    — cudaMalloc(0) → NULL + cudaSuccess (official
 *                         observed behavior, SA-0154 D2; public doc is
 *                         silent — OQ-1). The driver would return
 *                         INVALID_VALUE, so this special case is
 *                         compat-level, not ocrt-level.
 *   3. sticky last-error — per host thread (public doc: "in the host
 *                         thread", per library instance), cudaGetLastError
 *                         resets, cudaPeekAtLastError does not. Every
 *                         non-success result produced here is recorded.
 *   4. error mapping    — value-based CUresult→cudaError mapping (the two
 *                         public enums share values for the common codes;
 *                         names diverge for some — table below, OQ-4
 *                         first batch). Unknown codes → cudaErrorUnknown.
 *   5. memcpy kinds     — HostToHost: host-side copy (no device involved);
 *                         Default: direction inferred from pointer memory
 *                         types (ocrtMemcpyDefault via
 *                         cuPointerGetAttribute); other kinds: direct
 *                         ocrt mapping (official enum values 1/2/3
 *                         coincide with the ocrt kind values — checked).
 *   6. foreign streams  — cudaMemcpyAsync/MemsetAsync accept any
 *                         cudaStream_t handle as-is. Per OQ-9
 *                         (docs/understanding/compat/mem.md §2.4) the
 *                         official cudaStream_t IS the driver CUstream
 *                         handle, so the bridge is ocrtStreamBorrow
 *                         (wrap, no ownership) + ocrtStreamRelease.
 *
 * Threading (v1, OQ-3/OQ-12): the sticky error is thread-local (correct
 * per the public semantics); everything else assumes single-threaded use
 * — the ocrt core is not yet thread-safe and only the initializing thread
 * holds the current-context binding. See mem.md §2.5 for the designed
 * thread model (SA-0158+ implementation).
 */
#include "ocrt.h"
#include "ocrt_compat.h"

#include <string.h>

/* ------------------------------------------------------------------ */
/* sticky last-error (per host thread — public doc semantics)          */
/* ------------------------------------------------------------------ */

static _Thread_local int g_last_error = 0; /* cudaError_t storage */

/* ------------------------------------------------------------------ */
/* error mapping: driver/ocrt codes → cudaError values                 */
/*                                                                     */
/* Value-based mapping (OQ-4 first batch). The public driver enum      */
/* (cuda.h CUresult, 2517-3179) and the public runtime enum           */
/* (driver_types.h cudaError) share numeric values for the common     */
/* codes, but several names diverge — recorded per row below.         */
/*                                                                     */
/* Provenance tags:                                                    */
/*   [D] value confirmed on BOTH sides by the SA-0154/0155/0156       */
/*       differential probes (behavioral parity observed);            */
/*   [H] value taken from the public headers only — differential       */
/*       verification pending (foundation.md OQ-4 discipline: no      */
/*       full-table assumption before per-code diff).                 */
/*                                                                     */
/* The memory family can actually produce 0/1/2/3 (+ internal         */
/* sentinels); the wider rows exist so later compat families (launch,  */
/* modules) reuse one table instead of forking it.                    */
/* ------------------------------------------------------------------ */

static cudaError_t compat_map_error(int r)
{
    switch (r) {
    case 0:   return 0;   /* [D] CUDA_SUCCESS            → cudaSuccess          */
    case 1:   return 1;   /* [D] INVALID_VALUE           → InvalidValue         */
    case 2:   return 2;   /* [D] OUT_OF_MEMORY           → MemoryAllocation     */
                          /*     NAME DIVERGENCE (driver "out of memory" vs     */
                          /*     runtime "memory allocation")                   */
    case 3:   return 3;   /* [D] NOT_INITIALIZED         → InitializationError  */
                          /*     NAME DIVERGENCE                                  */
    case 4:   return 4;   /* [H] DEINITIALIZED           → CudartUnloading      */
                          /*     NAME DIVERGENCE (very different names!)         */
    case 200: return 200; /* [D] INVALID_IMAGE           → InvalidKernelImage   */
                          /*     NAME DIVERGENCE (SA-0156 §2.5)                  */
    case 201: return 201; /* [H] INVALID_CONTEXT         → DeviceUninitialized  */
                          /*     NAME DIVERGENCE                                  */
    case 209: return 209; /* [H] NO_BINARY_FOR_GPU       → NoKernelImageForDevice */
                          /*     NAME DIVERGENCE                                  */
    case 218: return 218; /* [H] INVALID_PTX             → InvalidPtx           */
    case 300: return 300; /* [H] INVALID_SOURCE          → InvalidSource        */
    case 301: return 301; /* [H] FILE_NOT_FOUND          → FileNotFound         */
    case 302: return 302; /* [H] SHARED_OBJECT_SYMBOL_NOT_FOUND
                                              → SharedObjectSymbolNotFound      */
    case 303: return 303; /* [H] SHARED_OBJECT_INIT_FAILED
                                              → SharedObjectInitFailed          */
    case 304: return 304; /* [H] OPERATING_SYSTEM        → OperatingSystem      */
    case 400: return 400; /* [D] INVALID_HANDLE          → InvalidResourceHandle */
                          /*     NAME DIVERGENCE (SA-0156 §2.5: the runtime     */
                          /*     enum has no "InvalidHandle" name at all)       */
    case 401: return 401; /* [H] ILLEGAL_STATE           → IllegalState         */
    case 500: return 500; /* [D] NOT_FOUND               → SymbolNotFound       */
                          /*     NAME DIVERGENCE (SA-0156 §2.5)                  */
    case 600: return 600; /* [D] NOT_READY               → NotReady             */
    case 700: return 700; /* [H] ILLEGAL_ADDRESS         → IllegalAddress       */
    case 701: return 701; /* [H] LAUNCH_OUT_OF_RESOURCES → LaunchOutOfResources */
    case 702: return 702; /* [H] LAUNCH_TIMEOUT          → LaunchTimeout        */
    case 719: return 719; /* [H] LAUNCH_FAILED           → LaunchFailure        */
                          /*     NAME DIVERGENCE (Failed vs Failure)             */
    case 800: return 800; /* [H] NOT_PERMITTED           → NotPermitted         */
    case 999: return 999; /* [H] UNKNOWN                 → Unknown              */
    default:
        /* Unrecognized driver code, or an ocrt-internal sentinel the
         * driver never produces (e.g. OCRT_ERR_NO_DRIVER = -1001 when
         * libcuda.so.1 is not loadable). v1 collapses both to
         * cudaErrorUnknown; the NO_DRIVER case deserves a dedicated
         * mapping once a no-driver environment can be tested (the
         * official runtime's behavior there is unobservable on this
         * machine — do not guess). */
        return 999;
    }
}

/* ------------------------------------------------------------------ */
/* lazy auto-init (OQ-2: runtime style; ocrt is explicit-init style)   */
/* ------------------------------------------------------------------ */

/* v1: plain static flag — the ocrt core is not thread-safe yet (OQ-3),
 * and ocrtInit itself is unsynchronized. When the production thread model
 * (mem.md §2.5) lands, this becomes a synchronized once-init. */
static int g_ocrt_init_done = 0;

static cudaError_t compat_ensure_init(void)
{
    ocrt_result r;

    if (g_ocrt_init_done) return 0;

    /* ocrtInit is idempotent (refcounted); we call it exactly once and
     * never shut down — the compat library lives for the process, like
     * the official runtime instance. On failure we do NOT mark done:
     * the next entry point retries (a transient failure need not be
     * permanent; the official runtime's retry behavior here is untested
     * territory — recorded as an open question, not guessed at). */
    r = ocrtInit();
    if (r != OCRT_SUCCESS) return compat_map_error(r);

    g_ocrt_init_done = 1;
    return 0;
}

/* Record a non-success result into the per-thread sticky slot. */
static void compat_record(cudaError_t e)
{
    g_last_error = e;
}

/* ------------------------------------------------------------------ */
/* lifecycle / error state                                             */
/* ------------------------------------------------------------------ */

OCRT_COMPAT_API cudaError_t cudaGetLastError(void)
{
    int e = g_last_error;
    g_last_error = 0; /* resets (public doc: cuda_runtime_api.h:1105) */
    return (cudaError_t)e;
}

OCRT_COMPAT_API cudaError_t cudaPeekAtLastError(void)
{
    return (cudaError_t)g_last_error; /* no reset (cuda_runtime_api.h:1167) */
}

/* ------------------------------------------------------------------ */
/* memory family                                                       */
/* ------------------------------------------------------------------ */

OCRT_COMPAT_API cudaError_t cudaMalloc(void **devPtr, size_t size)
{
    cudaError_t e;
    ocrt_result r;

    e = compat_ensure_init();
    if (e != 0) { compat_record(e); return e; }

    /* NULL out-parameter: caller error; ocrt pre-checks it (→1). The
     * official behavior on NULL devPtr is recorded by the probe
     * (expected: InvalidValue without dereferencing). */
    if (devPtr == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }

    /* OQ-1 special case (SA-0154 D2): official cudaMalloc(0) → success
     * + NULL pointer, while the driver returns INVALID_VALUE for 0.
     * Runtime is more lenient than driver here — compat mirrors the
     * runtime (observed behavior; public doc silent). */
    if (size == 0) {
        *devPtr = NULL;
        return 0;
    }

    r = ocrtMalloc(devPtr, size);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaFree(void *devPtr)
{
    cudaError_t e;
    ocrt_result r;

    e = compat_ensure_init();
    if (e != 0) { compat_record(e); return e; }

    /* devPtr == NULL → driver no-op success (SA-0154 D7; public doc:
     * "If devPtr is 0, no operation is performed"). Double-free and
     * bogus pointers: driver pass-through (observed: InvalidValue). */
    r = ocrtFree(devPtr);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

/* official kind value → ocrt kind value. The public enums coincide for
 * the three device-involving directions (driver_types.h:1248-1250 vs
 * ocrt.h ocrt_memcpy_kind 1/2/3 — checked value-by-value). */
static ocrt_memcpy_kind compat_kind(enum cudaMemcpyKind kind)
{
    switch (kind) {
    case cudaMemcpyHostToDevice:   return OCRT_MEMCPY_HOST_TO_DEVICE;
    case cudaMemcpyDeviceToHost:   return OCRT_MEMCPY_DEVICE_TO_HOST;
    case cudaMemcpyDeviceToDevice: return OCRT_MEMCPY_DEVICE_TO_DEVICE;
    default:                       return OCRT_MEMCPY_HOST_TO_DEVICE;
        /* unreachable: callers pre-filter kinds */
    }
}

/* Shared implementation of cudaMemcpy / cudaMemcpyAsync (sync = stream
 * ignored). Returns the mapped result; records sticky on failure. */
static cudaError_t compat_memcpy_impl(void *dst, const void *src,
                                      size_t count, enum cudaMemcpyKind kind,
                                      cudaStream_t stream, int async)
{
    cudaError_t e;
    ocrt_result r;
    ocrt_stream s = NULL;
    int borrowed = 0;

    e = compat_ensure_init();
    if (e != 0) { compat_record(e); return e; }

    switch (kind) {
    case cudaMemcpyHostToHost:
        /* Host-to-host copy is a host-side operation — no device
         * involvement (public doc: it is one of the legal directions;
         * data-parity verified by the probe). Stream is irrelevant. */
        memcpy(dst, src, count);
        return 0;
    case cudaMemcpyHostToDevice:
    case cudaMemcpyDeviceToHost:
    case cudaMemcpyDeviceToDevice:
    case cudaMemcpyDefault:
        break;
    default:
        /* Public doc return list includes InvalidMemcpyDirection;
         * exact official code for a bogus kind recorded by the probe. */
        e = cudaErrorInvalidMemcpyDirection;
        compat_record(e);
        return e;
    }

    /* Foreign stream bridge (OQ-9): the handle IS a driver CUstream;
     * borrow it into an ocrt wrapper for the duration of the call.
     * NULL stream = legacy NULL stream — ocrt handles that natively. */
    if (async && stream != NULL) {
        r = ocrtStreamBorrow(&s, (void *)stream);
        if (r != OCRT_SUCCESS) {
            e = compat_map_error(r);
            compat_record(e);
            return e;
        }
        borrowed = 1;
    }

    if (async) {
        r = (kind == cudaMemcpyDefault)
            ? ocrtMemcpyAsyncDefault(dst, src, count, s)
            : ocrtMemcpyAsync(dst, src, count, compat_kind(kind), s);
    } else {
        r = (kind == cudaMemcpyDefault)
            ? ocrtMemcpyDefault(dst, src, count)
            : ocrtMemcpy(dst, src, count, compat_kind(kind));
    }

    if (borrowed) ocrtStreamRelease(s);

    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaMemcpy(void *dst, const void *src,
                                       size_t count, enum cudaMemcpyKind kind)
{
    return compat_memcpy_impl(dst, src, count, kind, NULL, 0);
}

OCRT_COMPAT_API cudaError_t cudaMemcpyAsync(void *dst, const void *src,
                                            size_t count,
                                            enum cudaMemcpyKind kind,
                                            cudaStream_t stream)
{
    return compat_memcpy_impl(dst, src, count, kind, stream, 1);
}

OCRT_COMPAT_API cudaError_t cudaMemset(void *devPtr, int value, size_t count)
{
    cudaError_t e;
    ocrt_result r;

    e = compat_ensure_init();
    if (e != 0) { compat_record(e); return e; }

    /* Byte semantics: the official cudaMemset writes the LOW 8 BITS of
     * the int (SA-0154 D5: 0x1A5 → every byte 0xA5); the driver's
     * cuMemsetD8_v2 takes an unsigned char. Truncation is the whole
     * mapping. */
    r = ocrtMemset(devPtr, (unsigned char)(value & 0xFF), count);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaMemsetAsync(void *devPtr, int value,
                                            size_t count,
                                            cudaStream_t stream)
{
    cudaError_t e;
    ocrt_result r;
    ocrt_stream s = NULL;
    int borrowed = 0;

    e = compat_ensure_init();
    if (e != 0) { compat_record(e); return e; }

    if (stream != NULL) {
        r = ocrtStreamBorrow(&s, (void *)stream);
        if (r != OCRT_SUCCESS) {
            e = compat_map_error(r);
            compat_record(e);
            return e;
        }
        borrowed = 1;
    }

    r = ocrtMemsetAsync(devPtr, (unsigned char)(value & 0xFF), count, s);

    if (borrowed) ocrtStreamRelease(s);

    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaMemGetInfo(size_t *free, size_t *total)
{
    cudaError_t e;
    ocrt_result r;
    size_t lf = 0, lt = 0;

    e = compat_ensure_init();
    if (e != 0) { compat_record(e); return e; }

    /* Official behavior (SA-0157 OQ-14 matrix): NULL out-parameters are
     * ACCEPTED — the non-NULL ones are written, and (NULL, NULL) is a
     * successful no-op. Implemented as scratch-query + selective copy so
     * every combination mirrors the official observation. */
    r = ocrtMemGetInfo(&lf, &lt);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    if (free != NULL) *free = lf;
    if (total != NULL) *total = lt;
    return 0;
}
