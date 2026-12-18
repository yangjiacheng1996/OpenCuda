/*
 * compat_stream.c — OpenCuda independent foundation: CUDA runtime
 *                   compatibility layer, streams + events family
 *                   (SA-0158 / T-foundation-compat-cudart-build).
 *
 * Handle model (OQ-9, mem.md §2.2 — the load-bearing finding):
 *   cudaStream_t / cudaEvent_t ARE driver CUstream / CUevent handles
 *   (public driver_types.h:2998/3003 typedefs point straight at the
 *   driver structs). So this family hands out the RAW driver handle from
 *   creation (ocrtStreamCreateRaw / ocrtEventCreateRaw — no ocrt wrapper,
 *   no registry), and consumes any handle (ours or a foreign one) through
 *   the existing ocrtStreamBorrow / ocrtEventBorrow bridge. Cross-API
 *   interop therefore works by construction: a stream created here can be
 *   passed to the official runtime's cudaStreamSynchronize and vice versa
 *   (probe-verified).
 *
 * Semantics per public cuda_runtime_api.h (decl lines cited inline in
 * ocrt_compat.h) + black-box differential (tests/ocrt_compat_ext_probe.c).
 *
 * Capture: this build never captures (graph/capture = compat-launch
 * scope), so cudaStreamIsCapturing reports cudaStreamCaptureStatusNone
 * for every stream — behaviorally identical to the official library on a
 * non-capturing stream (probe-verified on NULL + created streams).
 */
#include "ocrt.h"
#include "ocrt_compat.h"
#include "compat_internal.h"

/* ------------------------------------------------------------------ */
/* streams                                                             */
/* ------------------------------------------------------------------ */

OCRT_COMPAT_API cudaError_t cudaStreamCreate(cudaStream_t *pStream)
{
    return cudaStreamCreateWithFlags(pStream, cudaStreamDefault);
}

OCRT_COMPAT_API cudaError_t cudaStreamCreateWithFlags(cudaStream_t *pStream,
                                                      unsigned int flags)
{
    cudaError_t e;
    ocrt_result r;
    void *raw = NULL;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (pStream == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }

    /* flags pass through to the driver (unknown flag → driver's
     * INVALID_VALUE — observe, don't editorialize; ocrt.h contract). */
    r = ocrtStreamCreateRaw(&raw, flags);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    *pStream = (cudaStream_t)raw; /* OQ-9: the handle IS the stream */
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaStreamCreateWithPriority(cudaStream_t *pStream,
                                                         unsigned int flags,
                                                         int priority)
{
    cudaError_t e;
    ocrt_result r;
    void *raw = NULL;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (pStream == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }

    r = ocrtStreamCreateRawWithPriority(&raw, flags, priority);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    *pStream = (cudaStream_t)raw;
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaStreamDestroy(cudaStream_t stream)
{
    cudaError_t e;
    ocrt_result r;
    ocrt_stream s = NULL;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (stream == NULL) {
        /* Destroying the NULL (legacy) stream: the official API rejects
         * it (public doc: streams other than NULL are destroyable; the
         * probe records the official code for cudaStreamDestroy(NULL)). */
        e = cudaErrorInvalidResourceHandle;
        compat_record(e);
        return e;
    }

    /* Borrow + destroy: the wrapper is freed by ocrtStreamDestroy on
     * success; the driver handle is destroyed with it (we own it — we
     * created it raw, and foreign handles passed to Destroy are the
     * caller's ownership problem exactly as in the official API). */
    r = ocrtStreamBorrow(&s, (void *)stream);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    r = ocrtStreamDestroy(s);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaStreamSynchronize(cudaStream_t stream)
{
    cudaError_t e;
    ocrt_result r;
    ocrt_stream s = NULL;
    int borrowed = 0;

    e = compat_ensure();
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

    r = ocrtStreamSynchronize(s); /* NULL → legacy NULL stream */
    if (borrowed) ocrtStreamRelease(s);

    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaStreamQuery(cudaStream_t stream)
{
    cudaError_t e;
    ocrt_result r;
    ocrt_stream s = NULL;
    int borrowed = 0;

    e = compat_ensure();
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

    r = ocrtStreamQuery(s);
    if (borrowed) ocrtStreamRelease(s);

    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaStreamWaitEvent(cudaStream_t stream,
                                                cudaEvent_t event,
                                                unsigned int flags)
{
    cudaError_t e;
    ocrt_result r;
    ocrt_stream s = NULL;
    ocrt_event ev = NULL;
    int borrowed_s = 0, borrowed_e = 0;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (stream != NULL) {
        r = ocrtStreamBorrow(&s, (void *)stream);
        if (r != OCRT_SUCCESS) {
            e = compat_map_error(r);
            compat_record(e);
            return e;
        }
        borrowed_s = 1;
    }
    if (event != NULL) {
        /* Events: same identity story; borrow without ownership. */
        r = ocrtEventBorrow(&ev, (void *)event);
        if (r != OCRT_SUCCESS) {
            if (borrowed_s) ocrtStreamRelease(s);
            e = compat_map_error(r);
            compat_record(e);
            return e;
        }
        borrowed_e = 1;
    }

    r = ocrtStreamWaitEvent(s, ev, flags);

    if (borrowed_e) ocrtEventRelease(ev);
    if (borrowed_s) ocrtStreamRelease(s);

    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaStreamGetPriority(cudaStream_t hStream,
                                                  int *priority)
{
    cudaError_t e;
    ocrt_result r;
    ocrt_stream s = NULL;
    int borrowed = 0;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (priority == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }

    if (hStream != NULL) {
        r = ocrtStreamBorrow(&s, (void *)hStream);
        if (r != OCRT_SUCCESS) {
            e = compat_map_error(r);
            compat_record(e);
            return e;
        }
        borrowed = 1;
    }

    r = ocrtStreamGetPriority(s, priority);
    if (borrowed) ocrtStreamRelease(s);

    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaStreamIsCapturing(cudaStream_t stream,
                                                  enum cudaStreamCaptureStatus *pCaptureStatus)
{
    cudaError_t e;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (pCaptureStatus == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }

    /* This build never captures → the status of ANY stream (including
     * NULL) is "not capturing". Official behavior on non-capturing
     * streams: success + cudaStreamCaptureStatusNone — probe-verified
     * (ext probe E-S3), so this is behaviorally identical within this
     * build's capability surface. Once capture lands (compat-launch),
     * this becomes a real query. */
    (void)stream;
    *pCaptureStatus = cudaStreamCaptureStatusNone;
    return 0;
}

/* ------------------------------------------------------------------ */
/* events                                                              */
/* ------------------------------------------------------------------ */

OCRT_COMPAT_API cudaError_t cudaEventCreate(cudaEvent_t *event)
{
    return cudaEventCreateWithFlags(event, cudaEventDefault);
}

OCRT_COMPAT_API cudaError_t cudaEventCreateWithFlags(cudaEvent_t *event,
                                                     unsigned int flags)
{
    cudaError_t e;
    ocrt_result r;
    void *raw = NULL;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (event == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }

    r = ocrtEventCreateRaw(&raw, flags);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    *event = (cudaEvent_t)raw; /* OQ-9 identity */
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaEventDestroy(cudaEvent_t event)
{
    cudaError_t e;
    ocrt_result r;
    ocrt_event ev = NULL;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (event == NULL) {
        e = cudaErrorInvalidResourceHandle;
        compat_record(e);
        return e;
    }

    r = ocrtEventBorrow(&ev, (void *)event);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    r = ocrtEventDestroy(ev);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaEventRecord(cudaEvent_t event,
                                            cudaStream_t stream)
{
    return cudaEventRecordWithFlags(event, stream, cudaEventRecordDefault);
}

OCRT_COMPAT_API cudaError_t cudaEventRecordWithFlags(cudaEvent_t event,
                                                     cudaStream_t stream,
                                                     unsigned int flags)
{
    cudaError_t e;
    ocrt_result r;
    ocrt_stream s = NULL;
    ocrt_event ev = NULL;
    int borrowed_s = 0, borrowed_e = 0;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (stream != NULL) {
        r = ocrtStreamBorrow(&s, (void *)stream);
        if (r != OCRT_SUCCESS) {
            e = compat_map_error(r);
            compat_record(e);
            return e;
        }
        borrowed_s = 1;
    }
    if (event != NULL) {
        r = ocrtEventBorrow(&ev, (void *)event);
        if (r != OCRT_SUCCESS) {
            if (borrowed_s) ocrtStreamRelease(s);
            e = compat_map_error(r);
            compat_record(e);
            return e;
        }
        borrowed_e = 1;
    }

    r = ocrtEventRecordWithFlags(ev, s, flags);

    if (borrowed_e) ocrtEventRelease(ev);
    if (borrowed_s) ocrtStreamRelease(s);

    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaEventSynchronize(cudaEvent_t event)
{
    cudaError_t e;
    ocrt_result r;
    ocrt_event ev = NULL;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (event == NULL) {
        e = cudaErrorInvalidResourceHandle;
        compat_record(e);
        return e;
    }

    r = ocrtEventBorrow(&ev, (void *)event);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    r = ocrtEventSynchronize(ev);
    ocrtEventRelease(ev);

    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaEventQuery(cudaEvent_t event)
{
    cudaError_t e;
    ocrt_result r;
    ocrt_event ev = NULL;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (event == NULL) {
        e = cudaErrorInvalidResourceHandle;
        compat_record(e);
        return e;
    }

    r = ocrtEventBorrow(&ev, (void *)event);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    r = ocrtEventQuery(ev);
    ocrtEventRelease(ev);

    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaEventElapsedTime(float *ms,
                                                 cudaEvent_t start,
                                                 cudaEvent_t end)
{
    cudaError_t e;
    ocrt_result r;
    ocrt_event a = NULL, b = NULL;
    int ba = 0, bb = 0;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (ms == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }

    if (start != NULL) {
        r = ocrtEventBorrow(&a, (void *)start);
        if (r != OCRT_SUCCESS) {
            if (bb) ocrtEventRelease(b);
            e = compat_map_error(r);
            compat_record(e);
            return e;
        }
        ba = 1;
    }
    if (end != NULL) {
        r = ocrtEventBorrow(&b, (void *)end);
        if (r != OCRT_SUCCESS) {
            if (ba) ocrtEventRelease(a);
            e = compat_map_error(r);
            compat_record(e);
            return e;
        }
        bb = 1;
    }

    /* OBSERVED official behavior (SA-0158 E-E3, corrected): the official
     * cudaEventElapsedTime does NOT wait — a not-yet-completed event
     * reports the driver's NOT_READY (600) straight through (first probe
     * run: both sides 600 immediately after record). Compat therefore
     * passes through, same as every other driver-backed entry. */
    r = ocrtEventElapsedTime(ms, a, b);

    if (bb) ocrtEventRelease(b);
    if (ba) ocrtEventRelease(a);

    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}
