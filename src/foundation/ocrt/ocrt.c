/*
 * ocrt.c — independent runtime memory + streams/events service on top of
 * the driver API.
 *
 * The whole "foundation runtime" in one idea: the official runtime API
 * (cudaMalloc & co.) is, behaviorally, a thin manager over device memory
 * inside a per-thread *current context*. The driver API exposes exactly
 * those mechanisms (cuMemAlloc_v2 & co.) but makes context management
 * explicit. So the independent implementation is:
 *
 *   1. load the driver (dlopen, ocrt_driver.c),
 *   2. cuInit + pick a device + retain & set its PRIMARY context
 *      (the same context object the official runtime uses — this is what
 *      makes ocrtMalloc'd pointers interchangeable with cudaMalloc'd ones,
 *      verified by the differential probe),
 *   3. expose ocrt* names over the driver memory entry points.
 *
 * No official userspace library is referenced anywhere (AGENTS.md §9
 * decision 3: greenfield, forwarding layer hidden).
 */
#include "ocrt.h"
#include "ocrt_driver.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* state                                                               */
/* ------------------------------------------------------------------ */

static struct {
    int loaded;                 /* driver table resolved              */
    int inited;                 /* cuInit done, primary ctx retained  */
    unsigned init_count;        /* refcount: ocrtInit - ocrtShutdown  */
    int device_ordinal;         /* device ocrt serves (spike: 0)      */
    ocrt_cudevice device;
    ocrt_cucontext context;     /* retained primary context           */
    ocrt_driver_api drv;
    char load_error[256];
} g;

static ocrt_result require_init(void)
{
    /* Driver-style contract: any service call before successful init
     * reports CUDA_ERROR_NOT_INITIALIZED (3), regardless of *why* init
     * has not happened (never called, or failed — the cause is reported
     * by ocrtInit itself and via ocrtErrorString). */
    if (!g.inited) return OCRT_ERROR_NOT_INITIALIZED;
    return OCRT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* lifecycle                                                           */
/* ------------------------------------------------------------------ */

ocrt_result ocrtInit(void)
{
    ocrt_result r;
    int count = 0;

    if (g.loaded && g.inited) {
        g.init_count++; /* idempotent: extra refs need extra shutdowns */
        return OCRT_SUCCESS;
    }

    if (!g.loaded) {
        if (ocrt_driver_load(&g.drv, NULL, g.load_error,
                             sizeof(g.load_error)) != 0) {
            fprintf(stderr, "ocrt: %s\n", g.load_error);
            return OCRT_ERR_NO_DRIVER;
        }
        g.loaded = 1;
    }

    r = g.drv.cuInit(0u);
    if (r != OCRT_CU_SUCCESS) return r;

    r = g.drv.cuDeviceGetCount(&count);
    if (r != OCRT_CU_SUCCESS) return r;
    if (count <= 0) return OCRT_ERROR_INVALID_VALUE; /* no GPU to serve */

    r = g.drv.cuDeviceGet(&g.device, g.device_ordinal);
    if (r != OCRT_CU_SUCCESS) return r;

    /* Retain the primary context — the same context the official runtime
     * API lazily creates and uses. Retaining (not creating a fresh ctx)
     * is what keeps our allocations in the runtime-visible address space. */
    r = g.drv.cuDevicePrimaryCtxRetain(&g.context, g.device);
    if (r != OCRT_CU_SUCCESS) return r;

    r = g.drv.cuCtxSetCurrent(g.context);
    if (r != OCRT_CU_SUCCESS) return r;

    g.inited = 1;
    g.init_count = 1;
    return OCRT_SUCCESS;
}

ocrt_result ocrtShutdown(void)
{
    ocrt_result r;

    if (!g.inited) {
        return g.loaded ? OCRT_SUCCESS : OCRT_ERROR_DEINITIALIZED;
    }
    if (g.init_count > 1) {
        g.init_count--; /* matched ocrtInit; stay up */
        return OCRT_SUCCESS;
    }

    /* Drop current-context binding first, then our primary-ctx reference.
     * The context itself lives on while anyone else (e.g. the official
     * runtime in the same process) holds references. */
    (void)g.drv.cuCtxSetCurrent(NULL);
    r = g.drv.cuDevicePrimaryCtxRelease(g.device);
    g.inited = 0;
    g.init_count = 0;
    return r;
}

/* ------------------------------------------------------------------ */
/* memory service                                                      */
/* ------------------------------------------------------------------ */

ocrt_result ocrtMalloc(void **devPtr, size_t bytes)
{
    ocrt_cudeviceptr ptr = 0;
    ocrt_result r;
    ocrt_result need = require_init();

    if (need != OCRT_SUCCESS) return need;
    if (devPtr == NULL) return OCRT_ERROR_INVALID_VALUE;

    /* bytes == 0 is deliberately NOT pre-checked: the driver documents
     * CUDA_ERROR_INVALID_VALUE for it, and passing through keeps our error
     * behavior identical to the driver's (differential principle: observe,
     * don't editorialize). */
    r = g.drv.cuMemAlloc_v2(&ptr, bytes);
    if (r == OCRT_CU_SUCCESS) {
        *devPtr = (void *)(uintptr_t)ptr;
    }
    return r;
}

ocrt_result ocrtFree(void *devPtr)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    return g.drv.cuMemFree_v2((ocrt_cudeviceptr)(uintptr_t)devPtr);
}

ocrt_result ocrtMemcpy(void *dst, const void *src, size_t bytes,
                       ocrt_memcpy_kind kind)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;

    switch (kind) {
    case OCRT_MEMCPY_HOST_TO_DEVICE:
        return g.drv.cuMemcpyHtoD_v2((ocrt_cudeviceptr)(uintptr_t)dst, src, bytes);
    case OCRT_MEMCPY_DEVICE_TO_HOST:
        return g.drv.cuMemcpyDtoH_v2(dst, (ocrt_cudeviceptr)(uintptr_t)src, bytes);
    case OCRT_MEMCPY_DEVICE_TO_DEVICE:
        return g.drv.cuMemcpyDtoD_v2((ocrt_cudeviceptr)(uintptr_t)dst,
                                     (ocrt_cudeviceptr)(uintptr_t)src, bytes);
    default:
        return OCRT_ERROR_INVALID_VALUE;
    }
}

ocrt_result ocrtMemset(void *devPtr, unsigned char value, size_t bytes)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    return g.drv.cuMemsetD8_v2((ocrt_cudeviceptr)(uintptr_t)devPtr, value, bytes);
}

ocrt_result ocrtMemGetInfo(size_t *freeBytes, size_t *totalBytes)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    if (freeBytes == NULL || totalBytes == NULL) return OCRT_ERROR_INVALID_VALUE;
    return g.drv.cuMemGetInfo_v2(freeBytes, totalBytes);
}

/* ------------------------------------------------------------------ */
/* streams service (SA-0155)                                          */
/*                                                                     */
/* Design note: ocrt_stream is a one-field wrapper around the driver   */
/* handle, not the handle itself. Two reasons: (1) ocrt.h stays free   */
/* of driver types — the driver vocabulary never leaks upward;         */
/* (2) it gives the production layer a natural anchor for per-handle   */
/* bookkeeping (thread model OQ-3, future handle registries).          */
/* ------------------------------------------------------------------ */

struct ocrt_stream_st { ocrt_custream drv; };
struct ocrt_event_st  { ocrt_cuevent  drv; };

ocrt_result ocrtStreamCreate(ocrt_stream *stream, unsigned int flags)
{
    ocrt_result need = require_init();
    struct ocrt_stream_st *s;

    if (need != OCRT_SUCCESS) return need;
    if (stream == NULL) return OCRT_ERROR_INVALID_VALUE;
    *stream = NULL; /* on failure the caller sees NULL, never a half-handle */

    s = (struct ocrt_stream_st *)malloc(sizeof(*s));
    if (s == NULL) return OCRT_ERROR_OUT_OF_MEMORY;

    /* flags are passed through verbatim (unknown flag → driver's
     * INVALID_VALUE; observe, don't editorialize — differential principle) */
    ocrt_curesult r = g.drv.cuStreamCreate(&s->drv, flags);
    if (r != OCRT_CU_SUCCESS) {
        free(s);
        return r;
    }
    *stream = s;
    return OCRT_SUCCESS;
}

ocrt_result ocrtStreamDestroy(ocrt_stream stream)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    if (stream == NULL) return OCRT_ERROR_INVALID_VALUE; /* no legacy-destroy */

    ocrt_curesult r = g.drv.cuStreamDestroy_v2(stream->drv);
    if (r == OCRT_CU_SUCCESS) free(stream);
    return r;
}

ocrt_result ocrtStreamSynchronize(ocrt_stream stream)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    /* stream == NULL → legacy NULL stream (driver semantics, legal) */
    return g.drv.cuStreamSynchronize(stream != NULL ? stream->drv : NULL);
}

ocrt_result ocrtStreamQuery(ocrt_stream stream)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    return g.drv.cuStreamQuery(stream != NULL ? stream->drv : NULL);
}

/* ------------------------------------------------------------------ */
/* events service (SA-0155)                                           */
/* ------------------------------------------------------------------ */

ocrt_result ocrtEventCreate(ocrt_event *event, unsigned int flags)
{
    ocrt_result need = require_init();
    struct ocrt_event_st *e;

    if (need != OCRT_SUCCESS) return need;
    if (event == NULL) return OCRT_ERROR_INVALID_VALUE;
    *event = NULL;

    e = (struct ocrt_event_st *)malloc(sizeof(*e));
    if (e == NULL) return OCRT_ERROR_OUT_OF_MEMORY;

    ocrt_curesult r = g.drv.cuEventCreate(&e->drv, flags);
    if (r != OCRT_CU_SUCCESS) {
        free(e);
        return r;
    }
    *event = e;
    return OCRT_SUCCESS;
}

ocrt_result ocrtEventDestroy(ocrt_event event)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    if (event == NULL) return OCRT_ERROR_INVALID_VALUE;

    ocrt_curesult r = g.drv.cuEventDestroy_v2(event->drv);
    if (r == OCRT_CU_SUCCESS) free(event);
    return r;
}

ocrt_result ocrtEventRecord(ocrt_event event, ocrt_stream stream)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    if (event == NULL) return OCRT_ERROR_INVALID_VALUE;
    return g.drv.cuEventRecord(event->drv,
                               stream != NULL ? stream->drv : NULL);
}

ocrt_result ocrtEventSynchronize(ocrt_event event)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    if (event == NULL) return OCRT_ERROR_INVALID_VALUE;
    return g.drv.cuEventSynchronize(event->drv);
}

ocrt_result ocrtEventQuery(ocrt_event event)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    if (event == NULL) return OCRT_ERROR_INVALID_VALUE;
    return g.drv.cuEventQuery(event->drv);
}

ocrt_result ocrtEventElapsedTime(float *milliseconds, ocrt_event start,
                                  ocrt_event end)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    if (milliseconds == NULL) return OCRT_ERROR_INVALID_VALUE;
    /* Driver contract: both events must be timing-enabled and recorded in
     * the same context; non-timing events are rejected by the driver
     * itself (observed by the differential probe), not pre-checked here. */
    if (start == NULL || end == NULL) return OCRT_ERROR_INVALID_VALUE;
    return g.drv.cuEventElapsedTime_v2(milliseconds, start->drv, end->drv);
}

/* ------------------------------------------------------------------ */
/* stream-ordered (asynchronous) memory (SA-0155)                      */
/* ------------------------------------------------------------------ */

ocrt_result ocrtMemcpyAsync(void *dst, const void *src, size_t bytes,
                            ocrt_memcpy_kind kind, ocrt_stream stream)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;

    ocrt_custream h = (stream != NULL) ? stream->drv : NULL;
    switch (kind) {
    case OCRT_MEMCPY_HOST_TO_DEVICE:
        return g.drv.cuMemcpyHtoDAsync_v2((ocrt_cudeviceptr)(uintptr_t)dst,
                                          src, bytes, h);
    case OCRT_MEMCPY_DEVICE_TO_HOST:
        return g.drv.cuMemcpyDtoHAsync_v2(dst,
                                          (ocrt_cudeviceptr)(uintptr_t)src,
                                          bytes, h);
    case OCRT_MEMCPY_DEVICE_TO_DEVICE:
        return g.drv.cuMemcpyDtoDAsync_v2((ocrt_cudeviceptr)(uintptr_t)dst,
                                          (ocrt_cudeviceptr)(uintptr_t)src,
                                          bytes, h);
    default:
        return OCRT_ERROR_INVALID_VALUE;
    }
}

ocrt_result ocrtMemsetAsync(void *devPtr, unsigned char value, size_t bytes,
                            ocrt_stream stream)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    return g.drv.cuMemsetD8Async((ocrt_cudeviceptr)(uintptr_t)devPtr, value,
                                 bytes, (stream != NULL) ? stream->drv : NULL);
}

/* ------------------------------------------------------------------ */
/* module / function / launch service (SA-0156)                       */
/*                                                                     */
/* Same wrapper design as streams/events: ocrt_module and             */
/* ocrt_function are one-field wrappers around driver handles, so     */
/* ocrt.h stays free of driver types. A CUfunction belongs to the      */
/* module it was looked up in and dies with cuModuleUnload (driver    */
/* contract — we do not track that; the caller must not use a          */
/* function after unloading its module).                               */
/* ------------------------------------------------------------------ */

struct ocrt_module_st   { ocrt_cumodule drv; };
struct ocrt_function_st { ocrt_cufunc   drv; };

ocrt_result ocrtModuleLoad(ocrt_module *module, const char *fname)
{
    ocrt_result need = require_init();
    struct ocrt_module_st *m;

    if (need != OCRT_SUCCESS) return need;
    if (module == NULL || fname == NULL) return OCRT_ERROR_INVALID_VALUE;
    *module = NULL; /* on failure the caller sees NULL, never a half-handle */

    m = (struct ocrt_module_st *)malloc(sizeof(*m));
    if (m == NULL) return OCRT_ERROR_OUT_OF_MEMORY;

    /* image format / device compatibility is the driver's call
     * (observe, don't editorialize — differential principle) */
    ocrt_curesult r = g.drv.cuModuleLoad(&m->drv, fname);
    if (r != OCRT_CU_SUCCESS) {
        free(m);
        return r;
    }
    *module = m;
    return OCRT_SUCCESS;
}

ocrt_result ocrtModuleLoadData(ocrt_module *module, const void *image)
{
    ocrt_result need = require_init();
    struct ocrt_module_st *m;

    if (need != OCRT_SUCCESS) return need;
    if (module == NULL || image == NULL) return OCRT_ERROR_INVALID_VALUE;
    *module = NULL;

    m = (struct ocrt_module_st *)malloc(sizeof(*m));
    if (m == NULL) return OCRT_ERROR_OUT_OF_MEMORY;

    /* NOTE: the driver may reference `image` beyond this call for lazily
     * loaded kernels — documented contract: caller keeps the buffer
     * valid and unmodified (ocrt.h). */
    ocrt_curesult r = g.drv.cuModuleLoadData(&m->drv, image);
    if (r != OCRT_CU_SUCCESS) {
        free(m);
        return r;
    }
    *module = m;
    return OCRT_SUCCESS;
}

ocrt_result ocrtModuleUnload(ocrt_module module)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    if (module == NULL) return OCRT_ERROR_INVALID_VALUE;

    ocrt_curesult r = g.drv.cuModuleUnload(module->drv);
    if (r == OCRT_CU_SUCCESS) free(module);
    return r;
}

ocrt_result ocrtGetFunction(ocrt_function *function, ocrt_module module,
                            const char *name)
{
    ocrt_result need = require_init();
    struct ocrt_function_st *f;

    if (need != OCRT_SUCCESS) return need;
    if (function == NULL || module == NULL || name == NULL)
        return OCRT_ERROR_INVALID_VALUE;
    *function = NULL;

    f = (struct ocrt_function_st *)malloc(sizeof(*f));
    if (f == NULL) return OCRT_ERROR_OUT_OF_MEMORY;

    /* missing kernel name → driver's NOT_FOUND (500), passed through */
    ocrt_curesult r = g.drv.cuModuleGetFunction(&f->drv, module->drv, name);
    if (r != OCRT_CU_SUCCESS) {
        free(f);
        return r;
    }
    *function = f;
    return OCRT_SUCCESS;
}

ocrt_result ocrtLaunchKernel(ocrt_function function,
                             unsigned int grid_x, unsigned int grid_y,
                             unsigned int grid_z,
                             unsigned int block_x, unsigned int block_y,
                             unsigned int block_z,
                             unsigned int shared_mem_bytes,
                             ocrt_stream stream,
                             void **kernel_params, void **extra)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;

    /* NULL function/event handles pass through to the driver (it reports
     * them per its own contract) — the wrapper only guards its own
     * dereference. stream == NULL → legacy NULL stream (driver semantics). */
    return g.drv.cuLaunchKernel(function != NULL ? function->drv : NULL,
                                grid_x, grid_y, grid_z,
                                block_x, block_y, block_z,
                                shared_mem_bytes,
                                (stream != NULL) ? stream->drv : NULL,
                                kernel_params, extra);
}

ocrt_result ocrtStreamWaitEvent(ocrt_stream stream, ocrt_event event,
                                unsigned int flags)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;

    /* stream may be NULL (legacy stream). event NULL / unrecorded →
     * driver's call (observe, don't editorialize). */
    return g.drv.cuStreamWaitEvent((stream != NULL) ? stream->drv : NULL,
                                   (event != NULL) ? event->drv : NULL,
                                   flags);
}

/* ------------------------------------------------------------------ */
/* SA-0157 additions: compat-layer support services                   */
/* (pure additions — nothing above changed behavior)                  */
/* ------------------------------------------------------------------ */

/* Classify a pointer for Default-direction inference (SA-0157 OQ-13).
 *
 * Data (OQ-13 experiment, 2026-12-18): cuPointerGetAttribute(MEMORY_TYPE)
 * REJECTS plain unregistered host pointers (→ INVALID_VALUE 1), while it
 * recognizes driver-side allocations (device memory → DEVICE 2; pinned /
 * registered host → HOST 1). The official runtime's cudaMemcpyDefault
 * nevertheless accepts plain host pointers (SA-0157 compat probe P9:
 * official Default H2D/D2H with stack buffers → success). Inference must
 * therefore treat a REJECTED query as "not a known device pointer" =
 * host. Consequence: a pair of garbage pointers classifies as HtoH and
 * memcpys (would fault on truly invalid addresses) — the official API
 * documents mismatched-direction pairs as undefined behavior anyway
 * (cuda_runtime_api.h:5926-5929), so the contract is mirrored, not
 * exceeded. Array/unified (managed) pointers classify as non-device;
 * they cannot arise from the compat memory family (no such allocation
 * entry points exist in v1) — recorded as a v1 scope limit.
 *
 * Returns 0 with *is_device set, or a driver error code to propagate. */
static int ocrt_classify_for_default(ocrt_cudeviceptr ptr, int *is_device)
{
    int type = 0;
    ocrt_curesult r = g.drv.cuPointerGetAttribute(&type,
                            OCRT_CU_POINTER_ATTRIBUTE_MEMORY_TYPE, ptr);
    if (r == OCRT_CU_SUCCESS) {
        *is_device = (type == OCRT_CU_MEMORYTYPE_DEVICE);
        return OCRT_CU_SUCCESS;
    }
    if (r == OCRT_CU_ERROR_INVALID_VALUE) {
        *is_device = 0; /* plain host memory (or garbage) — see above */
        return OCRT_CU_SUCCESS;
    }
    return r;
}

/* Infer copy direction from pointer memory types and dispatch. */
static ocrt_result ocrtMemcpyDefaultImpl(void *dst, const void *src,
                                         size_t bytes, int async,
                                         ocrt_custream h)
{
    int src_dev = 0, dst_dev = 0;
    ocrt_curesult r;

    r = ocrt_classify_for_default((ocrt_cudeviceptr)(uintptr_t)src, &src_dev);
    if (r != OCRT_CU_SUCCESS) return r;
    r = ocrt_classify_for_default((ocrt_cudeviceptr)(uintptr_t)dst, &dst_dev);
    if (r != OCRT_CU_SUCCESS) return r;

    if (dst_dev && !src_dev) {
        if (async)
            return g.drv.cuMemcpyHtoDAsync_v2((ocrt_cudeviceptr)(uintptr_t)dst,
                                              src, bytes, h);
        return g.drv.cuMemcpyHtoD_v2((ocrt_cudeviceptr)(uintptr_t)dst, src,
                                     bytes);
    }
    if (!dst_dev && src_dev) {
        if (async)
            return g.drv.cuMemcpyDtoHAsync_v2(dst,
                                              (ocrt_cudeviceptr)(uintptr_t)src,
                                              bytes, h);
        return g.drv.cuMemcpyDtoH_v2(dst, (ocrt_cudeviceptr)(uintptr_t)src,
                                     bytes);
    }
    if (dst_dev && src_dev) {
        if (async)
            return g.drv.cuMemcpyDtoDAsync_v2((ocrt_cudeviceptr)(uintptr_t)dst,
                                              (ocrt_cudeviceptr)(uintptr_t)src,
                                              bytes, h);
        return g.drv.cuMemcpyDtoD_v2((ocrt_cudeviceptr)(uintptr_t)dst,
                                     (ocrt_cudeviceptr)(uintptr_t)src, bytes);
    }
    /* both sides non-device → host-side copy (HtoH semantics; no driver
     * involvement — same choice the official runtime makes for plain
     * host pairs, verified by the SA-0157 probe). */
    memcpy(dst, src, bytes);
    return OCRT_SUCCESS;
}

ocrt_result ocrtMemcpyDefault(void *dst, const void *src, size_t bytes)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    return ocrtMemcpyDefaultImpl(dst, src, bytes, 0, NULL);
}

ocrt_result ocrtMemcpyAsyncDefault(void *dst, const void *src, size_t bytes,
                                   ocrt_stream stream)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    return ocrtMemcpyDefaultImpl(dst, src, bytes, 1,
                                 (stream != NULL) ? stream->drv : NULL);
}

ocrt_result ocrtStreamBorrow(ocrt_stream *stream, void *driver_handle)
{
    struct ocrt_stream_st *s;

    if (stream == NULL) return OCRT_ERROR_INVALID_VALUE;
    *stream = NULL; /* on failure the caller sees NULL, never a half-handle */

    s = (struct ocrt_stream_st *)malloc(sizeof(*s));
    if (s == NULL) return OCRT_ERROR_OUT_OF_MEMORY;

    /* No driver call: the handle belongs to its creator (contract in
     * ocrt.h — wrapper must not be destroyed through ocrtStreamDestroy). */
    s->drv = (ocrt_custream)driver_handle;
    *stream = s;
    return OCRT_SUCCESS;
}

void ocrtStreamRelease(ocrt_stream stream)
{
    /* frees the Borrow wrapper only — never touches the driver handle */
    free(stream);
}

/* SA-0158: event-side twin of ocrtStreamBorrow/Release (same contract —
 * wrap a caller-owned driver CUevent without ownership). */
ocrt_result ocrtEventBorrow(ocrt_event *event, void *driver_handle)
{
    struct ocrt_event_st *e;

    if (event == NULL) return OCRT_ERROR_INVALID_VALUE;
    *event = NULL; /* on failure the caller sees NULL, never a half-handle */

    e = (struct ocrt_event_st *)malloc(sizeof(*e));
    if (e == NULL) return OCRT_ERROR_OUT_OF_MEMORY;

    e->drv = (ocrt_cuevent)driver_handle;
    *event = e;
    return OCRT_SUCCESS;
}

void ocrtEventRelease(ocrt_event event)
{
    /* frees the Borrow wrapper only — never touches the driver handle */
    free(event);
}

/* ------------------------------------------------------------------ */
/* introspection                                                       */
/* ------------------------------------------------------------------ */

ocrt_result ocrtDeviceName(char *buf, int bufLen)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    if (buf == NULL || bufLen <= 0) return OCRT_ERROR_INVALID_VALUE;
    return g.drv.cuDeviceGetName(buf, bufLen, g.device);
}

const char *ocrtErrorString(ocrt_result r)
{
    const char *s = NULL;

    if (r == OCRT_ERR_NO_DRIVER) return "OCRT_ERR_NO_DRIVER (driver not loadable)";
    if (g.loaded) {
        (void)g.drv.cuGetErrorString((ocrt_curesult)r, &s);
    }
    return (s != NULL) ? s : "OCRT_ERR (unknown)";
}

int ocrtDriverVersion(void)
{
    int v = -1;
    if (!g.loaded) return -1;
    if (g.drv.cuDriverGetVersion(&v) != OCRT_CU_SUCCESS) return -1;
    return v;
}

/* ------------------------------------------------------------------ */
/* SA-0158 additions: thread model + device/priority/host services   */
/* (pure additions — nothing above changed)                          */
/* ------------------------------------------------------------------ */

ocrt_result ocrtThreadEnsureCtx(void)
{
    ocrt_result need = require_init();
    ocrt_cucontext ctx = NULL;
    ocrt_curesult r;

    if (need != OCRT_SUCCESS) return need;

    /* Fast path: this thread already has a current context (the driver's
     * current-context state is per-thread — mem.md §2.3 axis 12b/12d). */
    r = g.drv.cuCtxGetCurrent(&ctx);
    if (r != OCRT_CU_SUCCESS) return r;
    if (ctx != NULL) return OCRT_SUCCESS;

    /* Lazy bind (axis 12c): retain the primary context of the ocrt device
     * and make it current for THIS thread. Retain (not a fresh context)
     * keeps us in the runtime-visible address space (foundation §2.2). */
    r = g.drv.cuDevicePrimaryCtxRetain(&ctx, g.device);
    if (r != OCRT_CU_SUCCESS) return r;
    return g.drv.cuCtxSetCurrent(ctx);
}

ocrt_result ocrtGetDevice(int *ordinal)
{
    ocrt_result need = require_init();
    ocrt_cudevice dev = 0;
    ocrt_curesult r;

    if (need != OCRT_SUCCESS) return need;
    if (ordinal == NULL) return OCRT_ERROR_INVALID_VALUE;

    /* Base name: cudaGetDevice corresponds to cuCtxGetDevice (cuda.h
     * doc); the _v2 export is a different explicit-ctx function. */
    r = g.drv.cuCtxGetDevice(&dev);
    if (r != OCRT_CU_SUCCESS) return r;
    *ordinal = (int)dev;
    return OCRT_SUCCESS;
}

ocrt_result ocrtSetDevice(int ordinal)
{
    ocrt_result need = require_init();
    ocrt_cudevice dev;
    ocrt_cucontext ctx = NULL;
    ocrt_curesult r;

    if (need != OCRT_SUCCESS) return need;

    /* Validate through the driver: invalid ordinal → the driver's own
     * CUDA_ERROR_INVALID_DEVICE (101), passed through (observe, don't
     * editorialize). */
    r = g.drv.cuDeviceGet(&dev, ordinal);
    if (r != OCRT_CU_SUCCESS) return r;

    /* Primary-context route (same mechanism as ocrtInit, per-thread):
     * retain + make current. v1 has no release bookkeeping — see ocrt.h. */
    r = g.drv.cuDevicePrimaryCtxRetain(&ctx, dev);
    if (r != OCRT_CU_SUCCESS) return r;
    return g.drv.cuCtxSetCurrent(ctx);
}

ocrt_result ocrtDeviceCount(int *count)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    if (count == NULL) return OCRT_ERROR_INVALID_VALUE;
    return g.drv.cuDeviceGetCount(count);
}

ocrt_result ocrtDeviceGetAttribute(int *value, int attr, int ordinal)
{
    ocrt_result need = require_init();
    ocrt_cudevice dev;
    ocrt_curesult r;

    if (need != OCRT_SUCCESS) return need;
    if (value == NULL) return OCRT_ERROR_INVALID_VALUE;

    r = g.drv.cuDeviceGet(&dev, ordinal);
    if (r != OCRT_CU_SUCCESS) return r;
    return g.drv.cuDeviceGetAttribute(value, attr, dev);
}

ocrt_result ocrtDeviceSynchronize(void)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    return g.drv.cuCtxSynchronize();
}

ocrt_result ocrtDeviceTotalMem(size_t *bytes, int ordinal)
{
    ocrt_result need = require_init();
    ocrt_cudevice dev;
    ocrt_curesult r;

    if (need != OCRT_SUCCESS) return need;
    if (bytes == NULL) return OCRT_ERROR_INVALID_VALUE;

    r = g.drv.cuDeviceGet(&dev, ordinal);
    if (r != OCRT_CU_SUCCESS) return r;
    return g.drv.cuDeviceTotalMem_v2(bytes, dev);
}

ocrt_result ocrtDeviceUuid(char uuid[16], int ordinal)
{
    ocrt_result need = require_init();
    ocrt_cudevice dev;
    ocrt_curesult r;

    if (need != OCRT_SUCCESS) return need;
    if (uuid == NULL) return OCRT_ERROR_INVALID_VALUE;

    r = g.drv.cuDeviceGet(&dev, ordinal);
    if (r != OCRT_CU_SUCCESS) return r;
    return g.drv.cuDeviceGetUuid(uuid, dev); /* dlsym: cuDeviceGetUuid_v2 */
}

ocrt_result ocrtDeviceLuid(char *luid, unsigned int *nodeMask, int ordinal)
{
    ocrt_result need = require_init();
    ocrt_cudevice dev;
    ocrt_curesult r;

    if (need != OCRT_SUCCESS) return need;
    if (luid == NULL || nodeMask == NULL) return OCRT_ERROR_INVALID_VALUE;

    r = g.drv.cuDeviceGet(&dev, ordinal);
    if (r != OCRT_CU_SUCCESS) return r;
    return g.drv.cuDeviceGetLuid(luid, nodeMask, dev);
}

ocrt_result ocrtDeviceCanAccessPeer(int *canAccess, int ordinal,
                                    int peerOrdinal)
{
    ocrt_result need = require_init();
    ocrt_cudevice dev, peer;
    ocrt_curesult r;

    if (need != OCRT_SUCCESS) return need;
    if (canAccess == NULL) return OCRT_ERROR_INVALID_VALUE;

    r = g.drv.cuDeviceGet(&dev, ordinal);
    if (r != OCRT_CU_SUCCESS) return r;
    r = g.drv.cuDeviceGet(&peer, peerOrdinal);
    if (r != OCRT_CU_SUCCESS) return r;
    return g.drv.cuDeviceCanAccessPeer(canAccess, dev, peer);
}

/* ---- raw-handle stream/event creation (OQ-9 identity route) -------- */

ocrt_result ocrtStreamCreateRaw(void **raw, unsigned int flags)
{
    ocrt_result need = require_init();
    ocrt_curesult r;

    if (need != OCRT_SUCCESS) return need;
    if (raw == NULL) return OCRT_ERROR_INVALID_VALUE;
    *raw = NULL;

    r = g.drv.cuStreamCreate((ocrt_custream *)raw, flags);
    return r;
}

ocrt_result ocrtStreamCreateRawWithPriority(void **raw, unsigned int flags,
                                            int priority)
{
    ocrt_result need = require_init();
    ocrt_curesult r;

    if (need != OCRT_SUCCESS) return need;
    if (raw == NULL) return OCRT_ERROR_INVALID_VALUE;
    *raw = NULL;

    r = g.drv.cuStreamCreateWithPriority((ocrt_custream *)raw, flags,
                                         priority);
    return r;
}

ocrt_result ocrtEventCreateRaw(void **raw, unsigned int flags)
{
    ocrt_result need = require_init();
    ocrt_curesult r;

    if (need != OCRT_SUCCESS) return need;
    if (raw == NULL) return OCRT_ERROR_INVALID_VALUE;
    *raw = NULL;

    r = g.drv.cuEventCreate((ocrt_cuevent *)raw, flags);
    return r;
}

ocrt_result ocrtStreamGetPriority(ocrt_stream stream, int *priority)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    if (stream == NULL || priority == NULL) return OCRT_ERROR_INVALID_VALUE;
    return g.drv.cuStreamGetPriority(stream->drv, priority);
}

ocrt_result ocrtEventRecordWithFlags(ocrt_event event, ocrt_stream stream,
                                     unsigned int flags)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    if (event == NULL) return OCRT_ERROR_INVALID_VALUE;
    return g.drv.cuEventRecordWithFlags(event->drv,
                                        (stream != NULL) ? stream->drv
                                                         : NULL,
                                        flags);
}

ocrt_result ocrtCtxGetStreamPriorityRange(int *leastPriority,
                                          int *greatestPriority)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    if (leastPriority == NULL || greatestPriority == NULL)
        return OCRT_ERROR_INVALID_VALUE;
    return g.drv.cuCtxGetStreamPriorityRange(leastPriority, greatestPriority);
}

/* ---- host (pinned) memory (OQ-21) ---------------------------------- */

ocrt_result ocrtHostAlloc(void **ptr, size_t bytes, unsigned int flags)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    if (ptr == NULL) return OCRT_ERROR_INVALID_VALUE;
    *ptr = NULL;
    return g.drv.cuMemHostAlloc(ptr, bytes, flags);
}

ocrt_result ocrtHostFree(void *ptr)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    return g.drv.cuMemFreeHost(ptr);
}

ocrt_result ocrtHostRegister(void *ptr, size_t bytes, unsigned int flags)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    /* dlsym bound cuMemHostRegister_v2 (public cuda.h alias) */
    return g.drv.cuMemHostRegister(ptr, bytes, flags);
}

ocrt_result ocrtHostUnregister(void *ptr)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    return g.drv.cuMemHostUnregister(ptr);
}

/* ------------------------------------------------------------------ */
/* SA-0159 addition: pointer attribute query (pure addition — no       */
/* existing function changed)                                          */
/* ------------------------------------------------------------------ */

ocrt_result ocrtPointerGetAttribute(int attr, void *data, void *ptr)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    if (data == NULL || ptr == NULL) return OCRT_ERROR_INVALID_VALUE;
    return g.drv.cuPointerGetAttribute(data, attr,
                                       (ocrt_cudeviceptr)(uintptr_t)ptr);
}

ocrt_result ocrtStreamGetCaptureInfo(void *stream, int *status,
                                     unsigned long long *id, void **graph,
                                     const void **deps, const void **edgeData,
                                     size_t *numDeps)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    return g.drv.cuStreamGetCaptureInfo_v3((ocrt_custream)stream, status,
                                           id, graph, deps, edgeData,
                                           numDeps);
}

ocrt_result ocrtDriverEntryPoint(const char *symbol, void **fn,
                                 int cudaVersion, unsigned long long flags,
                                 int *status)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    if (symbol == NULL || fn == NULL) return OCRT_ERROR_INVALID_VALUE;
    return g.drv.cuGetProcAddress(symbol, fn, cudaVersion, flags, status);
}

/* ------------------------------------------------------------------ */
/* SA-0162 additions: function attribute + occupancy (pure additions — */
/* no existing function changed; the flash-attention unblock)         */
/*                                                                    */
/* Driver pass-throughs; semantics stay driver-owned (public cuda.h:  */
/* 17190 / 17257 / 21626 / 21673). NULL function passes through to    */
/* the driver (ocrtLaunchKernel precedent) — the wrapper only guards   */
/* its own dereference.                                                */
/* ------------------------------------------------------------------ */

ocrt_result ocrtFuncGetAttribute(int *pi, int attr, ocrt_function function)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    return g.drv.cuFuncGetAttribute(pi, attr,
                                    function != NULL ? function->drv
                                                     : NULL);
}

ocrt_result ocrtFuncSetAttribute(ocrt_function function, int attr,
                                 int value)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    return g.drv.cuFuncSetAttribute(function != NULL ? function->drv
                                                     : NULL,
                                    attr, value);
}

ocrt_result ocrtOccupancyMaxActiveBlocksPerMultiprocessor(
        int *numBlocks, ocrt_function function, int blockSize,
        size_t dynamicSMemSize)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    return g.drv.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        numBlocks, function != NULL ? function->drv : NULL,
        blockSize, dynamicSMemSize);
}

ocrt_result ocrtOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        int *numBlocks, ocrt_function function, int blockSize,
        size_t dynamicSMemSize, unsigned int flags)
{
    ocrt_result need = require_init();
    if (need != OCRT_SUCCESS) return need;
    return g.drv.cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        numBlocks, function != NULL ? function->drv : NULL,
        blockSize, dynamicSMemSize, flags);
}
