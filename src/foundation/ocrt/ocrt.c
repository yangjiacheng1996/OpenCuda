/*
 * ocrt.c — independent runtime memory service on top of the driver API.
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
