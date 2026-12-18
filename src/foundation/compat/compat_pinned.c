/*
 * compat_pinned.c — OpenCuda independent foundation: CUDA runtime
 *                   compatibility layer, host (pinned) memory family
 *                   (SA-0158, closes OQ-21).
 *
 * Semantics per public cuda_runtime_api.h (cudaHostAlloc 4887 /
 * cudaFreeHost 4775 / cudaHostRegister 4984 / cudaHostUnregister 5007)
 * + black-box differential (tests/ocrt_compat_ext_probe.c E-P*).
 *
 * Flags: the runtime cudaHostAlloc / cudaHostRegister flag values are
 * NUMERICALLY IDENTICAL to the driver CU_MEMHOSTALLOC/REGISTER flags
 * (driver_types.h:87-96 vs cuda.h:3247-3301: Portable 0x01, Mapped
 * 0x02, WriteCombined 0x04 / IoMemory 0x04, ReadOnly 0x08), so flags
 * pass through unchanged; the probe verifies each flag's behavior
 * (allocation succeeds, mapped pointers work) on both sides.
 *
 * Why pinned matters (OQ-21): true host/device overlap needs page-locked
 * source buffers for cudaMemcpyAsync; frameworks lean on this for
 * performance paths. Memory from cuMemHostAlloc is recognized by the
 * driver as HOST type (SA-0157 OQ-13), so cudaMemcpyDefault inference is
 * correct for pinned pointers by construction.
 */
#include "ocrt.h"
#include "ocrt_compat.h"
#include "compat_internal.h"

OCRT_COMPAT_API cudaError_t cudaHostAlloc(void **pHost, size_t size,
                                          unsigned int flags)
{
    cudaError_t e;
    ocrt_result r;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (pHost == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }

    r = ocrtHostAlloc(pHost, size, flags);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaFreeHost(void *ptr)
{
    cudaError_t e;
    ocrt_result r;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    /* NULL → driver no-op semantics (cuMemFreeHost(NULL): probe records
     * the official cudaFreeHost(NULL) code; if it diverges we special-
     * case here per the observe-first discipline). */
    r = ocrtHostFree(ptr);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaHostRegister(void *ptr, size_t size,
                                             unsigned int flags)
{
    cudaError_t e;
    ocrt_result r;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (ptr == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }

    r = ocrtHostRegister(ptr, size, flags);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaHostUnregister(void *ptr)
{
    cudaError_t e;
    ocrt_result r;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    r = ocrtHostUnregister(ptr);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}
