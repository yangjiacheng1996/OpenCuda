/*
 * compat_x159.c — OpenCuda independent foundation: CUDA runtime
 *                 compatibility layer, SA-0159 (T-foundation-pytorch-mem-e2e)
 *                 T1 real-implementation additions.
 *
 * Contents (4 symbols; declarations + provenance in ocrt_compat.h's
 * SA-0159 section):
 *   - cudaPointerGetAttributes  (driver attribute pass-through + the
 *                                official's host-pointer leniency matrix)
 *   - cudaProfilerStart/Stop    (documented no-tool behavior: cudaSuccess)
 *   - cudaDeviceGetPCIBusId     (built from the SA-0158-parity device
 *                                attribute pass-through — the WSL driver
 *                                exports NO cuDeviceGetPciInfo*, OQ-26)
 *
 * Behavior source (clean-room, AGENTS.md §2):
 *   - public declarations/doc comments: cuda_runtime_api.h (lines cited in
 *     ocrt_compat.h), cuda_profiler_api.h:102/123, driver_types.h, cuda.h;
 *   - black-box observation of the official library on this host
 *     (2026-12-18, probe oq24_official P1/P2/P3 — TEST-ONLY observer,
 *     public API only). The exact matrices are transcribed in the comments
 *     below and re-verified for parity by tests/ocrt_compat_x159_probe.c.
 *
 * Thread model: SA-0158 pattern — compat_ensure() first (thread-safe lazy
 * init + per-thread context bind), non-success recorded into sticky.
 */
#include "ocrt_compat.h"
#include "compat_internal.h"
#include "ocrt.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* ---- driver-side enum values (public cuda.h, transcribed) ------------- */
/* CUpointer_attribute — cuda.h:900-921 */
#define X159_CU_POINTER_ATTRIBUTE_MEMORY_TYPE    2  /* cuda.h:902 */
#define X159_CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL 9  /* cuda.h:909 */
/* CUmemorytype — cuda.h:1110-1115 */
#define X159_CU_MEMORYTYPE_HOST    1
#define X159_CU_MEMORYTYPE_DEVICE  2
#define X159_CU_MEMORYTYPE_ARRAY   3
#define X159_CU_MEMORYTYPE_UNIFIED 4

/* Observed official sentinel for unregistered pointers (probe P1,
 * 2026-12-18: device field == -2 for heap/stack/NULL/garbage inputs; no
 * public name exists — the observed value is transcribed as-is). */
#define X159_UNREGISTERED_DEVICE (-2)

/* Minimum length for the full "dddd:bb:dd.f\0" PCI bus-id string (13). */
#define X159_PCI_BUS_ID_MIN_LEN 13

/* --------------------------------------------------------------------- */
/* cudaPointerGetAttributes (cuda_runtime_api.h:8446)                     */
/* --------------------------------------------------------------------- */
cudaError_t cudaPointerGetAttributes(struct cudaPointerAttributes *attributes,
                                     const void *ptr)
{
    cudaError_t e = compat_ensure();
    unsigned int memtype = 0;
    unsigned int ordinal = 0;
    ocrt_result r;

    if (e != cudaSuccess) { compat_record(e); return e; }

    /* attributes == NULL → InvalidValue (probe P1: official ret=1). */
    if (attributes == NULL) {
        compat_record(cudaErrorInvalidValue);
        return cudaErrorInvalidValue;
    }

    r = ocrtPointerGetAttribute(X159_CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                &memtype, (void *)(uintptr_t)ptr);
    if (r == OCRT_SUCCESS) {
        switch (memtype) {
        case X159_CU_MEMORYTYPE_DEVICE:
            /* Probe P1 (device): type=Device(2), device=ordinal,
             * devicePointer==ptr (UVA alias = self), hostPointer=NULL. */
            r = ocrtPointerGetAttribute(X159_CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
                                        &ordinal, (void *)(uintptr_t)ptr);
            if (r != OCRT_SUCCESS) {
                e = compat_map_error(r); compat_record(e); return e;
            }
            attributes->type          = cudaMemoryTypeDevice;
            attributes->device        = (int)ordinal;
            attributes->devicePointer = (void *)(uintptr_t)ptr;
            attributes->hostPointer   = NULL;
            break;
        case X159_CU_MEMORYTYPE_HOST:
            /* Probe P1 (pinned): type=Host(1), device=ordinal,
             * devicePointer==ptr, hostPointer==ptr. */
            r = ocrtPointerGetAttribute(X159_CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
                                        &ordinal, (void *)(uintptr_t)ptr);
            if (r != OCRT_SUCCESS) {
                e = compat_map_error(r); compat_record(e); return e;
            }
            attributes->type          = cudaMemoryTypeHost;
            attributes->device        = (int)ordinal;
            attributes->devicePointer = (void *)(uintptr_t)ptr;
            attributes->hostPointer   = (void *)(uintptr_t)ptr;
            break;
        case X159_CU_MEMORYTYPE_UNIFIED:
            /* Managed mapping — UNOBSERVABLE on this WSL host (probe P1:
             * cudaMallocManaged fails, ret=1). Implemented per the public
             * field docs (UVA: the same address is dereferenceable on host
             * and device). Re-verify on a host where managed allocation
             * works. */
            r = ocrtPointerGetAttribute(X159_CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
                                        &ordinal, (void *)(uintptr_t)ptr);
            if (r != OCRT_SUCCESS) {
                e = compat_map_error(r); compat_record(e); return e;
            }
            attributes->type          = cudaMemoryTypeManaged;
            attributes->device        = (int)ordinal;
            attributes->devicePointer = (void *)(uintptr_t)ptr;
            attributes->hostPointer   = (void *)(uintptr_t)ptr;
            break;
        default:
            /* CU_MEMORYTYPE_ARRAY(3): unreachable in this build (no array
             * allocation entry points exist — same v1 scope limit as
             * mem.md §2.5). Defensive mirror of the observed unregistered
             * pattern; documented, unprobed. */
            attributes->type          = cudaMemoryTypeUnregistered;
            attributes->device        = X159_UNREGISTERED_DEVICE;
            attributes->devicePointer = NULL;
            attributes->hostPointer   = (void *)(uintptr_t)ptr;
            break;
        }
        /* reserved[8]: deliberately NOT touched by this build. CORRECTED
         * finding (oq24c byte dump, 2026-12-18 — the design probe's `!= 0`
         * check could not tell "0xAA survived" from "non-zero written"):
         * the OFFICIAL overwrites reserved[0..7] with internal
         * ASLR-dependent values (stable library/stack/heap pointers within
         * a process; reserved[7] varies per call) — unreproducible by
         * design, and the field is documented "Must be zero" (no consumer
         * reads it; torch doesn't). Compat keeps caller bytes: documented
         * divergence on a reserved field, least-action principle. */
        return cudaSuccess;
    }

    if (r == OCRT_ERROR_INVALID_VALUE) {
        /* Driver REJECTED the pointer — plain host / stack / NULL / garbage
         * (OQ-13 pattern: the driver query is strict, the runtime is lenient).
         * Official runtime matrix (probe P1, 2026-12-18 + public doc note
         * cuda_runtime_api.h:8390-8392 "In CUDA 11.0 forward passing host
         * pointer will return cudaMemoryTypeUnregistered ... and call will
         * return cudaSuccess"):
         *   type=Unregistered(0), device=-2, devicePointer=NULL,
         *   hostPointer = ptr echoed (NULL stays NULL). */
        attributes->type          = cudaMemoryTypeUnregistered;
        attributes->device        = X159_UNREGISTERED_DEVICE;
        attributes->devicePointer = NULL;
        attributes->hostPointer   = (void *)(uintptr_t)ptr;
        return cudaSuccess;
    }

    /* Any other driver error: map + sticky + propagate (standard contract). */
    e = compat_map_error(r);
    compat_record(e);
    return e;
}

/* --------------------------------------------------------------------- */
/* cudaProfilerStart / cudaProfilerStop (cuda_profiler_api.h:102/123)     */
/* --------------------------------------------------------------------- */
/* Official observed (probe P2): both return 0 with no profiler tool
 * attached; public doc (cuda_profiler_api.h:94-96): "\return cudaSuccess".
 * This build carries no profiler backend, so the documented no-tool
 * behavior IS the parity target. Divergence exists only with a CUPTI tool
 * attached — impossible in this build's world (documented). */
cudaError_t cudaProfilerStart(void)
{
    cudaError_t e = compat_ensure();
    if (e != cudaSuccess) { compat_record(e); return e; }
    return cudaSuccess;
}

cudaError_t cudaProfilerStop(void)
{
    cudaError_t e = compat_ensure();
    if (e != cudaSuccess) { compat_record(e); return e; }
    return cudaSuccess;
}

/* --------------------------------------------------------------------- */
/* cudaDeviceGetPCIBusId (cuda_runtime_api.h:669)                         */
/* --------------------------------------------------------------------- */
/* The WSL driver exports NO cuDeviceGetPciInfo* (nm 2026-12-18; OQ-26) —
 * yet the official cudaDeviceGetPCIBusId succeeds on this host (probe P3:
 * ret=0, "0000:01:00.0"). The string matches the device attributes
 * PciDomainId(50)=0x0000 / PciBusId(33)=0x01 / PciDeviceId(34)=0x00 in
 * "%04x:%02x:%02x.0" order — the attribute pass-through is SA-0158 E-D5
 * parity-verified, so building the string from it reproduces the observed
 * official output. The function part has no public attribute; the observed
 * constant 0 is used (multi-function-device caveat documented).
 * Edge conventions (unprobed, v1-documented): NULL buffer / len<=0 /
 * len<13 → InvalidValue; invalid ordinal → driver 101 via
 * ocrtDeviceGetAttribute's cuDeviceGet validation (mapped + recorded). */
cudaError_t cudaDeviceGetPCIBusId(char *pciBusId, int len, int device)
{
    cudaError_t e = compat_ensure();
    int bus = 0, devid = 0, domain = 0;
    ocrt_result r;

    if (e != cudaSuccess) { compat_record(e); return e; }
    if (pciBusId == NULL || len <= 0) {
        compat_record(cudaErrorInvalidValue);
        return cudaErrorInvalidValue;
    }

    r = ocrtDeviceGetAttribute(&bus, cudaDevAttrPciBusId, device);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r); compat_record(e); return e;
    }
    r = ocrtDeviceGetAttribute(&devid, cudaDevAttrPciDeviceId, device);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r); compat_record(e); return e;
    }
    r = ocrtDeviceGetAttribute(&domain, cudaDevAttrPciDomainId, device);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r); compat_record(e); return e;
    }
    if (len < X159_PCI_BUS_ID_MIN_LEN) {
        compat_record(cudaErrorInvalidValue);
        return cudaErrorInvalidValue;
    }

    snprintf(pciBusId, (size_t)len, "%04x:%02x:%02x.0", domain, bus, devid);
    return cudaSuccess;
}

/* --------------------------------------------------------------------- */
/* cudaStreamGetCaptureInfo (cuda_runtime_api.h:2686-2689)               */
/* --------------------------------------------------------------------- */
/* Driver pass-through: cuStreamGetCaptureInfo_v3 (the _v3 export matches
 * this 7-output shape exactly; ocrt_driver.h notes carry the nm + cuda.h
 * provenance). The driver owns validation + semantics — this build never
 * captures (the capture family is gated to SA-0161), so the driver answers
 * None/empty for every stream: the honest state of this build, mirroring
 * the SA-0158 cudaStreamIsCapturing precedent. Enum values coincide
 * (CUstreamCaptureStatus cuda.h:2380-2385 == cudaStreamCaptureStatus
 * ocrt_compat.h SA-0158 section); cudaGraph_t/cudaGraphNode_t ARE
 * CUgraph_st-star / CUgraphNode_st-star (driver_types.h:3023/3028) —
 * the same pointers the driver writes. NULL-output tolerance: the
 * runtime's __dv(0) defaults make NULL outputs legal; we pass them to
 * the driver as-is (x159 probe X8 records the observed behavior). */
cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream,
                                     enum cudaStreamCaptureStatus *captureStatus_out,
                                     unsigned long long *id_out,
                                     cudaGraph_t *graph_out,
                                     const cudaGraphNode_t **dependencies_out,
                                     const void **edgeData_out,
                                     size_t *numDependencies_out)
{
    cudaError_t e = compat_ensure();
    ocrt_result r;

    if (e != cudaSuccess) { compat_record(e); return e; }
    r = ocrtStreamGetCaptureInfo(stream,
                                 (int *)captureStatus_out, id_out,
                                 (void **)graph_out,
                                 (const void **)dependencies_out,
                                 edgeData_out,
                                 numDependencies_out);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return cudaSuccess;
}

/* --------------------------------------------------------------------- */
/* cudaGetDriverEntryPointByVersion (cuda_runtime_api.h:13180)           */
/* --------------------------------------------------------------------- */
/* Driver pass-through: cuGetProcAddress — the driver's OWN entry-point
 * resolver (the runtime doc \sa-links it, cuda_runtime_api.h:13176; the
 * status enum values coincide 0/1/2, cuda.h:2419-2423 vs driver_types.h:
 * 3668-3676). Public doc semantics (cuda_runtime_api.h:13144-13152):
 * version > driver version → cudaErrorInvalidValue; unsupported / invalid
 * symbol → cudaSuccess + *funcPtr = NULL + status SymbolNotFound. The
 * driver implements exactly these semantics — pass-through is faithful
 * (no home-grown resolution table; version/flag logic stays driver-owned).
 * NULL symbol/funcPtr edges: v1 convention InvalidValue (unprobed; the
 * official behavior for NULL inputs is not publicly documented). */
cudaError_t cudaGetDriverEntryPointByVersion(const char *symbol,
                                             void **funcPtr,
                                             unsigned int cudaVersion,
                                             unsigned long long flags,
                                             int *driverStatus)
{
    cudaError_t e = compat_ensure();
    ocrt_result r;

    if (e != cudaSuccess) { compat_record(e); return e; }
    if (symbol == NULL || funcPtr == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }
    /* Forensic trace (OCRT_COMPAT_GATE_TRACE=1): capture WHICH symbol the
     * framework queries — SA-0160 input. Every query prints (forensic runs
     * are disposable; completeness over noise). Default OFF keeps the
     * differential runs byte-identical. */
    if (getenv("OCRT_COMPAT_GATE_TRACE") != NULL)
        fprintf(stderr, "[ocrt-compat] ENTRYPOINT query '%s' v%u flags=%llu\n",
                symbol, cudaVersion, flags);
    r = ocrtDriverEntryPoint(symbol, funcPtr, (int)cudaVersion, flags,
                             driverStatus);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return cudaSuccess;
}
