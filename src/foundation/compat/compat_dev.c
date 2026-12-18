/*
 * compat_dev.c — OpenCuda independent foundation: CUDA runtime
 *                compatibility layer, device family + error names/
 *                strings + version queries (SA-0158).
 *
 * Semantics per public cuda_runtime_api.h + black-box differential
 * (tests/ocrt_compat_ext_probe.c):
 *   - device queries/switches on the primary-context route (the same
 *     mechanism the official runtime uses — foundation.md §2.2);
 *   - cudaGetDeviceProperties fills the transcribed struct from driver
 *     device queries (cuDeviceGetName/Uuid/Luid/TotalMem + per-attribute
 *     cuDeviceGetAttribute); the probe compares EVERY field against the
 *     official output and records divergences (fields with no driver
 *     source are documented, not guessed silently);
 *   - cudaGetErrorString/Name return the public enumerator names
 *     (OQ-22; table in compat_core.c);
 *   - cudaRuntimeGetVersion returns the CUDA runtime API version THIS
 *     surface implements (declared contract: 13000 = CUDA 13.0);
 *     cudaDriverGetVersion passes the driver's own value through.
 */
#include "ocrt.h"
#include "ocrt_compat.h"
#include "compat_internal.h"

#include <stddef.h>
#include <string.h>

/* The CUDA runtime API version this compatibility surface implements.
 * Declared contract of this build (frameworks gate API availability on
 * it); NOT a value copied from any official binary. */
#define OCRT_COMPAT_RUNTIME_API_VERSION 13000

/* ------------------------------------------------------------------ */
/* error names / strings (OQ-22)                                       */
/* ------------------------------------------------------------------ */

OCRT_COMPAT_API const char *cudaGetErrorString(cudaError_t error)
{
    return compat_error_string((int)error);
}

OCRT_COMPAT_API const char *cudaGetErrorName(cudaError_t error)
{
    return compat_error_name((int)error);
}

/* ------------------------------------------------------------------ */
/* version queries                                                     */
/* ------------------------------------------------------------------ */

OCRT_COMPAT_API cudaError_t cudaDriverGetVersion(int *driverVersion)
{
    cudaError_t e;
    int v;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (driverVersion == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }

    v = ocrtDriverVersion();
    if (v < 0) {
        e = cudaErrorUnknown; /* driver introspection unavailable */
        compat_record(e);
        return e;
    }
    *driverVersion = v;
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaRuntimeGetVersion(int *runtimeVersion)
{
    cudaError_t e;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (runtimeVersion == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }

    *runtimeVersion = OCRT_COMPAT_RUNTIME_API_VERSION;
    return 0;
}

/* ------------------------------------------------------------------ */
/* device queries / switches                                           */
/* ------------------------------------------------------------------ */

OCRT_COMPAT_API cudaError_t cudaGetDevice(int *device)
{
    cudaError_t e;
    ocrt_result r;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (device == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }

    r = ocrtGetDevice(device);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaSetDevice(int device)
{
    cudaError_t e;
    ocrt_result r;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    r = ocrtSetDevice(device);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaGetDeviceCount(int *count)
{
    cudaError_t e;
    ocrt_result r;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (count == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }

    r = ocrtDeviceCount(count);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaDeviceSynchronize(void)
{
    cudaError_t e;
    ocrt_result r;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    r = ocrtDeviceSynchronize();
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaDeviceGetAttribute(int *value,
                                                   enum cudaDeviceAttr attr,
                                                   int device)
{
    cudaError_t e;
    ocrt_result r;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (value == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }

    /* attr values coincide between the public runtime and driver enums
     * for the codes served (cuda.h CU_device_attribute vs driver_types.h
     * cudaDeviceAttr — spot-verified; the ext probe compares a spread of
     * attributes against the official cudaDeviceGetAttribute). */
    r = ocrtDeviceGetAttribute(value, (int)attr, device);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaDeviceGetStreamPriorityRange(int *leastPriority,
                                                             int *greatestPriority)
{
    cudaError_t e;
    ocrt_result r;
    int lo = 0, hi = 0;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (leastPriority == NULL || greatestPriority == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }

    r = ocrtCtxGetStreamPriorityRange(&lo, &hi);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    *leastPriority = lo;
    *greatestPriority = hi;
    return 0;
}

OCRT_COMPAT_API cudaError_t cudaDeviceCanAccessPeer(int *canAccessPeer,
                                                    int device,
                                                    int peerDevice)
{
    cudaError_t e;
    ocrt_result r;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (canAccessPeer == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }

    r = ocrtDeviceCanAccessPeer(canAccessPeer, device, peerDevice);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* cudaGetDeviceProperties                                             */
/*                                                                     */
/* Fill strategy: every field with a driver source is filled from a     */
/* driver query (cuDeviceGetName / cuDeviceGetUuid_v2 / cuDeviceGetLuid */
/* / cuDeviceTotalMem_v2 / cuDeviceGetAttribute). Fields with NO driver  */
/* source are set to the documented/observed value and flagged in the   */
/* understanding doc — the ext probe diffs every field against the      */
/* official struct so any remaining divergence is visible, not silent.  */
/* ------------------------------------------------------------------ */

/* device attribute convenience: query one attribute for `ordinal` into a
 * temporary, then assign (avoids int-pointer / size-t field aliasing
 * games). Returns 0 on success. Caller already ensured init. */
#define DEV_ATTR_INT(field, attr) do {                                  \
        int tv_ = 0;                                                    \
        if (ocrtDeviceGetAttribute(&tv_, (attr), device) == OCRT_SUCCESS) \
            prop->field = (typeof(prop->field))tv_;                     \
    } while (0)

OCRT_COMPAT_API cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp *prop,
                                                    int device)
{
    cudaError_t e;
    ocrt_result r;
    int tv = 0;

    e = compat_ensure();
    if (e != 0) { compat_record(e); return e; }

    if (prop == NULL) {
        e = cudaErrorInvalidValue;
        compat_record(e);
        return e;
    }

    /* validate the ordinal through the driver first (invalid device →
     * the driver's own code, e.g. 101 InvalidDevice, mapped + sticky) */
    r = ocrtDeviceGetAttribute(&tv, 1 /* MaxThreadsPerBlock */, device);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }

    /* reserved: OBSERVED official behavior (SA-0158 E-D7 diag): the
     * official does NOT clear reserved[56] — the caller's bytes survive
     * (probe pre-filled 0xAA and the official kept it). Compat mirrors
     * that: zero everything EXCEPT the reserved array. */
    memset(prop, 0, offsetof(struct cudaDeviceProp, reserved));

    /* name / uuid / luid / total memory */
    r = ocrtDeviceName(prop->name, (int)sizeof(prop->name));
    if (r != OCRT_SUCCESS) {
        e = compat_map_error(r);
        compat_record(e);
        return e;
    }
    if (ocrtDeviceUuid(prop->uuid.bytes, device) != OCRT_SUCCESS) {
        /* no uuid source → stay zeroed; the probe records any divergence
         * against the official struct (observe-first discipline) */
        memset(prop->uuid.bytes, 0, sizeof(prop->uuid.bytes));
    }
    /* luid: OBSERVED official behavior (SA-0158 E-D7 diag): the official
     * cudaGetDeviceProperties returns ALL-ZERO luid + zero node mask on
     * this Linux platform (public doc: "Value is undefined on TCC and
     * non-Windows platforms" — the observed filling is zero, while the
     * driver's cuDeviceGetLuid returns a non-zero LUID). Compat mirrors
     * the OBSERVED official output (zero), not the driver's raw value. */
    memset(prop->luid, 0, sizeof(prop->luid));
    prop->luidDeviceNodeMask = 0;
    {
        size_t total = 0;
        if (ocrtDeviceTotalMem(&total, device) == OCRT_SUCCESS)
            prop->totalGlobalMem = total;
    }

    /* attribute-driven fields (runtime attr value == driver attr value
     * for these codes — public enums; the ext probe diffs every field
     * against the official cudaGetDeviceProperties output) */
    DEV_ATTR_INT(sharedMemPerBlock,          cudaDevAttrMaxSharedMemoryPerBlock);
    DEV_ATTR_INT(regsPerBlock,               cudaDevAttrMaxRegistersPerBlock);
    DEV_ATTR_INT(warpSize,                   cudaDevAttrWarpSize);
    DEV_ATTR_INT(memPitch,                   cudaDevAttrMaxPitch);
    DEV_ATTR_INT(maxThreadsPerBlock,         cudaDevAttrMaxThreadsPerBlock);
    DEV_ATTR_INT(maxThreadsDim[0],           cudaDevAttrMaxBlockDimX);
    DEV_ATTR_INT(maxThreadsDim[1],           cudaDevAttrMaxBlockDimY);
    DEV_ATTR_INT(maxThreadsDim[2],           cudaDevAttrMaxBlockDimZ);
    DEV_ATTR_INT(maxGridSize[0],             cudaDevAttrMaxGridDimX);
    DEV_ATTR_INT(maxGridSize[1],             cudaDevAttrMaxGridDimY);
    DEV_ATTR_INT(maxGridSize[2],             cudaDevAttrMaxGridDimZ);
    DEV_ATTR_INT(totalConstMem,              cudaDevAttrTotalConstantMemory);
    DEV_ATTR_INT(major,                      cudaDevAttrComputeCapabilityMajor);
    DEV_ATTR_INT(minor,                      cudaDevAttrComputeCapabilityMinor);
    DEV_ATTR_INT(textureAlignment,           cudaDevAttrTextureAlignment);
    DEV_ATTR_INT(texturePitchAlignment,      cudaDevAttrTexturePitchAlignment);
    DEV_ATTR_INT(multiProcessorCount,        cudaDevAttrMultiProcessorCount);
    DEV_ATTR_INT(integrated,                 cudaDevAttrIntegrated);
    DEV_ATTR_INT(canMapHostMemory,           cudaDevAttrCanMapHostMemory);
    DEV_ATTR_INT(maxTexture1D,               cudaDevAttrMaxTexture1DWidth);
    DEV_ATTR_INT(maxTexture1DMipmap,         cudaDevAttrMaxTexture1DMipmappedWidth);
    DEV_ATTR_INT(maxTexture2D[0],            cudaDevAttrMaxTexture2DWidth);
    DEV_ATTR_INT(maxTexture2D[1],            cudaDevAttrMaxTexture2DHeight);
    DEV_ATTR_INT(maxTexture2DMipmap[0],      cudaDevAttrMaxTexture2DMipmappedWidth);
    DEV_ATTR_INT(maxTexture2DMipmap[1],      cudaDevAttrMaxTexture2DMipmappedHeight);
    DEV_ATTR_INT(maxTexture2DLinear[0],      cudaDevAttrMaxTexture2DLinearWidth);
    DEV_ATTR_INT(maxTexture2DLinear[1],      cudaDevAttrMaxTexture2DLinearHeight);
    DEV_ATTR_INT(maxTexture2DLinear[2],      cudaDevAttrMaxTexture2DLinearPitch);
    DEV_ATTR_INT(maxTexture2DGather[0],      cudaDevAttrMaxTexture2DGatherWidth);
    DEV_ATTR_INT(maxTexture2DGather[1],      cudaDevAttrMaxTexture2DGatherHeight);
    DEV_ATTR_INT(maxTexture3D[0],            cudaDevAttrMaxTexture3DWidth);
    DEV_ATTR_INT(maxTexture3D[1],            cudaDevAttrMaxTexture3DHeight);
    DEV_ATTR_INT(maxTexture3D[2],            cudaDevAttrMaxTexture3DDepth);
    DEV_ATTR_INT(maxTexture3DAlt[0],         cudaDevAttrMaxTexture3DWidthAlt);
    DEV_ATTR_INT(maxTexture3DAlt[1],         cudaDevAttrMaxTexture3DHeightAlt);
    DEV_ATTR_INT(maxTexture3DAlt[2],         cudaDevAttrMaxTexture3DDepthAlt);
    DEV_ATTR_INT(maxTextureCubemap,          cudaDevAttrMaxTextureCubemapWidth);
    DEV_ATTR_INT(maxTexture1DLayered[0],     cudaDevAttrMaxTexture1DLayeredWidth);
    DEV_ATTR_INT(maxTexture1DLayered[1],     cudaDevAttrMaxTexture1DLayeredLayers);
    DEV_ATTR_INT(maxTexture2DLayered[0],     cudaDevAttrMaxTexture2DLayeredWidth);
    DEV_ATTR_INT(maxTexture2DLayered[1],     cudaDevAttrMaxTexture2DLayeredHeight);
    DEV_ATTR_INT(maxTexture2DLayered[2],     cudaDevAttrMaxTexture2DLayeredLayers);
    DEV_ATTR_INT(maxTextureCubemapLayered[0], cudaDevAttrMaxTextureCubemapLayeredWidth);
    DEV_ATTR_INT(maxTextureCubemapLayered[1], cudaDevAttrMaxTextureCubemapLayeredLayers);
    DEV_ATTR_INT(maxSurface1D,               cudaDevAttrMaxSurface1DWidth);
    DEV_ATTR_INT(maxSurface2D[0],            cudaDevAttrMaxSurface2DWidth);
    DEV_ATTR_INT(maxSurface2D[1],            cudaDevAttrMaxSurface2DHeight);
    DEV_ATTR_INT(maxSurface3D[0],            cudaDevAttrMaxSurface3DWidth);
    DEV_ATTR_INT(maxSurface3D[1],            cudaDevAttrMaxSurface3DHeight);
    DEV_ATTR_INT(maxSurface3D[2],            cudaDevAttrMaxSurface3DDepth);
    DEV_ATTR_INT(maxSurface1DLayered[0],     cudaDevAttrMaxSurface1DLayeredWidth);
    DEV_ATTR_INT(maxSurface1DLayered[1],     cudaDevAttrMaxSurface1DLayeredLayers);
    DEV_ATTR_INT(maxSurface2DLayered[0],     cudaDevAttrMaxSurface2DLayeredWidth);
    DEV_ATTR_INT(maxSurface2DLayered[1],     cudaDevAttrMaxSurface2DLayeredHeight);
    DEV_ATTR_INT(maxSurface2DLayered[2],     cudaDevAttrMaxSurface2DLayeredLayers);
    DEV_ATTR_INT(maxSurfaceCubemap,          cudaDevAttrMaxSurfaceCubemapWidth);
    DEV_ATTR_INT(maxSurfaceCubemapLayered[0], cudaDevAttrMaxSurfaceCubemapLayeredWidth);
    DEV_ATTR_INT(maxSurfaceCubemapLayered[1], cudaDevAttrMaxSurfaceCubemapLayeredLayers);
    DEV_ATTR_INT(surfaceAlignment,           cudaDevAttrSurfaceAlignment);
    DEV_ATTR_INT(concurrentKernels,          cudaDevAttrConcurrentKernels);
    DEV_ATTR_INT(ECCEnabled,                 cudaDevAttrEccEnabled);
    DEV_ATTR_INT(pciBusID,                   cudaDevAttrPciBusId);
    DEV_ATTR_INT(pciDeviceID,                cudaDevAttrPciDeviceId);
    DEV_ATTR_INT(pciDomainID,                cudaDevAttrPciDomainId);
    DEV_ATTR_INT(tccDriver,                  cudaDevAttrTccDriver);
    DEV_ATTR_INT(asyncEngineCount,           cudaDevAttrAsyncEngineCount);
    DEV_ATTR_INT(unifiedAddressing,          cudaDevAttrUnifiedAddressing);
    DEV_ATTR_INT(memoryBusWidth,             cudaDevAttrGlobalMemoryBusWidth);
    DEV_ATTR_INT(l2CacheSize,                cudaDevAttrL2CacheSize);
    DEV_ATTR_INT(persistingL2CacheMaxSize,   cudaDevAttrMaxPersistingL2CacheSize);
    DEV_ATTR_INT(maxThreadsPerMultiProcessor, cudaDevAttrMaxThreadsPerMultiProcessor);
    DEV_ATTR_INT(streamPrioritiesSupported,  cudaDevAttrStreamPrioritiesSupported);
    DEV_ATTR_INT(globalL1CacheSupported,     cudaDevAttrGlobalL1CacheSupported);
    DEV_ATTR_INT(localL1CacheSupported,      cudaDevAttrLocalL1CacheSupported);
    DEV_ATTR_INT(sharedMemPerMultiprocessor, cudaDevAttrMaxSharedMemoryPerMultiprocessor);
    DEV_ATTR_INT(regsPerMultiprocessor,      cudaDevAttrMaxRegistersPerMultiprocessor);
    DEV_ATTR_INT(managedMemory,              cudaDevAttrManagedMemory);
    DEV_ATTR_INT(isMultiGpuBoard,            cudaDevAttrIsMultiGpuBoard);
    DEV_ATTR_INT(multiGpuBoardGroupID,       cudaDevAttrMultiGpuBoardGroupID);
    DEV_ATTR_INT(hostNativeAtomicSupported,  cudaDevAttrHostNativeAtomicSupported);
    DEV_ATTR_INT(pageableMemoryAccess,       cudaDevAttrPageableMemoryAccess);
    DEV_ATTR_INT(concurrentManagedAccess,    cudaDevAttrConcurrentManagedAccess);
    DEV_ATTR_INT(computePreemptionSupported, cudaDevAttrComputePreemptionSupported);
    DEV_ATTR_INT(canUseHostPointerForRegisteredMem, cudaDevAttrCanUseHostPointerForRegisteredMem);
    DEV_ATTR_INT(cooperativeLaunch,          cudaDevAttrCooperativeLaunch);
    DEV_ATTR_INT(sharedMemPerBlockOptin,     cudaDevAttrMaxSharedMemoryPerBlockOptin);
    DEV_ATTR_INT(pageableMemoryAccessUsesHostPageTables, cudaDevAttrPageableMemoryAccessUsesHostPageTables);
    DEV_ATTR_INT(directManagedMemAccessFromHost, cudaDevAttrDirectManagedMemAccessFromHost);
    DEV_ATTR_INT(maxBlocksPerMultiProcessor, cudaDevAttrMaxBlocksPerMultiprocessor);
    DEV_ATTR_INT(accessPolicyMaxWindowSize,  cudaDevAttrMaxAccessPolicyWindowSize);
    DEV_ATTR_INT(reservedSharedMemPerBlock,  cudaDevAttrReservedSharedMemoryPerBlock);
    DEV_ATTR_INT(hostRegisterSupported,      cudaDevAttrHostRegisterSupported);
    DEV_ATTR_INT(sparseCudaArraySupported,   cudaDevAttrSparseCudaArraySupported);
    DEV_ATTR_INT(hostRegisterReadOnlySupported, cudaDevAttrHostRegisterReadOnlySupported);
    DEV_ATTR_INT(timelineSemaphoreInteropSupported, cudaDevAttrTimelineSemaphoreInteropSupported);
    DEV_ATTR_INT(memoryPoolsSupported,       cudaDevAttrMemoryPoolsSupported);
    DEV_ATTR_INT(gpuDirectRDMASupported,     cudaDevAttrGPUDirectRDMASupported);
    DEV_ATTR_INT(gpuDirectRDMAFlushWritesOptions, cudaDevAttrGPUDirectRDMAFlushWritesOptions);
    DEV_ATTR_INT(gpuDirectRDMAWritesOrdering, cudaDevAttrGPUDirectRDMAWritesOrdering);
    DEV_ATTR_INT(memoryPoolSupportedHandleTypes, cudaDevAttrMemoryPoolSupportedHandleTypes);
    DEV_ATTR_INT(deferredMappingCudaArraySupported, cudaDevAttrDeferredMappingCudaArraySupported);
    DEV_ATTR_INT(ipcEventSupported,          cudaDevAttrIpcEventSupport);
    DEV_ATTR_INT(clusterLaunch,              cudaDevAttrClusterLaunch);
    DEV_ATTR_INT(deviceNumaConfig,           cudaDevAttrNumaConfig);
    DEV_ATTR_INT(deviceNumaId,               cudaDevAttrNumaId);
    DEV_ATTR_INT(mpsEnabled,                 cudaDevAttrMpsEnabled);
    DEV_ATTR_INT(hostNumaId,                 cudaDevAttrHostNumaId);
    DEV_ATTR_INT(gpuPciDeviceID,             cudaDevAttrGpuPciDeviceId);
    DEV_ATTR_INT(gpuPciSubsystemID,          cudaDevAttrGpuPciSubsystemId);
    DEV_ATTR_INT(hostNumaMultinodeIpcSupported, cudaDevAttrHostNumaMultinodeIpcSupported);

    /* Fields with NO driver attribute source stay memset-0:
     *   uuid / luid — filled above when the driver provides them;
     *   unifiedFunctionPointers, reserved[56] — no source found.
     * The ext probe diffs EVERY field against the official struct; any
     * divergence gets aligned to the OBSERVED official value and gets a
     * provenance note here (observe-first discipline, mem.md 坑-5). */
    return 0;
}
