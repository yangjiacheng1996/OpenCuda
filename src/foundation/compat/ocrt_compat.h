/*
 * ocrt_compat.h — OpenCuda independent foundation: CUDA runtime
 *                 COMPATIBILITY layer, memory family (SA-0157 /
 *                 T-foundation-compat-mem).
 *
 * What this header is
 * -------------------
 * The compatibility layer's public face: it declares the OFFICIAL CUDA
 * runtime symbol names (cudaMalloc, cudaFree, cudaMemcpy, ...) with the
 * OFFICIAL signatures, implemented on top of the independent ocrt service
 * layer (src/foundation/ocrt/). Frameworks link against these names; the
 * implementation underneath is entirely our own design (AGENTS.md v2 §1:
 * "对外 API = CUDA 兼容（官方符号名），对内基座 = 自由设计").
 *
 * Clean-room note (AGENTS.md §2)
 * ------------------------------
 * Every name, signature, enum value and semantic note below is transcribed
 * from NVIDIA's PUBLIC specification:
 *   - /usr/local/cuda-13.0/include/cuda_runtime_api.h (function decls &
 *     doc comments; line refs given per entry below, CUDA 13.0.96 headers)
 *   - /usr/local/cuda-13.0/include/driver_types.h (cudaError_t /
 *     cudaMemcpyKind / cudaStream_t / cudaEvent_t definitions)
 * plus black-box behavioral observation of the official library (the
 * differential probes in src/foundation/tests/). We have NOT decompiled,
 * disassembled, or extracted anything from the official binaries.
 *
 * Scope (SA-0157: memory family; SA-0158: + streams/events, device,
 * error strings, pinned host memory, version queries — see the SA-0158
 * section below)
 * -----------------------------------------------
 *   SA-0157: cudaMalloc / cudaFree / cudaMemcpy / cudaMemcpyAsync /
 *   cudaMemset / cudaMemsetAsync / cudaMemGetInfo /
 *   cudaGetLastError / cudaPeekAtLastError
 *   SA-0158: cudaStream* (9) / cudaEvent* (8) / device (8) /
 *   cudaGetErrorString+Name / cuda{Runtime,Driver}GetVersion /
 *   cuda{Host,FreeHost,HostRegister,HostUnregister}* (4)
 *
 * Not yet exported (compat-launch and later):
 *   kernel launch (cudaLaunchKernel — OQ-15/OQ-16), graph/library/
 *   mempool/IPC/peer/profiling/capture families, cudaMemcpy2DAsync,
 *   cudaPointerGetAttributes-adjacent async allocators, the rest.
 *
 * Threading (OQ-12/OQ-20, see docs/understanding/compat/mem.md §2.3 and
 * docs/understanding/compat/cudart-build.md)
 * -------------------------------------------------------
 * The official runtime is per-thread: sticky last-error is per host thread
 * (public doc: "in the host thread"), and the current context is per-thread
 * state. Since SA-0158 this library is multi-thread safe: lazy init is
 * mutex+atomic guarded and EVERY entering thread lazily binds the primary
 * context (ocrtThreadEnsureCtx), mirroring the official per-thread lazy
 * bind (mem.md §2.3 axes 12b/12c). Sticky last-error stays TLS.
 */
#ifndef OCRT_COMPAT_H
#define OCRT_COMPAT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- export control -------------------------------------------------
 * Only the official surface below is exported from the compat shared
 * object; everything else (ocrt internals included) stays hidden. */
#if defined(__GNUC__)
#define OCRT_COMPAT_API __attribute__((visibility("default")))
#else
#define OCRT_COMPAT_API
#endif

/* ---- types (transcribed from public driver_types.h) -----------------
 * cudaError_t : enum cudaError (driver_types.h). Underlying type int;
 *               the values we use are listed below.
 * cudaStream_t: `typedef struct CUstream_st *cudaStream_t;`
 *               (driver_types.h:2998). We reproduce the typedef verbatim:
 *               ABI-wise it is an opaque pointer, and per the OQ-9 finding
 *               (docs/understanding/compat/mem.md §2.4) it IS the driver's
 *               CUstream handle — no runtime-private wrapper exists. */
typedef int cudaError_t;
typedef struct CUstream_st *cudaStream_t;

/* cudaMemcpyKind — transcribed verbatim from public driver_types.h
 * (enum cudaMemcpyKind, 1246-1252). */
enum cudaMemcpyKind {
    cudaMemcpyHostToHost     = 0,  /**< Host   -> Host */
    cudaMemcpyHostToDevice   = 1,  /**< Host   -> Device */
    cudaMemcpyDeviceToHost   = 2,  /**< Device -> Host */
    cudaMemcpyDeviceToDevice = 3,  /**< Device -> Device */
    cudaMemcpyDefault        = 4   /**< Direction inferred from pointer
                                    *   values (UVA required) */
};

/* ---- error codes (values per public driver_types.h enum cudaError;
 *      only the codes this family can produce / consumers may check) ---
 * Name-divergence notes vs. the driver-side CUresult enum are recorded in
 * the mapping table in compat_mem.c (value-based mapping, OQ-4 first
 * batch; e.g. driver OUT_OF_MEMORY(2) == runtime MemoryAllocation(2)). */
#define cudaSuccess                        0
#define cudaErrorInvalidValue              1
#define cudaErrorMemoryAllocation          2
#define cudaErrorInitializationError       3
#define cudaErrorCudartUnloading           4
#define cudaErrorInvalidMemcpyDirection   21
#define cudaErrorInvalidResourceHandle   400
#define cudaErrorNotReady                 600
#define cudaErrorUnknown                 999

/* ---- lifecycle / error state ---------------------------------------- */

/* Returns the last error produced by any call into THIS compatibility
 * library in the calling host thread, and resets it to cudaSuccess.
 * (Official semantics, cuda_runtime_api.h:1105-1165: per host thread,
 * per library instance; cudaGetLastError resets, cudaPeekAtLastError
 * does not.) */
OCRT_COMPAT_API cudaError_t cudaGetLastError(void);

/* Same as cudaGetLastError but does NOT reset the sticky error
 * (cuda_runtime_api.h:1167-1216). */
OCRT_COMPAT_API cudaError_t cudaPeekAtLastError(void);

/* ---- memory family ---------------------------------------------------
 * Semantics per the public doc comments cited inline; behavioral parity
 * with the official library is established by the SA-0157 differential
 * probe (docs/understanding/compat/mem.md §3). */

/* Allocate `size` bytes of linear device memory (cuda_runtime_api.h:4554).
 * Suitably aligned for any variable; NOT cleared.
 * Compat special cases (differentially verified, see mem.md §3):
 *   size == 0      → *devPtr = NULL, cudaSuccess (official observed
 *                    behavior; the public doc is silent — OQ-1);
 *   devPtr == NULL → cudaErrorInvalidValue. */
OCRT_COMPAT_API cudaError_t cudaMalloc(void **devPtr, size_t size);

/* Free memory allocated by cudaMalloc (cuda_runtime_api.h:4725).
 * devPtr == 0 → no operation, cudaSuccess (public doc: "If devPtr is 0,
 * no operation is performed"). Double-free returns an error (public doc;
 * the underlying driver pass-through provides it). */
OCRT_COMPAT_API cudaError_t cudaFree(void *devPtr);

/* Synchronous memory copy (cuda_runtime_api.h:5920).
 * kind: cudaMemcpyHostToHost(0) / HostToDevice(1) / DeviceToHost(2) /
 *       DeviceToDevice(3) / Default(4) — values per driver_types.h:1247.
 * Default(4): direction inferred from the pointers (public doc; requires
 * unified virtual addressing — our ocrtMemcpyDefault does the inference
 * via cuPointerGetAttribute). HostToHost(0): host-side copy.
 * Any other kind → cudaErrorInvalidMemcpyDirection (public doc return
 * list; behavior confirmed by the SA-0157 probe). */
OCRT_COMPAT_API cudaError_t cudaMemcpy(void *dst, const void *src,
                                       size_t count, enum cudaMemcpyKind kind);

/* Stream-ordered asynchronous copy (cuda_runtime_api.h:6332; the official
 * default argument `stream = 0` is reproduced by passing NULL).
 * stream == NULL → legacy NULL stream (driver semantics). Non-NULL stream
 * handles are consumed as-is: per OQ-9 they ARE driver CUstream handles,
 * bridged into ocrt via ocrtStreamBorrow (no handle translation needed).
 * Same kind rules as cudaMemcpy. */
OCRT_COMPAT_API cudaError_t cudaMemcpyAsync(void *dst, const void *src,
                                            size_t count,
                                            enum cudaMemcpyKind kind,
                                            cudaStream_t stream);

/* Set the first `count` bytes of device memory to `value` (byte
 * semantics: the low 8 bits of the int are written — cuda_runtime_api.h
 * doc + SA-0154 differential D5). */
OCRT_COMPAT_API cudaError_t cudaMemset(void *devPtr, int value,
                                       size_t count);

/* Stream-ordered asynchronous memset (cuda_runtime_api.h:6923). */
OCRT_COMPAT_API cudaError_t cudaMemsetAsync(void *devPtr, int value,
                                            size_t count,
                                            cudaStream_t stream);

/* Free/total device memory in bytes (cuda_runtime_api.h:5725).
 * NULL out-parameters are accepted (official behavior, SA-0157 OQ-14:
 * the non-NULL ones are written; both-NULL is a successful no-op). */
OCRT_COMPAT_API cudaError_t cudaMemGetInfo(size_t *free, size_t *total);

/* ====================================================================
 * SA-0158 additions (T-foundation-compat-cudart-build)
 *
 * New families, transcribed from the same public sources (line refs
 * inline; provenance convention as above):
 *   - streams & events (OQ-9 handle identity: cudaStream_t / cudaEvent_t
 *     ARE the driver handles — see mem.md §2.2);
 *   - device management & properties;
 *   - error names/strings (OQ-22);
 *   - host (pinned) memory (OQ-21);
 *   - version queries.
 * Thread model: every entry point runs the shared compat_ensure()
 * (thread-safe lazy init + per-thread context binding — mem.md §2.3,
 * OQ-20 landed).
 * ==================================================================== */

/* ---- additional types ------------------------------------------------
 * cudaEvent_t: `typedef struct CUevent_st *cudaEvent_t;`
 *              (driver_types.h:3003 — same identity story as streams). */
typedef struct CUevent_st *cudaEvent_t;

/* CUuuid — public cuda.h:317: `typedef struct CUuuid_st { char
 * bytes[16]; } CUuuid;` (driver_types.h:2462 aliases it as cudaUUID_t). */
struct CUuuid_st { char bytes[16]; };
typedef struct CUuuid_st cudaUUID_t;

/* cudaDeviceProp — transcribed field-for-field from the public struct at
 * driver_types.h:2467-2562 (CUDA 13.0.96 headers). Layout must match the
 * official ABI EXACTLY (frameworks were compiled against the public
 * header); the SA-0158 probe compares every field against the official
 * cudaGetDeviceProperties output, field by field. */
struct cudaDeviceProp
{
    char         name[256];                  /**< ASCII string identifying device */
    cudaUUID_t   uuid;                       /**< 16-byte unique identifier */
    char         luid[8];                    /**< 8-byte locally unique identifier */
    unsigned int luidDeviceNodeMask;         /**< LUID device node mask */
    size_t       totalGlobalMem;             /**< Global memory available on device in bytes */
    size_t       sharedMemPerBlock;          /**< Shared memory available per block in bytes */
    int          regsPerBlock;               /**< 32-bit registers available per block */
    int          warpSize;                   /**< Warp size in threads */
    size_t       memPitch;                   /**< Maximum pitch in bytes allowed by memory copies */
    int          maxThreadsPerBlock;         /**< Maximum number of threads per block */
    int          maxThreadsDim[3];           /**< Maximum size of each dimension of a block */
    int          maxGridSize[3];             /**< Maximum size of each dimension of a grid */
    size_t       totalConstMem;              /**< Constant memory available on device in bytes */
    int          major;                      /**< Major compute capability */
    int          minor;                      /**< Minor compute capability */
    size_t       textureAlignment;           /**< Alignment requirement for textures */
    size_t       texturePitchAlignment;      /**< Pitch alignment for texture references */
    int          multiProcessorCount;        /**< Number of multiprocessors on device */
    int          integrated;                 /**< Device is integrated as opposed to discrete */
    int          canMapHostMemory;           /**< Device can map host memory */
    int          maxTexture1D;               /**< Maximum 1D texture size */
    int          maxTexture1DMipmap;         /**< Maximum 1D mipmapped texture size */
    int          maxTexture2D[2];            /**< Maximum 2D texture dimensions */
    int          maxTexture2DMipmap[2];      /**< Maximum 2D mipmapped texture dimensions */
    int          maxTexture2DLinear[3];      /**< Maximum dimensions for 2D textures bound to pitched memory */
    int          maxTexture2DGather[2];      /**< Maximum 2D texture gather dimensions */
    int          maxTexture3D[3];            /**< Maximum 3D texture dimensions */
    int          maxTexture3DAlt[3];         /**< Maximum alternate 3D texture dimensions */
    int          maxTextureCubemap;          /**< Maximum Cubemap texture dimensions */
    int          maxTexture1DLayered[2];     /**< Maximum 1D layered texture dimensions */
    int          maxTexture2DLayered[3];     /**< Maximum 2D layered texture dimensions */
    int          maxTextureCubemapLayered[2];/**< Maximum Cubemap layered texture dimensions */
    int          maxSurface1D;               /**< Maximum 1D surface size */
    int          maxSurface2D[2];            /**< Maximum 2D surface dimensions */
    int          maxSurface3D[3];            /**< Maximum 3D surface dimensions */
    int          maxSurface1DLayered[2];     /**< Maximum 1D layered surface dimensions */
    int          maxSurface2DLayered[3];     /**< Maximum 2D layered surface dimensions */
    int          maxSurfaceCubemap;          /**< Maximum Cubemap surface size */
    int          maxSurfaceCubemapLayered[2];/**< Maximum Cubemap layered surface dimensions */
    size_t       surfaceAlignment;           /**< Alignment requirements for surfaces */
    int          concurrentKernels;          /**< Device can possibly execute multiple kernels concurrently */
    int          ECCEnabled;                 /**< Device has ECC support enabled */
    int          pciBusID;                   /**< PCI bus ID of the device */
    int          pciDeviceID;                /**< PCI device ID of the device */
    int          pciDomainID;                /**< PCI domain ID of the device */
    int          tccDriver;                  /**< 1 if device is a Tesla device using TCC driver */
    int          asyncEngineCount;           /**< Number of asynchronous engines */
    int          unifiedAddressing;          /**< Device shares a unified address space with the host */
    int          memoryBusWidth;             /**< Global memory bus width in bits */
    int          l2CacheSize;                /**< Size of L2 cache in bytes */
    int          persistingL2CacheMaxSize;   /**< Max l2 persisting lines capacity in bytes */
    int          maxThreadsPerMultiProcessor;/*< Maximum resident threads per multiprocessor */
    int          streamPrioritiesSupported;  /**< Device supports stream priorities */
    int          globalL1CacheSupported;     /**< Device supports caching globals in L1 */
    int          localL1CacheSupported;      /**< Device supports caching locals in L1 */
    size_t       sharedMemPerMultiprocessor; /**< Shared memory available per multiprocessor in bytes */
    int          regsPerMultiprocessor;      /**< 32-bit registers available per multiprocessor */
    int          managedMemory;              /**< Device supports allocating managed memory */
    int          isMultiGpuBoard;            /**< Device is on a multi-GPU board */
    int          multiGpuBoardGroupID;       /**< Unique identifier for a group of devices on the same board */
    int          hostNativeAtomicSupported;  /**< Host-device native atomics supported */
    int          pageableMemoryAccess;       /**< Coherent pageable memory access supported */
    int          concurrentManagedAccess;    /**< Concurrent managed memory access with CPU */
    int          computePreemptionSupported; /**< Device supports Compute Preemption */
    int          canUseHostPointerForRegisteredMem; /**< Same-VA host access to registered mem */
    int          cooperativeLaunch;          /**< Cooperative kernel launch supported */
    size_t       sharedMemPerBlockOptin;     /**< Max opt-in shared memory per block */
    int          pageableMemoryAccessUsesHostPageTables; /**< Pageable access via host page tables */
    int          directManagedMemAccessFromHost; /**< Host direct access to managed memory */
    int          maxBlocksPerMultiProcessor; /**< Maximum resident blocks per multiprocessor */
    int          accessPolicyMaxWindowSize;  /**< Max cudaAccessPolicyWindow::num_bytes */
    size_t       reservedSharedMemPerBlock;  /**< Shared memory reserved by driver per block */
    int          hostRegisterSupported;      /**< cudaHostRegister supported */
    int          sparseCudaArraySupported;   /**< Sparse CUDA arrays supported */
    int          hostRegisterReadOnlySupported; /**< Read-only host register supported */
    int          timelineSemaphoreInteropSupported; /**< Timeline semaphore interop supported */
    int          memoryPoolsSupported;       /**< cudaMallocAsync/mempool APIs supported */
    int          gpuDirectRDMASupported;     /**< GPUDirect RDMA supported */
    unsigned int gpuDirectRDMAFlushWritesOptions; /**< Flush-writes options bitmask */
    int          gpuDirectRDMAWritesOrdering;/**< GPUDirect RDMA writes ordering */
    unsigned int memoryPoolSupportedHandleTypes; /**< Mempool IPC handle types bitmask */
    int          deferredMappingCudaArraySupported; /**< Deferred mapping CUDA arrays */
    int          ipcEventSupported;          /**< IPC Events supported */
    int          clusterLaunch;              /**< Cluster launch supported */
    int          unifiedFunctionPointers;    /**< Unified function pointers */
    int          deviceNumaConfig;           /**< NUMA configuration (cudaDeviceNumaConfig) */
    int          deviceNumaId;               /**< NUMA node ID of the GPU memory */
    int          mpsEnabled;                 /**< Contexts shared via MPS */
    int          hostNumaId;                 /**< NUMA ID of closest host node or -1 */
    unsigned int gpuPciDeviceID;             /**< Combined 16-bit PCI device+vendor ID */
    unsigned int gpuPciSubsystemID;          /**< Combined 16-bit PCI subsystem IDs */
    int          hostNumaMultinodeIpcSupported; /**< HostNuma location IPC between nodes */
    int          reserved[56];               /**< Reserved for future use */
};

/* cudaDeviceAttr — transcribed from the public enum at driver_types.h
 * :1918-2059 (values coincide with the driver CU_device_attribute
 * numbering for the codes served; per-code differential via the SA-0158
 * probe). Only the enumerators this layer may see are named here; the
 * parameter type is the enum per the public signature, but callers pass
 * ints — we keep the public spelling. */
enum cudaDeviceAttr
{
    cudaDevAttrMaxThreadsPerBlock              = 1,
    cudaDevAttrMaxBlockDimX                    = 2,
    cudaDevAttrMaxBlockDimY                    = 3,
    cudaDevAttrMaxBlockDimZ                    = 4,
    cudaDevAttrMaxGridDimX                     = 5,
    cudaDevAttrMaxGridDimY                     = 6,
    cudaDevAttrMaxGridDimZ                     = 7,
    cudaDevAttrMaxSharedMemoryPerBlock         = 8,
    cudaDevAttrTotalConstantMemory             = 9,
    cudaDevAttrWarpSize                        = 10,
    cudaDevAttrMaxPitch                        = 11,
    cudaDevAttrMaxRegistersPerBlock            = 12,
    cudaDevAttrClockRate                       = 13,
    cudaDevAttrTextureAlignment                = 14,
    cudaDevAttrGpuOverlap                      = 15,
    cudaDevAttrMultiProcessorCount             = 16,
    cudaDevAttrKernelExecTimeout               = 17,
    cudaDevAttrIntegrated                      = 18,
    cudaDevAttrCanMapHostMemory                = 19,
    cudaDevAttrComputeMode                     = 20,
    cudaDevAttrMaxTexture1DWidth               = 21,
    cudaDevAttrMaxTexture2DWidth               = 22,
    cudaDevAttrMaxTexture2DHeight              = 23,
    cudaDevAttrMaxTexture3DWidth               = 24,
    cudaDevAttrMaxTexture3DHeight              = 25,
    cudaDevAttrMaxTexture3DDepth               = 26,
    cudaDevAttrMaxTexture2DLayeredWidth        = 27,
    cudaDevAttrMaxTexture2DLayeredHeight       = 28,
    cudaDevAttrMaxTexture2DLayeredLayers       = 29,
    cudaDevAttrSurfaceAlignment                = 30,
    cudaDevAttrConcurrentKernels               = 31,
    cudaDevAttrEccEnabled                      = 32,
    cudaDevAttrPciBusId                        = 33,
    cudaDevAttrPciDeviceId                     = 34,
    cudaDevAttrTccDriver                       = 35,
    cudaDevAttrMemoryClockRate                 = 36,
    cudaDevAttrGlobalMemoryBusWidth            = 37,
    cudaDevAttrL2CacheSize                     = 38,
    cudaDevAttrMaxThreadsPerMultiProcessor     = 39,
    cudaDevAttrAsyncEngineCount                = 40,
    cudaDevAttrUnifiedAddressing               = 41,
    cudaDevAttrMaxTexture1DLayeredWidth        = 42,
    cudaDevAttrMaxTexture1DLayeredLayers       = 43,
    cudaDevAttrMaxTexture2DGatherWidth         = 45,
    cudaDevAttrMaxTexture2DGatherHeight        = 46,
    cudaDevAttrMaxTexture3DWidthAlt            = 47,
    cudaDevAttrMaxTexture3DHeightAlt           = 48,
    cudaDevAttrMaxTexture3DDepthAlt            = 49,
    cudaDevAttrPciDomainId                     = 50,
    cudaDevAttrTexturePitchAlignment           = 51,
    cudaDevAttrMaxTextureCubemapWidth          = 52,
    cudaDevAttrMaxTextureCubemapLayeredWidth   = 53,
    cudaDevAttrMaxTextureCubemapLayeredLayers  = 54,
    cudaDevAttrMaxSurface1DWidth               = 55,
    cudaDevAttrMaxSurface2DWidth               = 56,
    cudaDevAttrMaxSurface2DHeight              = 57,
    cudaDevAttrMaxSurface3DWidth               = 58,
    cudaDevAttrMaxSurface3DHeight              = 59,
    cudaDevAttrMaxSurface3DDepth               = 60,
    cudaDevAttrMaxSurface1DLayeredWidth        = 61,
    cudaDevAttrMaxSurface1DLayeredLayers       = 62,
    cudaDevAttrMaxSurface2DLayeredWidth        = 63,
    cudaDevAttrMaxSurface2DLayeredHeight       = 64,
    cudaDevAttrMaxSurface2DLayeredLayers       = 65,
    cudaDevAttrMaxSurfaceCubemapWidth          = 66,
    cudaDevAttrMaxSurfaceCubemapLayeredWidth   = 67,
    cudaDevAttrMaxSurfaceCubemapLayeredLayers  = 68,
    cudaDevAttrMaxTexture1DLinearWidth         = 69,
    cudaDevAttrMaxTexture2DLinearWidth         = 70,
    cudaDevAttrMaxTexture2DLinearHeight        = 71,
    cudaDevAttrMaxTexture2DLinearPitch         = 72,
    cudaDevAttrMaxTexture2DMipmappedWidth      = 73,
    cudaDevAttrMaxTexture2DMipmappedHeight     = 74,
    cudaDevAttrComputeCapabilityMajor          = 75,
    cudaDevAttrComputeCapabilityMinor          = 76,
    cudaDevAttrMaxTexture1DMipmappedWidth      = 77,
    cudaDevAttrStreamPrioritiesSupported       = 78,
    cudaDevAttrGlobalL1CacheSupported          = 79,
    cudaDevAttrLocalL1CacheSupported           = 80,
    cudaDevAttrMaxSharedMemoryPerMultiprocessor = 81,
    cudaDevAttrMaxRegistersPerMultiprocessor   = 82,
    cudaDevAttrManagedMemory                   = 83,
    cudaDevAttrIsMultiGpuBoard                 = 84,
    cudaDevAttrMultiGpuBoardGroupID            = 85,
    cudaDevAttrHostNativeAtomicSupported       = 86,
    cudaDevAttrSingleToDoublePrecisionPerfRatio = 87,
    cudaDevAttrPageableMemoryAccess            = 88,
    cudaDevAttrConcurrentManagedAccess         = 89,
    cudaDevAttrComputePreemptionSupported      = 90,
    cudaDevAttrCanUseHostPointerForRegisteredMem = 91,
    cudaDevAttrReserved92                      = 92,
    cudaDevAttrReserved93                      = 93,
    cudaDevAttrReserved94                      = 94,
    cudaDevAttrCooperativeLaunch               = 95,
    cudaDevAttrReserved96                      = 96,
    cudaDevAttrMaxSharedMemoryPerBlockOptin    = 97,
    cudaDevAttrCanFlushRemoteWrites            = 98,
    cudaDevAttrHostRegisterSupported           = 99,
    cudaDevAttrPageableMemoryAccessUsesHostPageTables = 100,
    cudaDevAttrDirectManagedMemAccessFromHost  = 101,
    cudaDevAttrMaxBlocksPerMultiprocessor      = 106,
    cudaDevAttrMaxPersistingL2CacheSize        = 108,
    cudaDevAttrMaxAccessPolicyWindowSize       = 109,
    cudaDevAttrReservedSharedMemoryPerBlock    = 111,
    cudaDevAttrSparseCudaArraySupported        = 112,
    cudaDevAttrHostRegisterReadOnlySupported   = 113,
    cudaDevAttrTimelineSemaphoreInteropSupported = 114,
    cudaDevAttrMemoryPoolsSupported            = 115,
    cudaDevAttrGPUDirectRDMASupported          = 116,
    cudaDevAttrGPUDirectRDMAFlushWritesOptions = 117,
    cudaDevAttrGPUDirectRDMAWritesOrdering     = 118,
    cudaDevAttrMemoryPoolSupportedHandleTypes  = 119,
    cudaDevAttrClusterLaunch                   = 120,
    cudaDevAttrDeferredMappingCudaArraySupported = 121,
    cudaDevAttrReserved122                     = 122,
    cudaDevAttrReserved123                     = 123,
    cudaDevAttrReserved124                     = 124,
    cudaDevAttrIpcEventSupport                 = 125,
    cudaDevAttrMemSyncDomainCount              = 126,
    cudaDevAttrReserved127                     = 127,
    cudaDevAttrReserved128                     = 128,
    cudaDevAttrReserved129                     = 129,
    cudaDevAttrNumaConfig                      = 130,
    cudaDevAttrNumaId                          = 131,
    cudaDevAttrReserved132                     = 132,
    cudaDevAttrMpsEnabled                      = 133,
    cudaDevAttrHostNumaId                      = 134,
    cudaDevAttrD3D12CigSupported               = 135,
    cudaDevAttrVulkanCigSupported              = 138,
    cudaDevAttrGpuPciDeviceId                  = 139,
    cudaDevAttrGpuPciSubsystemId               = 140,
    cudaDevAttrReserved141                     = 141,
    cudaDevAttrHostNumaMemoryPoolsSupported    = 142,
    cudaDevAttrHostNumaMultinodeIpcSupported   = 143,
    cudaDevAttrHostMemoryPoolsSupported        = 144,
    cudaDevAttrReserved145                     = 145,
    cudaDevAttrOnlyPartialHostNativeAtomicSupported = 147,
    cudaDevAttrMax
};

/* ---- additional error codes (values per public driver_types.h enum
 * cudaError; the ones this build can produce / consumers may check) ---- */
#define cudaErrorNoDevice                    100
#define cudaErrorInvalidDevice               101
#define cudaErrorNotSupported                801

/* ---- stream / event flags (driver_types.h:100-101, 123-129) --------- */
#define cudaStreamDefault                    0x00
#define cudaStreamNonBlocking                0x01
#define cudaEventDefault                     0x00
#define cudaEventBlockingSync                0x01
#define cudaEventDisableTiming               0x02
#define cudaEventInterprocess                0x04
#define cudaEventRecordDefault               0x00

/* cudaStreamCaptureStatus (driver_types.h:1418-1423) — this build never
 * captures (capture = compat-launch scope), so cudaStreamIsCapturing
 * always reports cudaStreamCaptureStatusNone; the enumerator values are
 * transcribed for ABI/consumer completeness. */
enum cudaStreamCaptureStatus {
    cudaStreamCaptureStatusNone        = 0,
    cudaStreamCaptureStatusActive      = 1,
    cudaStreamCaptureStatusInvalidated = 2
};

/* ---- host-memory flags (driver_types.h:87-96; numerically identical to
 * the driver CU_MEMHOSTALLOC/REGISTER flags — ocrt_driver.h notes — so
 * flags pass through unchanged; per-flag differential by the probe) ---- */
#define cudaHostAllocDefault                 0x00
#define cudaHostAllocPortable                0x01
#define cudaHostAllocMapped                  0x02
#define cudaHostAllocWriteCombined           0x04
#define cudaHostRegisterDefault              0x00
#define cudaHostRegisterPortable             0x01
#define cudaHostRegisterMapped               0x02
#define cudaHostRegisterIoMemory             0x04
#define cudaHostRegisterReadOnly             0x08

/* ---- streams family (cuda_runtime_api.h decl lines in comments) ----- */

OCRT_COMPAT_API cudaError_t cudaStreamCreate(cudaStream_t *pStream);
OCRT_COMPAT_API cudaError_t cudaStreamCreateWithFlags(cudaStream_t *pStream,
                                                      unsigned int flags);
OCRT_COMPAT_API cudaError_t cudaStreamCreateWithPriority(cudaStream_t *pStream,
                                                         unsigned int flags,
                                                         int priority);
OCRT_COMPAT_API cudaError_t cudaStreamDestroy(cudaStream_t stream);
OCRT_COMPAT_API cudaError_t cudaStreamSynchronize(cudaStream_t stream);
OCRT_COMPAT_API cudaError_t cudaStreamQuery(cudaStream_t stream);
OCRT_COMPAT_API cudaError_t cudaStreamWaitEvent(cudaStream_t stream,
                                                cudaEvent_t event,
                                                unsigned int flags);
OCRT_COMPAT_API cudaError_t cudaStreamGetPriority(cudaStream_t hStream,
                                                  int *priority);
OCRT_COMPAT_API cudaError_t cudaStreamIsCapturing(cudaStream_t stream,
                                                  enum cudaStreamCaptureStatus *pCaptureStatus);

/* ---- events family --------------------------------------------------- */

OCRT_COMPAT_API cudaError_t cudaEventCreate(cudaEvent_t *event);
OCRT_COMPAT_API cudaError_t cudaEventCreateWithFlags(cudaEvent_t *event,
                                                     unsigned int flags);
OCRT_COMPAT_API cudaError_t cudaEventDestroy(cudaEvent_t event);
OCRT_COMPAT_API cudaError_t cudaEventRecord(cudaEvent_t event,
                                            cudaStream_t stream);
OCRT_COMPAT_API cudaError_t cudaEventRecordWithFlags(cudaEvent_t event,
                                                     cudaStream_t stream,
                                                     unsigned int flags);
OCRT_COMPAT_API cudaError_t cudaEventSynchronize(cudaEvent_t event);
OCRT_COMPAT_API cudaError_t cudaEventQuery(cudaEvent_t event);
OCRT_COMPAT_API cudaError_t cudaEventElapsedTime(float *ms,
                                                 cudaEvent_t start,
                                                 cudaEvent_t end);

/* ---- device family --------------------------------------------------- */

OCRT_COMPAT_API cudaError_t cudaGetDevice(int *device);
OCRT_COMPAT_API cudaError_t cudaSetDevice(int device);
OCRT_COMPAT_API cudaError_t cudaGetDeviceCount(int *count);
OCRT_COMPAT_API cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp *prop,
                                                    int device);
OCRT_COMPAT_API cudaError_t cudaDeviceGetAttribute(int *value,
                                                   enum cudaDeviceAttr attr,
                                                   int device);
OCRT_COMPAT_API cudaError_t cudaDeviceSynchronize(void);
OCRT_COMPAT_API cudaError_t cudaDeviceGetStreamPriorityRange(int *leastPriority,
                                                             int *greatestPriority);
OCRT_COMPAT_API cudaError_t cudaDeviceCanAccessPeer(int *canAccessPeer,
                                                    int device, int peerDevice);

/* ---- error names / strings (OQ-22) ---------------------------------- */

OCRT_COMPAT_API const char *cudaGetErrorString(cudaError_t error);
OCRT_COMPAT_API const char *cudaGetErrorName(cudaError_t error);

/* ---- version queries --------------------------------------------------
 * cudaDriverGetVersion: the driver's encoded version (cuDriverGetVersion
 * value, passed through). cudaRuntimeGetVersion: the CUDA runtime API
 * version THIS compatibility surface implements — a declared contract of
 * this build (CUDA 13.0 → 13000), not a value copied from any binary;
 * frameworks use it for API-availability gating. */
OCRT_COMPAT_API cudaError_t cudaDriverGetVersion(int *driverVersion);
OCRT_COMPAT_API cudaError_t cudaRuntimeGetVersion(int *runtimeVersion);

/* ---- host (pinned) memory family (OQ-21) ---------------------------- */

OCRT_COMPAT_API cudaError_t cudaHostAlloc(void **pHost, size_t size,
                                          unsigned int flags);
OCRT_COMPAT_API cudaError_t cudaFreeHost(void *ptr);
OCRT_COMPAT_API cudaError_t cudaHostRegister(void *ptr, size_t size,
                                             unsigned int flags);
OCRT_COMPAT_API cudaError_t cudaHostUnregister(void *ptr);

#ifdef __cplusplus
}
#endif
#endif /* OCRT_COMPAT_H */
