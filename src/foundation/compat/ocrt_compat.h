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

/* ====================================================================
 * SA-0159 additions (T-foundation-pytorch-mem-e2e)
 *
 * WHY this batch exists (loader reality, 2026-12-18 — corrects the
 * SA-0158 §2.1 lazy-binding assumption for the Python path):
 *   CPython dlopens extension modules with RTLD_NOW (verified:
 *   sys.getdlopenflags() == 2), and RTLD_NOW resolves EVERY undefined
 *   symbol in the whole dependency closure before dlopen returns. The
 *   eager closure of torch._C (32 libraries, nm/readelf-verified)
 *   references 104 cudart symbols; torch/lib-wide (incl. the lazily
 *   loaded libtorch_cuda_linalg.so) references 106. `import torch`
 *   therefore FAILS AT LOAD unless all of them exist — lazy per-call
 *   iteration is impossible on this path. This section adds the missing
 *   64 symbols (total surface = 106) in three behavior tiers:
 *
 *   T1 REAL (compat_x159.c, differential-probed): cudaPointerGetAttributes
 *      / cudaProfilerStart / cudaProfilerStop / cudaDeviceGetPCIBusId.
 *   T2 BOOKKEEPING (compat_reg.c, host-side only, no driver calls):
 *      the __cudaRegister* family (called from ELF constructors at
 *      dlopen time — nvcc fatbin registration; official semantics under
 *      lazy module loading = host-side record, materialization deferred),
 *      __cudaGetKernel (registry lookup), __cudaPush/PopCallConfiguration
 *      (per-thread launch-config stack).
 *   T3 GATE (compat_gate.c + 2 internal gates in compat_reg.c): every
 *      remaining symbol (launch / library / func-attr / occupancy / graph
 *      / capture / mempool / IPC / peer families) returns
 *      cudaErrorNotSupported (801) WITHOUT touching sticky error state,
 *      device state, or the driver — a documented capability declaration
 *      marking the SA-0160 (compat-launch) / SA-0161 boundary. The gate
 *      is the kernel wall made observable: if the memory path ever calls
 *      one, the framework sees a clean 801 instead of silent corruption.
 *      SA-0160 UPDATE: the launch family left the silent-gate tier —
 *      __cudaLaunchKernel/cudaLaunchKernel now apply the SA-0160 launch
 *      policy (real engine where covered, LOUD abort where not; OQ-28:
 *      the nvcc stub macro discards return values, so a silent 801 there
 *      corrupts data), and ExC/Cooperative became loud walls. See
 *      compat_launch.c. The remaining gates are unchanged.
 *
 * Gate signature notation policy (clean-room, ABI-faithful):
 *   - pointer parameters to heavy structs the gate never dereferences are
 *     spelled `void *` / `const void *` (ABI-identical to the public
 *     struct pointer); the public type + cuda_runtime_api.h line is cited
 *     per declaration;
 *   - enum parameters are spelled `int` (C enum ABI = int) with the public
 *     enum name cited;
 *   - by-value structs ARE transcribed exactly (dim3 = 12 bytes, IPC
 *     handles = 64 bytes — probe-verified sizes);
 *   - full enum/struct transcription lands with the real implementations
 *     in SA-0160/0161.
 *
 * Thread model / init: T2 bookkeeping never calls compat_ensure (it must
 * work inside dlopen constructors, before any driver init — mirroring the
 * official host-side registration). T1 real entries follow the SA-0158
 * pattern (compat_ensure + sticky recording). T3 gates touch nothing.
 * ==================================================================== */

/* ---- additional error codes (values per public driver_types.h enum
 *      cudaError; names verified against the enum body, 2026-12-18) ---- */
#define cudaErrorMissingConfiguration   52   /* driver_types.h:459  (empty launch-config pop — probe P5) */
#define cudaErrorInvalidDeviceFunction  98   /* driver_types.h:524  (kernel registry miss — probe P4)    */
#define cudaErrorNotSupported          801   /* gate return value (mapping row added SA-0158)            */

/* ---- types (transcribed from public headers; line refs inline) ------- */

/* enum cudaMemoryType — driver_types.h:1234-1240 */
enum cudaMemoryType {
    cudaMemoryTypeUnregistered = 0,
    cudaMemoryTypeHost         = 1,
    cudaMemoryTypeDevice       = 2,
    cudaMemoryTypeManaged      = 3
};

/* struct cudaPointerAttributes — driver_types.h:1618-1660.
 * Probe-verified (2026-12-18): sizeof == 88; offsets type=0 device=4
 * devicePointer=8 hostPointer=16 reserved=24. CORRECTED reserved finding
 * (oq24c byte dump): the official OVERWRITES reserved[0..7] with internal
 * ASLR-dependent values (unreproducible by design; field documented
 * "Must be zero"; no consumer reads it). This build leaves `reserved`
 * untouched — documented divergence on a reserved field. */
struct cudaPointerAttributes
{
    enum cudaMemoryType type;   /* driver_types.h:1624 */
    int device;                 /* driver_types.h:1635 */
    void *devicePointer;        /* driver_types.h:1641 */
    void *hostPointer;          /* driver_types.h:1659 */
    long reserved[8];           /* driver_types.h:1664 — "must be zero" per doc,
                                 * but the official impl leaves caller bytes; we mirror
                                 * the OBSERVED behavior (2026-12-18 probe). */
};

/* dim3 — vector_types.h:578-594 (C-visible subset: three unsigned ints;
 * the C++ constructors are caller-side and irrelevant to the ABI).
 * Probe-verified sizeof == 12. Passed BY VALUE in launch signatures. */
struct dim3 {
    unsigned int x, y, z;
};

/* IPC handles — driver_types.h:2567 (CUDA_IPC_HANDLE_SIZE = 64) +
 * 2571-2583. Passed BY VALUE in the cudaIpcOpen* gate signatures. */
typedef struct cudaIpcMemHandle_st {
    char reserved[64];
} cudaIpcMemHandle_t;
typedef struct cudaIpcEventHandle_st {
    char reserved[64];
} cudaIpcEventHandle_t;

/* opaque handle typedefs — driver_types.h lines cited per entry */
typedef struct CUkern_st           *cudaKernel_t;   /* :3048 */
typedef struct CUlib_st            *cudaLibrary_t;  /* :3261 */
typedef struct CUmemPoolHandle_st  *cudaMemPool_t;  /* :3266 */
typedef struct CUgraph_st          *cudaGraph_t;    /* :3023 */
typedef struct CUgraphExec_st      *cudaGraphExec_t;/* :3555 */
typedef struct CUgraphNode_st      *cudaGraphNode_t;/* :3028 */
typedef struct CUuserObject_st     *cudaUserObject_t;/* :3033 */
typedef unsigned long long           cudaGraphConditionalHandle; /* :3038 (BY VALUE u64) */

/* callback typedefs */
typedef void (*cudaHostFn_t)(void *userData);        /* driver_types.h:1397 */
typedef void (*cudaStreamCallback_t)(cudaStream_t stream, cudaError_t status,
                                     void *userData);/* cuda_runtime_api.h:2229 */

/* enum cudaStreamCaptureMode — driver_types.h:1429-1433 */
enum cudaStreamCaptureMode {
    cudaStreamCaptureModeGlobal      = 0,
    cudaStreamCaptureModeThreadLocal = 1,
    cudaStreamCaptureModeRelaxed     = 2
};

/* enum cudaDriverEntryPointQueryResult — driver_types.h:3668-3676 */
enum cudaDriverEntryPointQueryResult {
    cudaDriverEntryPointSuccess             = 0,
    cudaDriverEntryPointSymbolNotFound      = 1,
    cudaDriverEntryPointVersionNotSufficent = 2
};

/* ---- T1 real implementations (compat_x159.c) ------------------------- */

/* cudaPointerGetAttributes — cuda_runtime_api.h:8446.
 * Official behavior matrix (black-box probe 2026-12-18, WSL):
 *   device memory    → ret 0, type=Device(2),    device=ordinal,
 *                      devicePointer==ptr, hostPointer=NULL
 *   pinned host      → ret 0, type=Host(1),      device=ordinal,
 *                      devicePointer==ptr, hostPointer==ptr
 *   plain host / stack / NULL / garbage
 *                    → ret 0, type=Unregistered(0), device=-2 (observed
 *                      sentinel, no public name), devicePointer=NULL,
 *                      hostPointer==ptr echoed (NULL stays NULL)
 *                      (public doc note, cuda_runtime_api.h:8390-8392:
 *                      "In CUDA 11.0 forward passing host pointer will
 *                      return cudaMemoryTypeUnregistered ... and call will
 *                      return cudaSuccess")
 *   attributes==NULL → ret 1 (InvalidValue)
 *   `reserved` untouched (caller bytes survive — probe).
 *   Managed (CU_MEMORYTYPE_UNIFIED→cudaMemoryTypeManaged) mapping is
 *   UNOBSERVABLE on this WSL host (cudaMallocManaged fails, ret 1 — probe);
 *   implemented per the public field docs (UVA: same address host+device). */
OCRT_COMPAT_API cudaError_t cudaPointerGetAttributes(struct cudaPointerAttributes *attributes,
                                                     const void *ptr);

/* cudaProfilerStart / cudaProfilerStop — cuda_profiler_api.h:102/123.
 * Official observed (probe P2, no profiler tool attached): ret 0; public
 * doc: "\return cudaSuccess". This build has no profiler backend, so the
 * documented no-tool behavior is the parity target. */
OCRT_COMPAT_API cudaError_t cudaProfilerStart(void);
OCRT_COMPAT_API cudaError_t cudaProfilerStop(void);

/* cudaDeviceGetPCIBusId — cuda_runtime_api.h:669.
 * Official observed on WSL (probe P3): ret 0, string "0000:01:00.0" for
 * device 0, matching attributes PciDomainId(50)=0x0000 / PciBusId(33)=0x01 /
 * PciDeviceId(34)=0x00 → format "%04x:%02x:%02x.0". NOTE: the WSL driver
 * exports NO cuDeviceGetPciInfo* (OQ-26) — the official runtime evidently
 * sources these values the same way we do (driver attribute pass-through,
 * SA-0158 E-D5 parity-verified). Function part: no attribute exists → the
 * observed constant 0 is used; multi-function-device caveat documented. */
OCRT_COMPAT_API cudaError_t cudaDeviceGetPCIBusId(char *pciBusId, int len, int device);

/* cudaStreamGetCaptureInfo — cuda_runtime_api.h:2686-2689.
 * PROMOTED from gate to real impl (SA-0159 iter-2): torch's lazy CUDA init
 * calls it (wall data 2026-12-18 — gate trace). Driver pass-through to
 * cuStreamGetCaptureInfo_v3 (the _v3 export matches this 7-output shape;
 * ocrt_driver.h carries the nm + cuda.h provenance). This build never
 * captures → the driver answers None/empty for every stream (honest state;
 * SA-0158 cudaStreamIsCapturing precedent). edgeData_out spelled const
 * void** (public type const cudaGraphEdgeData** — ABI-identical pointer;
 * the driver writes its own 8-byte CUgraphEdgeData twin). */
OCRT_COMPAT_API cudaError_t cudaStreamGetCaptureInfo(
        cudaStream_t stream,
        enum cudaStreamCaptureStatus *captureStatus_out,
        unsigned long long *id_out,
        cudaGraph_t *graph_out,
        const cudaGraphNode_t **dependencies_out,
        const void **edgeData_out,
        size_t *numDependencies_out);

/* cudaGetDriverEntryPointByVersion — cuda_runtime_api.h:13180.
 * PROMOTED from gate to real impl (SA-0159 iter-2): torch's lazy CUDA init
 * calls it (wall data 2026-12-18 — gate trace). Driver pass-through to
 * cuGetProcAddress — the driver's OWN entry-point resolver (runtime doc
 * \sa link). Version/flag/symbol semantics stay driver-owned (public doc:
 * version > driver → InvalidValue; unknown symbol → success + NULL fn +
 * status SymbolNotFound). driverStatus spelled int* (public enum
 * cudaDriverEntryPointQueryResult* — values coincide with the driver's
 * CUdriverProcAddressQueryResult, 0/1/2, cuda.h:2419-2423). */
OCRT_COMPAT_API cudaError_t cudaGetDriverEntryPointByVersion(
        const char *symbol, void **funcPtr, unsigned int cudaVersion,
        unsigned long long flags, int *driverStatus);

/* ---- T2 registration bookkeeping (compat_reg.c) -----------------------
 * crt/host_runtime.h + crt/device_functions.h declarations (public shipped
 * headers). These run from ELF constructors at dlopen time (nvcc fatbin
 * registration of libtorch_nvshmem / libtorch_cuda / linalg). */

/* void** __cudaRegisterFatBinary(void *fatCubin) — host_runtime.h:189.
 * Returns an opaque non-NULL token (this build: pointer to the internal
 * registration record). The fatbin image is NOT parsed (official parses it;
 * documented divergence — registration validity is unobservable to callers
 * beyond handle round-trip). */
OCRT_COMPAT_API void **__cudaRegisterFatBinary(void *fatCubin);

/* void __cudaRegisterFatBinaryEnd(void **fatCubinHandle) — host_runtime.h:193 */
OCRT_COMPAT_API void __cudaRegisterFatBinaryEnd(void **fatCubinHandle);

/* void __cudaRegisterVar(void**, char *hostVar, char *deviceAddress,
 * const char *deviceName, int ext, size_t size, int constant, int global)
 * — host_runtime.h:201-209 */
OCRT_COMPAT_API void __cudaRegisterVar(void **fatCubinHandle, char *hostVar,
                                       char *deviceAddress,
                                       const char *deviceName, int ext,
                                       size_t size, int constant, int global);

/* void __cudaRegisterFunction(void **fatCubinHandle, const char *hostFun,
 * char *deviceFun, const char *deviceName, int thread_limit, uint3 *tid,
 * uint3 *bid, dim3 *bDim, dim3 *gDim, int *wSize) — host_runtime.h:246-256.
 * uint3-star / dim3-star / int-star parameters spelled void* (ABI-identical
 * pointers; bookkeeping ignores them — full typing lands with SA-0160). */
OCRT_COMPAT_API void __cudaRegisterFunction(void **fatCubinHandle,
                                            const char *hostFun,
                                            char *deviceFun,
                                            const char *deviceName,
                                            int thread_limit,
                                            void *tid, void *bid,
                                            void *bDim, void *gDim,
                                            void *wSize);

/* void __cudaUnregisterFatBinary(void **fatCubinHandle) — host_runtime.h:197.
 * Called via atexit in the official registration pattern — must stay
 * exit-safe (no driver calls). */
OCRT_COMPAT_API void __cudaUnregisterFatBinary(void **fatCubinHandle);

/* char __cudaInitModule(void **fatCubinHandle) — host_runtime.h:223.
 * GATE (T3): char-returning internal symbol, semantics not publicly
 * documented, unreachable on the memory path (only libtorch_cuda_linalg
 * references it; that library is outside the eager closure). Returns
 * (char)1 = "not initialized" failure signal. Referenced-for-robustness
 * (linalg lazy-load completeness). */
OCRT_COMPAT_API char __cudaInitModule(void **fatCubinHandle);

/* cudaError_t __cudaGetKernel(cudaKernel_t *kernelPtr, const void *entryFuncAddr)
 * — crt/device_functions.h:2930. Registry lookup: hit → *kernelPtr = opaque
 * token (SA-0160: the registration FUNCTION node — per-kernel identity for
 * the launch engine, which materializes a real driver function handle from
 * it; still opaque to callers); miss → 98
 * cudaErrorInvalidDeviceFunction (probe P4: official returns 98 for an
 * unregistered address; the official also WRITES the out-param on miss —
 * value not captured in P4; x159 probe X4 compares; this build writes NULL
 * until proven otherwise). */
OCRT_COMPAT_API cudaError_t __cudaGetKernel(cudaKernel_t *kernelPtr,
                                            const void *entryFuncAddr);

/* cudaError_t __cudaLaunchKernel(cudaKernel_t, dim3, dim3, void**, size_t,
 * cudaStream_t) — crt/device_functions.h:2932-2939.
 * SA-0160 launch policy (was: T3 gate 801 — OQ-28 silent wall): real launch
 * via the materialization engine where covered; LOUD abort (process-level)
 * where not — the nvcc stub macro discards this return value, so an error
 * return would be silent. See compat_launch.c + OCRT_COMPAT_LAUNCH_MODE. */
OCRT_COMPAT_API cudaError_t __cudaLaunchKernel(cudaKernel_t kernel,
                                               struct dim3 gridDim,
                                               struct dim3 blockDim,
                                               void **args, size_t sharedMem,
                                               cudaStream_t stream);

/* unsigned __cudaPushCallConfiguration(dim3, dim3, size_t, CUstream_st*)
 * — crt/device_functions.h:2924-2927. Per-thread launch-config stack push
 * (T2, host-side TLS — official semantics per the crt headers' usage).
 * Probe P5: official push → 0. */
OCRT_COMPAT_API unsigned __cudaPushCallConfiguration(struct dim3 gridDim,
                                                     struct dim3 blockDim,
                                                     size_t sharedMem,
                                                     cudaStream_t stream);

/* cudaError_t __cudaPopCallConfiguration(dim3*, dim3*, size_t*, void*)
 * — crt/host_runtime.h:86-91. Stack pop; probe P5: round-trip values
 * exact, empty-stack pop → 52 cudaErrorMissingConfiguration (+ sticky). */
OCRT_COMPAT_API cudaError_t __cudaPopCallConfiguration(struct dim3 *gridDim,
                                                       struct dim3 *blockDim,
                                                       size_t *sharedMem,
                                                       void *stream);

/* ---- T3 public capability gates (compat_gate.c) ------------------------
 * All return cudaErrorNotSupported (801); none touch sticky/device/driver.
 * Family → owning ticket: launch/library/func = SA-0160 (compat-launch);
 * graph/capture/mempool/IPC/peer/2DAsync = SA-0161+ (async/graph tickets).
 * Promotion rule: any gate hit on the memory path (E2E stage log / gate
 * trace) is recorded as wall data and promoted with a differential probe
 * in the owning ticket. */

/* -- launch family (4) — SA-0160 launch policy (were: plain 801 gates):
 * __cudaLaunchKernel + cudaLaunchKernel = real-launch engine where covered,
 * LOUD abort where not (OQ-28: the nvcc stub macro discards the return —
 * a silent 801 there corrupts data); ExC/Cooperative = loud wall (SA-0161
 * scope); cudaLaunchHostFunc = plain gate (not a kernel launch). Mode
 * contract: OCRT_COMPAT_LAUNCH_MODE — see compat_launch.c. -- */
OCRT_COMPAT_API cudaError_t cudaLaunchKernel(const void *func,
                                             struct dim3 gridDim,
                                             struct dim3 blockDim,
                                             void **args, size_t sharedMem,
                                             cudaStream_t stream); /* :3766 */
OCRT_COMPAT_API cudaError_t cudaLaunchKernelExC(const void *config, /* cudaLaunchConfig_t* :3829 / driver_types.h:4018 */
                                                const void *func,
                                                void **args);
OCRT_COMPAT_API cudaError_t cudaLaunchCooperativeKernel(const void *func,
                                                         struct dim3 gridDim,
                                                         struct dim3 blockDim,
                                                         void **args,
                                                         size_t sharedMem,
                                                         cudaStream_t stream); /* :3886 */
OCRT_COMPAT_API cudaError_t cudaLaunchHostFunc(cudaStream_t stream,
                                               cudaHostFn_t fn,
                                               void *userData); /* :4145 */

/* -- library / symbol family (5) -- */
OCRT_COMPAT_API cudaError_t cudaLibraryLoadData(cudaLibrary_t *library,
                                                const void *code,
                                                int *jitOptions, /* enum cudaJitOption* */
                                                void **jitOptionsValues,
                                                unsigned int numJitOptions,
                                                int *libraryOptions, /* enum cudaLibraryOption* */
                                                void **libraryOptionValues,
                                                unsigned int numLibraryOptions); /* :13253 */
OCRT_COMPAT_API cudaError_t cudaLibraryGetKernel(cudaKernel_t *pKernel,
                                                 cudaLibrary_t library,
                                                 const char *name); /* :13359 */
OCRT_COMPAT_API cudaError_t cudaLibraryUnload(cudaLibrary_t library); /* :13334 */
OCRT_COMPAT_API cudaError_t cudaGetSymbolAddress(void **devPtr,
                                                 const void *symbol); /* :7045 */
OCRT_COMPAT_API cudaError_t cudaMemcpyToSymbol(const void *symbol,
                                               const void *src,
                                               size_t count, size_t offset,
                                               enum cudaMemcpyKind kind); /* :6231 */

/* -- function attributes / occupancy family (5) --
 *
 * SA-0162 PROMOTION (4 of 5): cudaFuncGetAttributes / cudaFuncSetAttribute /
 * cudaOccupancyMaxActiveBlocksPerMultiprocessor{,WithFlags} left the gate
 * tier — real impls in compat_funcattr.c (registry resolve → materialize →
 * driver cuFuncGetAttribute / cuFuncSetAttribute / cuOccupancy* pass-through;
 * the flash-attention unblock, SA-0161 appendix A / OQ-A). Symbols stay in
 * the 106-surface map (libcudart159.map UNCHANGED).
 * cudaKernelSetAttributeForDevice STAYS a gate: it consumes a cudaKernel_t
 * produced by cudaLibraryGetKernel (still gated) — unreachable on every
 * verified path; its promotion needs the library family (SA-0163+ boundary).
 *
 * struct cudaFuncAttributes — transcribed field-for-field from the public
 * struct at driver_types.h:1663-1780 (CUDA 13.0.96 headers; the
 * "full enum/struct transcription lands with the real implementations"
 * promise above). Layout must match the official ABI EXACTLY (consumers
 * were compiled against the public header): the SA-0162 differential probe
 * compares sizeof + every field against the official output, and observes
 * reserved[16] behavior (the official does NOT touch it — caller bytes
 * survive; probe P0/P0b 2026-12-18). */
struct cudaFuncAttributes
{
    size_t sharedSizeBytes;      /**< driver_types.h:1663+ (static smem/block) */
    size_t constSizeBytes;
    size_t localSizeBytes;
    int maxThreadsPerBlock;
    int numRegs;
    int ptxVersion;              /* major*10+minor (public doc) */
    int binaryVersion;
    int cacheModeCA;
    int maxDynamicSharedSizeBytes;
    int preferredShmemCarveout;
    int clusterDimMustBeSet;
    int requiredClusterWidth;
    int requiredClusterHeight;
    int requiredClusterDepth;
    int clusterSchedulingPolicyPreference;
    int nonPortableClusterSizeAllowed;
    int reserved[16];            /* "Reserved for future use" (public doc) —
                                  * NOT touched by this build (the official
                                  * leaves caller bytes — SA-0162 probe). */
};

OCRT_COMPAT_API cudaError_t cudaFuncGetAttributes(struct cudaFuncAttributes *attr, /* SA-0162: real struct type (ABI-identical to the gate's void*; public cuda_runtime_api.h:3971) */
                                                  const void *func); /* :3971 */
OCRT_COMPAT_API cudaError_t cudaFuncSetAttribute(const void *func,
                                                 int attr, /* enum cudaFuncAttribute */
                                                 int value); /* :4030 */
OCRT_COMPAT_API cudaError_t cudaKernelSetAttributeForDevice(cudaKernel_t kernel,
                                                            int attr, /* enum cudaFuncAttribute */
                                                            int value,
                                                            int device); /* :13566 */
OCRT_COMPAT_API cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        int *numBlocks, const void *func, int blockSize,
        size_t dynamicSMemSize); /* :4276 */
OCRT_COMPAT_API cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        int *numBlocks, const void *func, int blockSize,
        size_t dynamicSMemSize, unsigned int flags); /* :4352 */

/* -- driver entry point — PROMOTED to T1 real impl (see the T1 section
 * above): driver cuGetProcAddress pass-through, SA-0159 iter-2 (wall data
 * 2026-12-18: torch lazy init calls it). Symbol stays in the map. -- */

/* -- graph family (11) -- */
OCRT_COMPAT_API cudaError_t cudaGraphAddNode(cudaGraphNode_t *pGraphNode,
                                             cudaGraph_t graph,
                                             const cudaGraphNode_t *pDependencies,
                                             const void *dependencyData, /* const cudaGraphEdgeData* :12908 */
                                             size_t numDependencies,
                                             void *nodeParams); /* struct cudaGraphNodeParams* */
OCRT_COMPAT_API cudaError_t cudaGraphConditionalHandleCreate(
        cudaGraphConditionalHandle *pHandle_out, cudaGraph_t graph,
        unsigned int defaultLaunchValue, unsigned int flags); /* :13013 */
OCRT_COMPAT_API cudaError_t cudaGraphDestroy(cudaGraph_t graph); /* :12704 */
OCRT_COMPAT_API cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec); /* :12683 */
OCRT_COMPAT_API cudaError_t cudaGraphGetNodes(cudaGraph_t graph,
                                              cudaGraphNode_t *nodes,
                                              size_t *numNodes); /* :11295 */
OCRT_COMPAT_API cudaError_t cudaGraphInstantiateWithFlags(
        cudaGraphExec_t *pGraphExec, cudaGraph_t graph,
        unsigned long long flags); /* :11682 */
OCRT_COMPAT_API cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec,
                                            cudaStream_t stream); /* :12660 */
OCRT_COMPAT_API cudaError_t cudaGraphNodeGetDependencies(
        cudaGraphNode_t node, cudaGraphNode_t *pDependencies,
        void *edgeData, /* cudaGraphEdgeData* :11403 */
        size_t *pNumDependencies);
OCRT_COMPAT_API cudaError_t cudaGraphRetainUserObject(cudaGraph_t graph,
                                                      cudaUserObject_t object,
                                                      unsigned int count,
                                                      unsigned int flags); /* :12839 */
OCRT_COMPAT_API cudaError_t cudaUserObjectCreate(cudaUserObject_t *object_out,
                                                 void *ptr,
                                                 cudaHostFn_t destroy,
                                                 unsigned int initialRefcount,
                                                 unsigned int flags); /* :12759 */
OCRT_COMPAT_API cudaError_t cudaUserObjectRelease(cudaUserObject_t object,
                                                  unsigned int count); /* :12811 */

/* -- stream capture family (7) -- */
OCRT_COMPAT_API cudaError_t cudaStreamAddCallback(cudaStream_t stream,
                                                  cudaStreamCallback_t callback,
                                                  void *userData,
                                                  unsigned int flags); /* :2296 */
OCRT_COMPAT_API cudaError_t cudaStreamBeginCapture(cudaStream_t stream,
                                                   enum cudaStreamCaptureMode mode); /* :2468 */
OCRT_COMPAT_API cudaError_t cudaStreamBeginCaptureToGraph(
        cudaStream_t stream, cudaGraph_t graph,
        const cudaGraphNode_t *dependencies,
        const void *dependencyData, /* const cudaGraphEdgeData* :2509 */
        size_t numDependencies,
        enum cudaStreamCaptureMode mode);
OCRT_COMPAT_API cudaError_t cudaStreamEndCapture(cudaStream_t stream,
                                                 cudaGraph_t *pGraph); /* :2589 */
/* cudaStreamGetCaptureInfo — PROMOTED to T1 real impl (see the T1 section
 * above): driver cuStreamGetCaptureInfo_v3 pass-through, SA-0159 iter-2
 * (wall data 2026-12-18: torch lazy init calls it). Symbol stays in map. */
OCRT_COMPAT_API cudaError_t cudaStreamUpdateCaptureDependencies(
        cudaStream_t stream, cudaGraphNode_t *dependencies,
        const void *dependencyData, /* const cudaGraphEdgeData* :2724 */
        size_t numDependencies, unsigned int flags);
OCRT_COMPAT_API cudaError_t cudaThreadExchangeStreamCaptureMode(
        enum cudaStreamCaptureMode *mode); /* :2560 */

/* -- memory pool / async allocation family (9) -- */
OCRT_COMPAT_API cudaError_t cudaMallocAsync(void **devPtr, size_t size,
                                            cudaStream_t hStream); /* :7839 */
OCRT_COMPAT_API cudaError_t cudaFreeAsync(void *devPtr,
                                          cudaStream_t hStream); /* :7865 */
OCRT_COMPAT_API cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t memPool,
                                                    int attr, /* enum cudaMemPoolAttr */
                                                    void *value); /* :7982 */
OCRT_COMPAT_API cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t memPool,
                                                    int attr, /* enum cudaMemPoolAttr */
                                                    void *value); /* :7934 */
OCRT_COMPAT_API cudaError_t cudaMemPoolSetAccess(cudaMemPool_t memPool,
                                                 const void *descList, /* const struct cudaMemAccessDesc* :7997 */
                                                 size_t count);
OCRT_COMPAT_API cudaError_t cudaMemPoolTrimTo(cudaMemPool_t memPool,
                                              size_t minBytesToKeep); /* :7890 */
OCRT_COMPAT_API cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t *memPool,
                                                        int device); /* :1375 */
OCRT_COMPAT_API cudaError_t cudaDeviceGetGraphMemAttribute(int device,
                                                           int attr, /* enum cudaGraphMemAttributeType */
                                                           void *value); /* :11140 */
OCRT_COMPAT_API cudaError_t cudaDeviceSetGraphMemAttribute(int device,
                                                           int attr, /* enum cudaGraphMemAttributeType */
                                                           void *value); /* :11174 */

/* -- IPC family (5) -- */
OCRT_COMPAT_API cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t *handle,
                                                void *devPtr); /* :809 */
OCRT_COMPAT_API cudaError_t cudaIpcOpenMemHandle(void **devPtr,
                                                 cudaIpcMemHandle_t handle,
                                                 unsigned int flags); /* :876 (BY VALUE 64B) */
OCRT_COMPAT_API cudaError_t cudaIpcCloseMemHandle(void *devPtr); /* :915 */
OCRT_COMPAT_API cudaError_t cudaIpcGetEventHandle(cudaIpcEventHandle_t *handle,
                                                  cudaEvent_t event); /* :720 */
OCRT_COMPAT_API cudaError_t cudaIpcOpenEventHandle(cudaEvent_t *event,
                                                   cudaIpcEventHandle_t handle); /* :764 (BY VALUE 64B) */

/* -- peer family (2) -- */
OCRT_COMPAT_API cudaError_t cudaDeviceEnablePeerAccess(int peerDevice,
                                                       unsigned int flags); /* :8529 */
OCRT_COMPAT_API cudaError_t cudaMemcpyPeerAsync(void *dst, int dstDevice,
                                                const void *src, int srcDevice,
                                                size_t count,
                                                cudaStream_t stream); /* :6367 */

/* -- pitched async copy (1) -- */
OCRT_COMPAT_API cudaError_t cudaMemcpy2DAsync(void *dst, size_t dpitch,
                                              const void *src, size_t spitch,
                                              size_t width, size_t height,
                                              enum cudaMemcpyKind kind,
                                              cudaStream_t stream); /* :6561.
 * Not in the eager closure (libtorch_cuda_linalg-only reference); driver
 * primitive cuMemcpy2DAsync EXISTS on WSL (nm 2026-12-18) → promotion
 * candidate with probe in SA-0161. */

#ifdef __cplusplus
}
#endif
#endif /* OCRT_COMPAT_H */
