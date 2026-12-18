/*
 * ocrt_driver.h — OpenCuda independent foundation: minimal NVIDIA driver
 *                 API surface (SA-0154 / T-foundation-rt-mem spike).
 *
 * Clean-room note (AGENTS.md §2):
 *   Every declaration below is transcribed from NVIDIA's *public* driver API
 *   specification (public header cuda.h and the CUDA Driver API reference).
 *   We deliberately do NOT include cuda.h: the foundation must build with no
 *   CUDA toolkit installed and must not link any official userspace library.
 *   At runtime the one allowed NVIDIA dependency — the driver itself,
 *   libcuda.so.1 (public documented interface) — is loaded via dlopen/dlsym.
 *
 * Spike scope: memory family (SA-0154) + streams/events family (SA-0155)
 * + module/launch family (SA-0156).
 * The production table grows per family, see the
 * design sketch in docs/understanding/runtime/foundation.md (appendix A).
 */
#ifndef OCRT_DRIVER_H
#define OCRT_DRIVER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- public driver types (values per public spec, 64-bit host) ---- */
typedef int ocrt_curesult;                        /* CUresult            */
typedef int ocrt_cudevice;                        /* CUdevice            */
typedef struct ocrt_cucontext_st *ocrt_cucontext; /* CUcontext (opaque)  */
typedef unsigned long long ocrt_cudeviceptr;      /* CUdeviceptr (u64)   */
typedef struct ocrt_custream_st *ocrt_custream;   /* CUstream (opaque)   */
typedef struct ocrt_cuevent_st  *ocrt_cuevent;    /* CUevent  (opaque)   */
typedef struct ocrt_cumod_st    *ocrt_cumodule;   /* CUmodule  (opaque)  */
typedef struct ocrt_cufunc_st   *ocrt_cufunc;     /* CUfunction (opaque) */

/* Public result codes used by this spike (values per public cuda.h). */
#define OCRT_CU_SUCCESS              0
#define OCRT_CU_ERROR_INVALID_VALUE  1
#define OCRT_CU_ERROR_OUT_OF_MEMORY  2
#define OCRT_CU_ERROR_NOT_INITIALIZED 3
#define OCRT_CU_ERROR_DEINITIALIZED  4
#define OCRT_CU_ERROR_INVALID_HANDLE 400  /* SA-0155: bogus/destroyed handle */
#define OCRT_CU_ERROR_NOT_READY      600  /* SA-0155: cuStreamQuery/cuEventQuery */
/* SA-0156: module / launch pass-through codes (values per public cuda.h). */
#define OCRT_CU_ERROR_INVALID_IMAGE      200 /* bad module image            */
#define OCRT_CU_ERROR_INVALID_CONTEXT    201
#define OCRT_CU_ERROR_NO_BINARY_FOR_GPU  209 /* image lacks code for device */
#define OCRT_CU_ERROR_FILE_NOT_FOUND     301 /* cuModuleLoad: missing file  */
#define OCRT_CU_ERROR_NOT_FOUND          500 /* cuModuleGetFunction: no such kernel */

/* SA-0157: pointer-introspection constants for cudaMemcpyDefault direction
 * inference (values per public cuda.h: CUpointer_attribute 900-912,
 * CUmemorytype 1110-1115). */
#define OCRT_CU_POINTER_ATTRIBUTE_MEMORY_TYPE 2
#define OCRT_CU_MEMORYTYPE_HOST    1  /* 0x01 */
#define OCRT_CU_MEMORYTYPE_DEVICE  2  /* 0x02 */

/* ---- function pointer types (signatures per public cuda.h) ---- */
typedef ocrt_curesult (*ocrt_fn_cuInit)(unsigned int Flags);
typedef ocrt_curesult (*ocrt_fn_cuDriverGetVersion)(int *driverVersion);
typedef ocrt_curesult (*ocrt_fn_cuDeviceGetCount)(int *count);
typedef ocrt_curesult (*ocrt_fn_cuDeviceGetName)(char *name, int len, ocrt_cudevice dev);
typedef ocrt_curesult (*ocrt_fn_cuDeviceGet)(ocrt_cudevice *device, int ordinal);
typedef ocrt_curesult (*ocrt_fn_cuDeviceTotalMem_v2)(size_t *bytes, ocrt_cudevice dev);
typedef ocrt_curesult (*ocrt_fn_cuDevicePrimaryCtxRetain)(ocrt_cucontext *pctx, ocrt_cudevice dev);
typedef ocrt_curesult (*ocrt_fn_cuDevicePrimaryCtxRelease)(ocrt_cudevice dev);
typedef ocrt_curesult (*ocrt_fn_cuCtxSetCurrent)(ocrt_cucontext ctx);
typedef ocrt_curesult (*ocrt_fn_cuMemAlloc_v2)(ocrt_cudeviceptr *dptr, size_t bytesize);
typedef ocrt_curesult (*ocrt_fn_cuMemFree_v2)(ocrt_cudeviceptr dptr);
typedef ocrt_curesult (*ocrt_fn_cuMemcpyHtoD_v2)(ocrt_cudeviceptr dstDevice, const void *srcHost, size_t ByteCount);
typedef ocrt_curesult (*ocrt_fn_cuMemcpyDtoH_v2)(void *dstHost, ocrt_cudeviceptr srcDevice, size_t ByteCount);
typedef ocrt_curesult (*ocrt_fn_cuMemcpyDtoD_v2)(ocrt_cudeviceptr dstDevice, ocrt_cudeviceptr srcDevice, size_t ByteCount);
typedef ocrt_curesult (*ocrt_fn_cuMemsetD8_v2)(ocrt_cudeviceptr dstDevice, unsigned char uc, size_t N);
typedef ocrt_curesult (*ocrt_fn_cuMemGetInfo_v2)(size_t *free_, size_t *total);
typedef ocrt_curesult (*ocrt_fn_cuGetErrorString)(ocrt_curesult error, const char **str);

/* ---- streams / events / stream-ordered memory (SA-0155) ----
 * Signatures transcribed from public cuda.h (CUDA 13.0):
 *   cuStreamCreate            14949   (no _v2 exists — base name is current)
 *   cuStreamDestroy_v2        (base name cuStreamDestroy is an alias #define)
 *   cuStreamSynchronize       15795
 *   cuStreamQuery             15766
 *   cuEventCreate             15946
 *   cuEventRecord             15989
 *   cuEventDestroy_v2         (base name cuEventDestroy is an alias #define)
 *   cuEventSynchronize        16102
 *   cuEventQuery              16071
 *   cuEventElapsedTime_v2     16179 — CAUTION: the base-name symbol in the
 *       driver library is the *deprecated pointer-based* CUDA<2.0 signature
 *       (float*, CUevent*, CUevent*); the current float-based signature is
 *       ONLY under cuEventElapsedTime_v2. Bind _v2 explicitly (pitfall ⑥).
 *   cuMemcpyHtoDAsync_v2 / cuMemcpyDtoHAsync_v2 / cuMemcpyDtoDAsync_v2
 *       (public header aliases cuMemcpy*Async → _v2 via __CUDA_API_PTSZ)
 *   cuMemsetD8Async           11507 — no _v2 variant exists in CUDA 13
 *       (verified against `nm -D libcuda.so.1`: only base + _ptsz exported).
 */
typedef ocrt_curesult (*ocrt_fn_cuStreamCreate)(ocrt_custream *phStream, unsigned int Flags);
typedef ocrt_curesult (*ocrt_fn_cuStreamDestroy_v2)(ocrt_custream hStream);
typedef ocrt_curesult (*ocrt_fn_cuStreamSynchronize)(ocrt_custream hStream);
typedef ocrt_curesult (*ocrt_fn_cuStreamQuery)(ocrt_custream hStream);
typedef ocrt_curesult (*ocrt_fn_cuEventCreate)(ocrt_cuevent *phEvent, unsigned int Flags);
typedef ocrt_curesult (*ocrt_fn_cuEventRecord)(ocrt_cuevent hEvent, ocrt_custream hStream);
typedef ocrt_curesult (*ocrt_fn_cuEventDestroy_v2)(ocrt_cuevent hEvent);
typedef ocrt_curesult (*ocrt_fn_cuEventSynchronize)(ocrt_cuevent hEvent);
typedef ocrt_curesult (*ocrt_fn_cuEventQuery)(ocrt_cuevent hEvent);
typedef ocrt_curesult (*ocrt_fn_cuEventElapsedTime_v2)(float *pMilliseconds, ocrt_cuevent hStart, ocrt_cuevent hEnd);
typedef ocrt_curesult (*ocrt_fn_cuMemcpyHtoDAsync_v2)(ocrt_cudeviceptr dstDevice, const void *srcHost, size_t ByteCount, ocrt_custream hStream);
typedef ocrt_curesult (*ocrt_fn_cuMemcpyDtoHAsync_v2)(void *dstHost, ocrt_cudeviceptr srcDevice, size_t ByteCount, ocrt_custream hStream);
typedef ocrt_curesult (*ocrt_fn_cuMemcpyDtoDAsync_v2)(ocrt_cudeviceptr dstDevice, ocrt_cudeviceptr srcDevice, size_t ByteCount, ocrt_custream hStream);
typedef ocrt_curesult (*ocrt_fn_cuMemsetD8Async)(ocrt_cudeviceptr dstDevice, unsigned char uc, size_t N, ocrt_custream hStream);

/* ---- modules / launch / stream-wait (SA-0156) ----
 * Signatures transcribed from public cuda.h (CUDA 13.0):
 *   cuModuleLoad          7329 — file image: cubin | PTX text | fatbin
 *   cuModuleLoadData      7365 — memory image: cubin bytes | NUL-terminated PTX
 *   cuModuleUnload        7476
 *   cuModuleGetFunction   7532 — NO _v2 variant exists (nm -D verified:
 *       only the base name is exported); missing kernel name →
 *       CUDA_ERROR_NOT_FOUND (500) per public doc.
 *   cuLaunchKernel       17537 — base name is current (nm -D: base + _ptsz
 *       only; the public header aliases the base name via
 *       __CUDA_API_PTSZ). We bind the BASE name; the _ptsz variant belongs
 *       to per-thread-default-stream builds, out of scope (streams-events
 *       doc OQ-13). Both kernel_params and extra non-NULL → INVALID_VALUE
 *       (public doc; passed through, not pre-checked).
 *   cuStreamWaitEvent    15268 — base name current (nm -D: base + _ptsz);
 *       makes future work on hStream wait for the work captured in hEvent.
 */
typedef ocrt_curesult (*ocrt_fn_cuModuleLoad)(ocrt_cumodule *module, const char *fname);
typedef ocrt_curesult (*ocrt_fn_cuModuleLoadData)(ocrt_cumodule *module, const void *image);
typedef ocrt_curesult (*ocrt_fn_cuModuleUnload)(ocrt_cumodule hmod);
typedef ocrt_curesult (*ocrt_fn_cuModuleGetFunction)(ocrt_cufunc *hfunc, ocrt_cumodule hmod, const char *name);
typedef ocrt_curesult (*ocrt_fn_cuLaunchKernel)(ocrt_cufunc f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes, ocrt_custream hStream,
    void **kernelParams, void **extra);
typedef ocrt_curesult (*ocrt_fn_cuStreamWaitEvent)(ocrt_custream hStream, ocrt_cuevent hEvent, unsigned int Flags);

/* ---- pointer introspection (SA-0157) ----
 * cuPointerGetAttribute — base name is current (nm -D on CUDA 13: only the
 * base name is exported; no _v2). Signature per public cuda.h:14357.
 * Used by the compat layer's cudaMemcpyDefault direction inference
 * (ocrtMemcpyDefault / ocrtMemcpyAsyncDefault below). */
typedef ocrt_curesult (*ocrt_fn_cuPointerGetAttribute)(void *data,
    int attribute, ocrt_cudeviceptr ptr);

/* ---- SA-0158 additions: device / context / priority / host memory ----
 * Symbol-name discipline (pitfall ⑥): every name below was verified against
 * `nm -D /usr/lib/wsl/lib/libcuda.so.1` (CUDA 13, driver 617.x) AND the
 * public cuda.h declaration on 2026-12-18:
 *   cuCtxGetCurrent          base (cuda.h:6446)   — _v2 does not exist
 *   cuCtxGetDevice           base (cuda.h:6476)   — _v2 exists but is a
 *       DIFFERENT function (explicit-ctx variant), not a signature change;
 *       cudaGetDevice maps to the base (cuda.h doc: "corresponds to
 *       ::cudaGetDevice")
 *   cuCtxSynchronize         base (cuda.h:6621)   — same _v2 story
 *   cuStreamCreateWithPriority base (cuda.h:15002)
 *   cuStreamGetPriority      base (cuda.h:15034; _ptsz exists, unbound)
 *   cuCtxGetStreamPriorityRange base (cuda.h:6968)
 *   cuDeviceGetAttribute     base (cuda.h:5498)
 *   cuMemHostAlloc           base (cuda.h:8906)
 *   cuMemFreeHost            base (cuda.h:8823)
 *   cuMemHostRegister        public cuda.h:146 aliases it to _v2 → bind
 *       cuMemHostRegister_v2 EXPLICITLY (nm: both exported)
 *   cuMemHostUnregister      base (cuda.h:9567)
 *   cuEventRecordWithFlags   base (cuda.h:16039; _ptsz exists, unbound)
 *   cuDeviceGetUuid          public cuda.h:153 aliases it to _v2 → bind
 *       cuDeviceGetUuid_v2 (signature (CUuuid*, CUdevice); CUuuid =
 *       char bytes[16], cuda.h:317)
 *   cuDeviceGetLuid          base (cuda.h:5407)
 *   cuDeviceCanAccessPeer    base (nm verified)
 */
typedef ocrt_curesult (*ocrt_fn_cuCtxGetCurrent)(ocrt_cucontext *pctx);
typedef ocrt_curesult (*ocrt_fn_cuCtxGetDevice)(ocrt_cudevice *device);
typedef ocrt_curesult (*ocrt_fn_cuCtxSynchronize)(void);
typedef ocrt_curesult (*ocrt_fn_cuStreamCreateWithPriority)(ocrt_custream *phStream, unsigned int Flags, int priority);
typedef ocrt_curesult (*ocrt_fn_cuStreamGetPriority)(ocrt_custream hStream, int *priority);
typedef ocrt_curesult (*ocrt_fn_cuCtxGetStreamPriorityRange)(int *leastPriority, int *greatestPriority);
typedef ocrt_curesult (*ocrt_fn_cuDeviceGetAttribute)(int *pi, int attrib, ocrt_cudevice dev);
typedef ocrt_curesult (*ocrt_fn_cuMemHostAlloc)(void **pp, size_t bytesize, unsigned int Flags);
typedef ocrt_curesult (*ocrt_fn_cuMemFreeHost)(void *p);
typedef ocrt_curesult (*ocrt_fn_cuMemHostRegister_v2)(void *p, size_t bytesize, unsigned int Flags);
typedef ocrt_curesult (*ocrt_fn_cuMemHostUnregister)(void *p);
typedef ocrt_curesult (*ocrt_fn_cuEventRecordWithFlags)(ocrt_cuevent hEvent, ocrt_custream hStream, unsigned int Flags);
typedef ocrt_curesult (*ocrt_fn_cuDeviceGetUuid_v2)(char *uuid, ocrt_cudevice dev);
typedef ocrt_curesult (*ocrt_fn_cuDeviceGetLuid)(char *luid, unsigned int *deviceNodeMask, ocrt_cudevice dev);
typedef ocrt_curesult (*ocrt_fn_cuDeviceCanAccessPeer)(int *pCanAccessPeer, ocrt_cudevice dev, ocrt_cudevice peerDev);

/* ---- SA-0159 additions: capture-info + driver entry point ------------
 * Symbol-name discipline (pitfall ⑥), nm -D on /usr/lib/wsl/lib/libcuda.so.1
 * + public cuda.h double-checked 2026-12-18:
 *   cuStreamGetCaptureInfo_v3  cuda.h:25789 (nm: base/_v2/_v3 all exported;
 *       the RUNTIME's 7-output cudaStreamGetCaptureInfo (cuda_runtime_api.h:
 *       2686-2689) matches the _v3 parameter shape exactly — CUgraph-star /
 *       CUgraphNode-double-star are the same pointer types as the runtime
 *       typedefs
 *       (driver_types.h:3023/3028), CUstreamCaptureStatus values coincide
 *       with cudaStreamCaptureStatus (cuda.h:2380-2385 vs SA-0158 enum),
 *       cuuint64_t == unsigned long long ABI) → bind _v3 explicitly.
 *   cuGetProcAddress            BIND _v2 (nm: base + _v2 both exported;
 *       the BASE name is the older 4-arg lineage without the status
 *       out-param — cuda.h:25830; _v2 is the current 5-arg form —
 *       cuda.h:25833 wrapper. Caught by x159 probe X9, 2026-12-18:
 *       binding base left driverStatus untouched.) The driver's own
 *       entry-point resolver (runtime doc \sa link, cuda_runtime_api.h:
 *       13176). Status enum values coincide with
 *       cudaDriverEntryPointQueryResult (cuda.h:2419-2423 vs
 *       driver_types.h:3668-3676: 0/1/2). */
typedef ocrt_curesult (*ocrt_fn_cuStreamGetCaptureInfo_v3)(
        ocrt_custream hStream, int *captureStatus_out,
        unsigned long long *id_out, void **graph_out,
        const void **dependencies_out, const void **edgeData_out,
        size_t *numDependencies_out);
typedef ocrt_curesult (*ocrt_fn_cuGetProcAddress)(
        const char *symbol, void **pfn, int cudaVersion,
        unsigned long long flags, int *symbolStatus);

/* ---- SA-0162 additions: function attribute + occupancy ---------------
 * (func/attribute family promotion — the flash-attention unblock; SA-0161
 * appendix A / taskbook SA-0162 §一.1)
 * Symbol-name discipline (pitfall ⑥), nm -D on /usr/lib/wsl/lib/libcuda.so.1
 * (CUDA 13, driver 617.x) + public cuda.h double-checked 2026-12-18
 * (sa0162_forensic_funcattr.sh F1/F3/F4):
 *   cuFuncGetAttribute    base (cuda.h:17190) — no _v2 export
 *   cuFuncSetAttribute    base (cuda.h:17257) — no _v2 export
 *   cuOccupancyMaxActiveBlocksPerMultiprocessor          base (cuda.h:21626)
 *   cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags base (cuda.h:21673;
 *       flags = unsigned int — SAME width as the runtime's parameter, so
 *       the compat layer passes flags through unchanged)
 * `attrib` carries a CUfunction_attribute value (public cuda.h enum). The
 * runtime cudaFuncAttribute values 8..15 coincide with the driver's
 * CU_FUNC_ATTRIBUTE_* 8..15 (driver_types.h:1787+ vs cuda.h enum — both
 * read 2026-12-18), so callers pass them through unchanged. */
typedef ocrt_curesult (*ocrt_fn_cuFuncGetAttribute)(int *pi, int attrib,
                                                    ocrt_cufunc hfunc);
typedef ocrt_curesult (*ocrt_fn_cuFuncSetAttribute)(ocrt_cufunc hfunc,
                                                    int attrib, int value);
typedef ocrt_curesult (*ocrt_fn_cuOccupancyMaxActiveBlocksPerMultiprocessor)(
        int *numBlocks, ocrt_cufunc func, int blockSize,
        size_t dynamicSMemSize);
typedef ocrt_curesult (*ocrt_fn_cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags)(
        int *numBlocks, ocrt_cufunc func, int blockSize,
        size_t dynamicSMemSize, unsigned int flags);

/* Host-memory allocation flags — values per public cuda.h:3247-3262
 * (CU_MEMHOSTALLOC_*). They numerically coincide with the runtime
 * cudaHostAlloc* flags (driver_types.h:87-90: Portable 0x01, Mapped 0x02,
 * WriteCombined 0x04) — the compat layer therefore passes flags through
 * unchanged (verified per-flag by the SA-0158 differential probe). */
#define OCRT_CU_MEMHOSTALLOC_PORTABLE       0x01
#define OCRT_CU_MEMHOSTALLOC_DEVICEMAP      0x02
#define OCRT_CU_MEMHOSTALLOC_WRITECOMBINED  0x04
/* cuMemHostRegister flags — cuda.h:3268-3301 (PORTABLE 0x01, DEVICEMAP
 * 0x02, IOMEMORY 0x04, READ_ONLY 0x08); runtime cudaHostRegister* flags
 * (driver_types.h:92-96) carry the same values — pass-through again. */
#define OCRT_CU_MEMHOSTREGISTER_IOMEMORY    0x04
#define OCRT_CU_MEMHOSTREGISTER_READ_ONLY   0x08

/* ---- resolved driver function table ---- */
typedef struct ocrt_driver_api {
    ocrt_fn_cuInit                     cuInit;
    ocrt_fn_cuDriverGetVersion         cuDriverGetVersion;
    ocrt_fn_cuDeviceGetCount           cuDeviceGetCount;
    ocrt_fn_cuDeviceGetName            cuDeviceGetName;
    ocrt_fn_cuDeviceGet                cuDeviceGet;
    ocrt_fn_cuDeviceTotalMem_v2        cuDeviceTotalMem_v2;
    ocrt_fn_cuDevicePrimaryCtxRetain   cuDevicePrimaryCtxRetain;
    ocrt_fn_cuDevicePrimaryCtxRelease  cuDevicePrimaryCtxRelease; /* dlsym: ..._v2 */
    ocrt_fn_cuCtxSetCurrent            cuCtxSetCurrent;
    ocrt_fn_cuMemAlloc_v2              cuMemAlloc_v2;
    ocrt_fn_cuMemFree_v2               cuMemFree_v2;
    ocrt_fn_cuMemcpyHtoD_v2            cuMemcpyHtoD_v2;
    ocrt_fn_cuMemcpyDtoH_v2            cuMemcpyDtoH_v2;
    ocrt_fn_cuMemcpyDtoD_v2            cuMemcpyDtoD_v2;
    ocrt_fn_cuMemsetD8_v2              cuMemsetD8_v2;
    ocrt_fn_cuMemGetInfo_v2            cuMemGetInfo_v2;
    ocrt_fn_cuGetErrorString           cuGetErrorString;
    /* SA-0155: streams / events / stream-ordered memory */
    ocrt_fn_cuStreamCreate             cuStreamCreate;
    ocrt_fn_cuStreamDestroy_v2         cuStreamDestroy_v2;
    ocrt_fn_cuStreamSynchronize        cuStreamSynchronize;
    ocrt_fn_cuStreamQuery              cuStreamQuery;
    ocrt_fn_cuEventCreate              cuEventCreate;
    ocrt_fn_cuEventRecord              cuEventRecord;
    ocrt_fn_cuEventDestroy_v2          cuEventDestroy_v2;
    ocrt_fn_cuEventSynchronize         cuEventSynchronize;
    ocrt_fn_cuEventQuery               cuEventQuery;
    ocrt_fn_cuEventElapsedTime_v2      cuEventElapsedTime_v2; /* bind _v2, NOT base name */
    ocrt_fn_cuMemcpyHtoDAsync_v2       cuMemcpyHtoDAsync_v2;
    ocrt_fn_cuMemcpyDtoHAsync_v2       cuMemcpyDtoHAsync_v2;
    ocrt_fn_cuMemcpyDtoDAsync_v2       cuMemcpyDtoDAsync_v2;
    ocrt_fn_cuMemsetD8Async            cuMemsetD8Async; /* no _v2 variant exists */
    /* SA-0156: modules / launch / stream-wait — all six bind by BASE name
     * (nm -D on CUDA 13: no _v2 exports exist for any of them;
     * cuLaunchKernel / cuStreamWaitEvent also export _ptsz variants which
     * we deliberately leave unbound — PTDS out of scope). */
    ocrt_fn_cuModuleLoad               cuModuleLoad;
    ocrt_fn_cuModuleLoadData           cuModuleLoadData;
    ocrt_fn_cuModuleUnload             cuModuleUnload;
    ocrt_fn_cuModuleGetFunction        cuModuleGetFunction; /* no _v2 exists */
    ocrt_fn_cuLaunchKernel             cuLaunchKernel;
    ocrt_fn_cuStreamWaitEvent          cuStreamWaitEvent;
    /* SA-0157: pointer introspection (cudaMemcpyDefault inference) —
     * base name is current (nm -D verified, no _v2 export). */
    ocrt_fn_cuPointerGetAttribute      cuPointerGetAttribute;
    /* SA-0158: device / context / priority / host-memory services.
     * cuMemHostRegister + cuDeviceGetUuid bind the _v2 symbols (public
     * cuda.h aliases point there); everything else binds the base name
     * (nm -D + cuda.h double-checked, see ocrt_driver.h notes). */
    ocrt_fn_cuCtxGetCurrent            cuCtxGetCurrent;
    ocrt_fn_cuCtxGetDevice             cuCtxGetDevice;
    ocrt_fn_cuCtxSynchronize           cuCtxSynchronize;
    ocrt_fn_cuStreamCreateWithPriority cuStreamCreateWithPriority;
    ocrt_fn_cuStreamGetPriority        cuStreamGetPriority;
    ocrt_fn_cuCtxGetStreamPriorityRange cuCtxGetStreamPriorityRange;
    ocrt_fn_cuDeviceGetAttribute       cuDeviceGetAttribute;
    ocrt_fn_cuMemHostAlloc             cuMemHostAlloc;
    ocrt_fn_cuMemFreeHost              cuMemFreeHost;
    ocrt_fn_cuMemHostRegister_v2       cuMemHostRegister;   /* dlsym: ..._v2 */
    ocrt_fn_cuMemHostUnregister        cuMemHostUnregister;
    ocrt_fn_cuEventRecordWithFlags     cuEventRecordWithFlags;
    ocrt_fn_cuDeviceGetUuid_v2         cuDeviceGetUuid;     /* dlsym: ..._v2 */
    ocrt_fn_cuDeviceGetLuid            cuDeviceGetLuid;
    ocrt_fn_cuDeviceCanAccessPeer      cuDeviceCanAccessPeer;
    /* SA-0159: capture-info (_v3 = the runtime's 7-output shape) + the
     * driver's entry-point resolver (see typedef notes above). */
    ocrt_fn_cuStreamGetCaptureInfo_v3  cuStreamGetCaptureInfo_v3;
    ocrt_fn_cuGetProcAddress            cuGetProcAddress;
    /* SA-0162: func attribute + occupancy — all four bind by BASE name
     * (nm -D verified 2026-12-18: no _v2 exports exist for any of them;
     * cuda.h double-check: 17190 / 17257 / 21626 / 21673). */
    ocrt_fn_cuFuncGetAttribute               cuFuncGetAttribute;
    ocrt_fn_cuFuncSetAttribute               cuFuncSetAttribute;
    ocrt_fn_cuOccupancyMaxActiveBlocksPerMultiprocessor cuOccupancyMaxActiveBlocksPerMultiprocessor;
    ocrt_fn_cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags;
} ocrt_driver_api;

/*
 * Load the NVIDIA driver and resolve the table above.
 *
 * so_path: explicit .so path, or NULL to try the default search path and
 *          well-known fallbacks (WSL: /usr/lib/wsl/lib/libcuda.so.1).
 * Returns 0 on success. On failure returns -1 and writes a diagnostic
 * (including the first missing symbol name) into err_buf.
 */
int ocrt_driver_load(ocrt_driver_api *api, const char *so_path,
                     char *err_buf, size_t err_buf_len);

#ifdef __cplusplus
}
#endif
#endif /* OCRT_DRIVER_H */
