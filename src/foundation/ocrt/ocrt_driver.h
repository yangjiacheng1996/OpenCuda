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
 * Spike scope: memory family (SA-0154) + streams/events family (SA-0155).
 * The production table grows per family (module / launch next), see the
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

/* Public result codes used by this spike (values per public cuda.h). */
#define OCRT_CU_SUCCESS              0
#define OCRT_CU_ERROR_INVALID_VALUE  1
#define OCRT_CU_ERROR_OUT_OF_MEMORY  2
#define OCRT_CU_ERROR_NOT_INITIALIZED 3
#define OCRT_CU_ERROR_DEINITIALIZED  4
#define OCRT_CU_ERROR_INVALID_HANDLE 400  /* SA-0155: bogus/destroyed handle */
#define OCRT_CU_ERROR_NOT_READY      600  /* SA-0155: cuStreamQuery/cuEventQuery */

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
