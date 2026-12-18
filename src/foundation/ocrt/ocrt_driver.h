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
 * Spike scope: memory family only. The production table grows per family
 * (streams / events / module / launch), see the design sketch in
 * docs/understanding/runtime/foundation.md (appendix A).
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

/* Public result codes used by this spike (values per public cuda.h). */
#define OCRT_CU_SUCCESS              0
#define OCRT_CU_ERROR_INVALID_VALUE  1
#define OCRT_CU_ERROR_OUT_OF_MEMORY  2
#define OCRT_CU_ERROR_NOT_INITIALIZED 3
#define OCRT_CU_ERROR_DEINITIALIZED  4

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
