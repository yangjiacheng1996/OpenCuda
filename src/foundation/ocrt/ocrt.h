/*
 * ocrt.h — OpenCuda foundation runtime ("ocrt"): minimal independent
 *          memory service built purely on the NVIDIA driver API.
 *          (SA-0154 / T-foundation-rt-mem spike)
 *
 * Design rules (AGENTS.md v2):
 *   - Own API names (ocrt*), internal design free; the compatibility layer
 *     that will expose official CUDA symbol names lives elsewhere and maps
 *     onto this.
 *   - No official userspace library (libcudart/cublas/cudnn) is linked or
 *     referenced. The only NVIDIA dependency is the driver (libcuda.so.1),
 *     loaded at runtime via dlopen (see ocrt_driver.h).
 *   - Behavior targets the *public* semantics of the corresponding runtime
 *     entry points (cudaMalloc & co.); the differential record lives in
 *     docs/understanding/runtime/foundation.md §3.
 *
 * Result codes: numerically 1:1 with the public driver CUresult values for
 * the codes exercised by this spike (the differential probe verifies where
 * they coincide with cudaError_t). Negative values are ocrt-internal
 * sentinels the driver never produces.
 */
#ifndef OCRT_H
#define OCRT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Result code type. Numerically 1:1 with the public driver CUresult values
 * for the codes exercised by this spike (the differential probe verifies
 * where they coincide with cudaError_t). Negative values are ocrt-internal
 * sentinels the driver never produces. */
typedef int ocrt_result;

#define OCRT_SUCCESS                   0
#define OCRT_ERROR_INVALID_VALUE       1
#define OCRT_ERROR_OUT_OF_MEMORY       2
#define OCRT_ERROR_NOT_INITIALIZED     3
#define OCRT_ERROR_DEINITIALIZED       4
#define OCRT_ERR_NO_DRIVER          (-1001) /* libcuda.so.1 not loadable */

/* Direction of an ocrtMemcpy. Values are an internal choice of this spike;
 * they intentionally do not claim equality with any official enum. */
typedef enum {
    OCRT_MEMCPY_HOST_TO_DEVICE   = 1,
    OCRT_MEMCPY_DEVICE_TO_HOST   = 2,
    OCRT_MEMCPY_DEVICE_TO_DEVICE = 3
} ocrt_memcpy_kind;

/* ---- lifecycle -------------------------------------------------------
 * ocrtInit: idempotent. Loads the driver (once), cuInit(0), selects device
 * 0, retains and makes current its *primary* context (the same context the
 * official runtime API uses — see foundation doc §2). Reference counted;
 * every ocrtInit must be matched by one ocrtShutdown.
 * ocrtShutdown: releases our primary-context reference. The driver stays
 * loaded across shutdown/init cycles.
 * Unlike the official runtime API, ocrt never auto-initializes: calling a
 * service before ocrtInit returns OCRT_ERROR_NOT_INITIALIZED (a deliberate
 * driver-API-style contract; the compat layer will add runtime-style
 * auto-init if differential behavior demands it — open question OQ-2).
 */
ocrt_result ocrtInit(void);
ocrt_result ocrtShutdown(void);

/* ---- memory service --------------------------------------------------
 * Semantics per public driver spec (cuMemAlloc_v2 & co.):
 *   ocrtMalloc  — linear device memory, suitably aligned, NOT cleared;
 *                 bytes == 0 → OCRT_ERROR_INVALID_VALUE (driver behavior,
 *                 passed through, not pre-checked).
 *   ocrtFree    — frees memory returned by ocrtMalloc.
 *   ocrtMemcpy  — synchronous copy in the given direction.
 *   ocrtMemset  — sets the first `bytes` bytes to `value` (byte semantics,
 *                 like cuMemsetD8_v2; note the official cudaMemset takes an
 *                 int and writes its low byte — see foundation doc §3 D6).
 *   ocrtMemGetInfo — free/total device memory bytes.
 */
ocrt_result ocrtMalloc(void **devPtr, size_t bytes);
ocrt_result ocrtFree(void *devPtr);
ocrt_result ocrtMemcpy(void *dst, const void *src, size_t bytes,
                       ocrt_memcpy_kind kind);
ocrt_result ocrtMemset(void *devPtr, unsigned char value, size_t bytes);
ocrt_result ocrtMemGetInfo(size_t *freeBytes, size_t *totalBytes);

/* ---- introspection --------------------------------------------------- */
ocrt_result ocrtDeviceName(char *buf, int bufLen);
const char *ocrtErrorString(ocrt_result r);
int ocrtDriverVersion(void); /* encoded like cuDriverGetVersion; <0 = unknown */

#ifdef __cplusplus
}
#endif
#endif /* OCRT_H */
