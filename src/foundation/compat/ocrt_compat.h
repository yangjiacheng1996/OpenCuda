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
 * Scope of this first compat family (memory only)
 * -----------------------------------------------
 *   cudaMalloc / cudaFree / cudaMemcpy / cudaMemcpyAsync /
 *   cudaMemset / cudaMemsetAsync / cudaMemGetInfo /
 *   cudaGetLastError / cudaPeekAtLastError
 *
 * Not yet exported (later compat families / SA-0158 planning):
 *   stream & event creation (cudaStreamCreate & co.), kernel launch
 *   (cudaLaunchKernel — OQ-15/OQ-16), pinned/managed memory
 *   (cudaMallocHost & co. — OQ-7), cudaGetErrorString/Name, device
 *   management, the rest of the runtime surface.
 *
 * Threading (OQ-12, see docs/understanding/compat/mem.md)
 * -------------------------------------------------------
 * The official runtime is per-thread: sticky last-error is per host thread
 * (public doc: "in the host thread"), and the current context is per-thread
 * state. This v1 compat library keeps the sticky error per-thread (TLS) but
 * is otherwise single-threaded: the ocrt core is not yet thread-safe
 * (OQ-3) and only the thread that triggered ocrtInit has the primary
 * context bound as current. The thread model for multi-threaded frameworks
 * is designed in docs/understanding/compat/mem.md §2.5; implementing it is
 * SA-0158+ work.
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

#ifdef __cplusplus
}
#endif
#endif /* OCRT_COMPAT_H */
