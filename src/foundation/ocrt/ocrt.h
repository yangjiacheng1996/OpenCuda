/*
 * ocrt.h — OpenCuda foundation runtime ("ocrt"): minimal independent
 *          memory + streams/events + module/launch service built purely
 *          on the NVIDIA driver API. (SA-0154 / T-foundation-rt-mem +
 *          SA-0155 / T-foundation-rt-stream + SA-0156 /
 *          T-foundation-rt-launch spikes)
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
 * sentinels the driver never produces. Stream/event codes such as
 * NOT_READY (600) and INVALID_HANDLE (400) pass through unmodified. */
typedef int ocrt_result;

#define OCRT_SUCCESS                   0
#define OCRT_ERROR_INVALID_VALUE       1
#define OCRT_ERROR_OUT_OF_MEMORY       2
#define OCRT_ERROR_NOT_INITIALIZED     3
#define OCRT_ERROR_DEINITIALIZED       4
#define OCRT_ERROR_INVALID_HANDLE      400  /* pass-through (driver value)  */
#define OCRT_ERROR_NOT_READY           600  /* pass-through (driver value)  */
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

/* ---- streams service (SA-0155) --------------------------------------
 * An ocrt_stream is an opaque handle wrapping a driver stream. Semantics
 * per the public driver spec (cuStreamCreate & co.):
 *   ocrtStreamCreate     — create a stream; flags: OCRT_STREAM_DEFAULT(0)
 *                          or OCRT_STREAM_NON_BLOCKING(1); unknown flag →
 *                          OCRT_ERROR_INVALID_VALUE (driver pass-through).
 *   ocrtStreamDestroy    — destroy a stream created by ocrtStreamCreate.
 *                          Using a destroyed stream is undefined behavior
 *                          (same contract as the official API).
 *   ocrtStreamSynchronize — block the host until all work queued on the
 *                          stream has completed.
 *   ocrtStreamQuery      — OCRT_SUCCESS if all stream work completed,
 *                          OCRT_ERROR_NOT_READY (600) otherwise.
 * A NULL ocrt_stream denotes the *legacy NULL stream* (driver semantics:
 * the NULL handle is the implicit synchronizing stream); passing it to
 * the *_Async / ocrtStream* entry points below is legal and means "legacy
 * stream", exactly as cuStream* treat CUstream 0.
 *
 * Spike scope: single-threaded (OQ-3 thread model is a production-layer
 * concern); no stream priorities, no capture, no interprocess sharing.
 */
typedef struct ocrt_stream_st *ocrt_stream;

#define OCRT_STREAM_DEFAULT       0u
#define OCRT_STREAM_NON_BLOCKING  1u

ocrt_result ocrtStreamCreate(ocrt_stream *stream, unsigned int flags);
ocrt_result ocrtStreamDestroy(ocrt_stream stream);
ocrt_result ocrtStreamSynchronize(ocrt_stream stream);
ocrt_result ocrtStreamQuery(ocrt_stream stream);

/* ---- events service (SA-0155) ---------------------------------------
 * An ocrt_event is an opaque handle wrapping a driver event. Semantics
 * per the public driver spec (cuEventCreate & co.):
 *   ocrtEventCreate     — flags: OCRT_EVENT_DEFAULT(0) (timing enabled),
 *                          OCRT_EVENT_BLOCKING_SYNC(1),
 *                          OCRT_EVENT_DISABLE_TIMING(2).
 *   ocrtEventRecord     — capture the current position of `stream` in the
 *                          event (stream may be NULL = legacy stream).
 *   ocrtEventSynchronize — block the host until the captured work has
 *                          completed.
 *   ocrtEventQuery      — OCRT_SUCCESS if captured work completed,
 *                          OCRT_ERROR_NOT_READY otherwise.
 *   ocrtEventElapsedTime — milliseconds between two *timing-enabled*
 *                          recorded events; both must be recorded and in
 *                          the same context (driver contract). Events
 *                          created with OCRT_EVENT_DISABLE_TIMING have no
 *                          timing data — the driver rejects elapsed-time
 *                          queries on them (observed, not pre-checked).
 */
typedef struct ocrt_event_st *ocrt_event;

#define OCRT_EVENT_DEFAULT         0u
#define OCRT_EVENT_BLOCKING_SYNC   1u
#define OCRT_EVENT_DISABLE_TIMING  2u

ocrt_result ocrtEventCreate(ocrt_event *event, unsigned int flags);
ocrt_result ocrtEventDestroy(ocrt_event event);
ocrt_result ocrtEventRecord(ocrt_event event, ocrt_stream stream);
ocrt_result ocrtEventSynchronize(ocrt_event event);
ocrt_result ocrtEventQuery(ocrt_event event);
ocrt_result ocrtEventElapsedTime(float *milliseconds, ocrt_event start,
                                  ocrt_event end);

/* ---- stream-ordered (asynchronous) memory (SA-0155) ------------------
 * Queue an operation on `stream` (NULL = legacy stream) and return without
 * waiting; completion is observed via ocrtStreamSynchronize /
 * ocrtStreamQuery / ocrtEvent*. Same ocrt_memcpy_kind directions as the
 * synchronous ocrtMemcpy. Pageable host buffers are accepted (the driver
 * stages them internally); true overlap with host work additionally
 * needs pinned memory — a later family (foundation doc OQ-7).
 */
ocrt_result ocrtMemcpyAsync(void *dst, const void *src, size_t bytes,
                            ocrt_memcpy_kind kind, ocrt_stream stream);
ocrt_result ocrtMemsetAsync(void *devPtr, unsigned char value, size_t bytes,
                            ocrt_stream stream);

/* ---- module / function service (SA-0156) ------------------------------
 * An ocrt_module wraps a kernel image loaded into the current (primary)
 * context; an ocrt_function is a kernel entry point inside a module.
 * Both are one-field wrappers, same design rationale as ocrt_stream /
 * ocrt_event (streams-events doc §2.1).
 * Semantics per the public driver spec (cuModuleLoad & co.):
 *   ocrtModuleLoad     — load a kernel image from a file. Accepted image
 *                        formats (driver contract): cubin, PTX text, or
 *                        fatbin (as produced by nvcc). The image must
 *                        contain code for the current device, or the
 *                        driver rejects the load (pass-through codes
 *                        observed: INVALID_IMAGE 200 / NO_BINARY_FOR_GPU
 *                        209 / FILE_NOT_FOUND 301). PTX images are JIT-
 *                        compiled by the driver for the current device.
 *   ocrtModuleLoadData — same, from a memory image (cubin bytes, or
 *                        NUL-terminated PTX text). The caller keeps
 *                        ownership of the buffer; it must stay valid and
 *                        unmodified for the duration of the call.
 *   ocrtModuleUnload   — unload a module. Functions obtained from it
 *                        become invalid (same UB contract as the driver:
 *                        use-after-unload is undefined).
 *   ocrtGetFunction    — look up a kernel by name (kernels compiled with
 *                        C linkage keep their plain names); missing name →
 *                        OCRT_ERROR_NOT_FOUND (500, driver pass-through).
 */
typedef struct ocrt_module_st *ocrt_module;
typedef struct ocrt_function_st *ocrt_function;

#define OCRT_ERROR_INVALID_IMAGE      200  /* pass-through (driver value) */
#define OCRT_ERROR_NOT_FOUND          500  /* pass-through (driver value) */

ocrt_result ocrtModuleLoad(ocrt_module *module, const char *fname);
ocrt_result ocrtModuleLoadData(ocrt_module *module, const void *image);
ocrt_result ocrtModuleUnload(ocrt_module module);
ocrt_result ocrtGetFunction(ocrt_function *function, ocrt_module module,
                            const char *name);

/* ---- kernel launch service (SA-0156) ----------------------------------
 * Queue a kernel on `stream` (NULL = legacy NULL stream) with the given
 * grid/block configuration and return WITHOUT waiting — launches are
 * asynchronous; completion is observed via ocrtStreamSynchronize /
 * ocrtStreamQuery / ocrtEvent*, exactly like the stream-ordered memory
 * ops above. Kernel arguments go either in
 *   kernel_params — array of pointers, one per kernel argument, each
 *                   pointing at the argument VALUE (host-side copies);
 * or
 *   extra         — CU_LAUNCH_PARAM_* terminated option list
 *                   (buffer-pointer form).
 * Exactly one of kernel_params / extra must be non-NULL; the driver
 * rejects the both-set case (public contract, passed through — not
 * pre-checked here). A zero grid/block dimension is likewise rejected by
 * the driver (observed: INVALID_VALUE), not pre-checked.
 */
ocrt_result ocrtLaunchKernel(ocrt_function function,
                             unsigned int grid_x, unsigned int grid_y,
                             unsigned int grid_z,
                             unsigned int block_x, unsigned int block_y,
                             unsigned int block_z,
                             unsigned int shared_mem_bytes,
                             ocrt_stream stream,
                             void **kernel_params, void **extra);

/* ---- stream wait (SA-0156; closes streams-events OQ-11) ---------------
 * Make all FUTURE work submitted to `stream` wait for all work captured
 * in `event` (device-side cross-stream dependency; frameworks lean on
 * this heavily). Per the public driver spec the event must have been
 * recorded first; a NULL event is rejected by the driver. `stream` may
 * be NULL (legacy stream). flags: OCRT_EVENT_WAIT_DEFAULT(0) for normal
 * use; other flag values pass through to the driver.
 */
#define OCRT_EVENT_WAIT_DEFAULT  0u

ocrt_result ocrtStreamWaitEvent(ocrt_stream stream, ocrt_event event,
                                unsigned int flags);

/* ---- SA-0157 additions: compat-layer support services -----------------
 * These exist so the compatibility layer (src/foundation/compat/) can
 * expose the official cudaMemcpy / cudaMemcpyAsync semantics faithfully.
 * Pure additions — no existing ocrt function changed behavior.
 *
 * ocrtMemcpyDefault / ocrtMemcpyAsyncDefault — copy whose direction is
 * INFERRED from the pointers (the official cudaMemcpyDefault semantics,
 * public doc: "direction of the transfer is inferred from the pointer
 * values"). Inference uses cuPointerGetAttribute(MEMORY_TYPE):
 *   src host    + dst device   → HtoD
 *   src device  + dst host     → DtoH
 *   src device  + dst device   → DtoD
 *   src host    + dst host     → host-side memcpy (HtoH semantics)
 * Anything else (array/unified memory, pointers the driver does not
 * recognize, or a driver query failure) → the driver's own code passes
 * through, or OCRT_ERROR_INVALID_VALUE when the pair is recognized but
 * not copyable by this service (v1 scope: linear UVA memory only).
 *
 * ocrtStreamBorrow / ocrtStreamRelease — bridge for FOREIGN stream
 * handles (e.g. a CUstream created by the official runtime; see
 * docs/understanding/compat/mem.md OQ-9: cudaStream_t and CUstream are
 * the same handle type). Borrow wraps a caller-owned driver handle in an
 * ocrt_stream WITHOUT taking ownership:
 *   - the wrapper must NOT be passed to ocrtStreamDestroy (that would
 *     destroy a handle this layer does not own — contract violation,
 *     undefined);
 *   - pair every successful Borrow with exactly one Release;
 *   - Release frees the wrapper only; the underlying driver handle is
 *     untouched (its owner destroys it).
 * stream == NULL still means the legacy NULL stream everywhere and needs
 * no borrowing.
 */
ocrt_result ocrtMemcpyDefault(void *dst, const void *src, size_t bytes);
ocrt_result ocrtMemcpyAsyncDefault(void *dst, const void *src, size_t bytes,
                                   ocrt_stream stream);
ocrt_result ocrtStreamBorrow(ocrt_stream *stream, void *driver_handle);
void ocrtStreamRelease(ocrt_stream stream);

/* SA-0158: the event-side twin of the stream bridge above — same
 * contract (wrap a caller-owned driver CUevent without ownership;
 * Release frees the wrapper only). Needed because the compat event
 * family hands out RAW driver handles (OQ-9 identity) and consumes
 * them (record/query/synchronize/elapsed) through wrappers. */
ocrt_result ocrtEventBorrow(ocrt_event *event, void *driver_handle);
void ocrtEventRelease(ocrt_event event);

/* ---- introspection --------------------------------------------------- */
ocrt_result ocrtDeviceName(char *buf, int bufLen);
const char *ocrtErrorString(ocrt_result r);
int ocrtDriverVersion(void); /* encoded like cuDriverGetVersion; <0 = unknown */

/* ---- SA-0158 additions: thread model + device/priority/host services --
 * Pure additions for the compat libcudart build (SA-0158); nothing above
 * changed behavior.
 *
 * THREADED CONTEXT BINDING (OQ-20, design in docs/understanding/compat/
 * mem.md §2.3): the current context is per-thread driver state and is NOT
 * inherited by new threads (observed: official runtime binds the primary
 * context lazily on each thread's first call). ocrtThreadEnsureCtx gives
 * a thread that context: if none is current, retain the primary context
 * of the ocrt device and make it current. Safe to call any number of
 * times from any thread once ocrtInit has succeeded (the driver's
 * per-thread current-context contract makes concurrent calls on
 * DIFFERENT threads independent; same-thread calls are idempotent).
 *
 * ocrtGetDevice / ocrtSetDevice — per-thread current-device queries and
 * switches, on the primary-context route (the same mechanism the official
 * runtime uses). ocrtSetDevice validates the ordinal through the driver
 * (invalid → the driver's CUDA_ERROR_INVALID_DEVICE 101, passed through)
 * then retains + makes current that device's primary context. v1 scope:
 * no release bookkeeping (the compat library lives for the process, like
 * the official runtime instance; repeated SetDevice calls may bump the
 * primary-context refcount — harmless, documented).
 *
 * ocrtDeviceCount / ocrtDeviceGetAttribute / ocrtDeviceSynchronize /
 * ocrtDeviceTotalMem / ocrtDeviceUuid / ocrtDeviceLuid /
 * ocrtDeviceCanAccessPeer — thin pass-throughs to the driver device
 * services (attribute numbering: runtime cudaDeviceAttr values coincide
 * with driver CU_device_attribute values for the codes this layer serves;
 * the differential probe checks field-by-field).
 *
 * RAW-HANDLE stream/event creation: per OQ-9 (mem.md §2.2) a runtime
 * cudaStream_t/cudaEvent_t IS a driver CUstream/CUevent — so the compat
 * layer hands the driver handle itself to callers (no wrapper, no
 * registry). The ocrtStreamCreateRaw* / ocrtEventCreateRaw services
 * create driver handles WITHOUT an ocrt wrapper; compat consumes them
 * afterwards through ocrtStreamBorrow (existing bridge).
 *
 * ocrtStreamGetPriority / ocrtEventRecordWithFlags — wrapper-based
 * counterparts of cuStreamGetPriority / cuEventRecordWithFlags.
 *
 * HOST (pinned) MEMORY: ocrtHostAlloc / ocrtHostFree / ocrtHostRegister /
 * ocrtHostUnregister over cuMemHostAlloc family. Flags pass through with
 * numerically identical runtime/driver values (ocrt_driver.h notes);
 * OQ-21 closed. */
ocrt_result ocrtThreadEnsureCtx(void);

ocrt_result ocrtGetDevice(int *ordinal);
ocrt_result ocrtSetDevice(int ordinal);
ocrt_result ocrtDeviceCount(int *count);
ocrt_result ocrtDeviceGetAttribute(int *value, int attr, int ordinal);
ocrt_result ocrtDeviceSynchronize(void);
ocrt_result ocrtDeviceTotalMem(size_t *bytes, int ordinal);
ocrt_result ocrtDeviceUuid(char uuid[16], int ordinal);
ocrt_result ocrtDeviceLuid(char *luid, unsigned int *nodeMask, int ordinal);
ocrt_result ocrtDeviceCanAccessPeer(int *canAccess, int ordinal, int peerOrdinal);

ocrt_result ocrtStreamCreateRaw(void **raw, unsigned int flags);
ocrt_result ocrtStreamCreateRawWithPriority(void **raw, unsigned int flags,
                                            int priority);
ocrt_result ocrtEventCreateRaw(void **raw, unsigned int flags);
ocrt_result ocrtStreamGetPriority(ocrt_stream stream, int *priority);
ocrt_result ocrtEventRecordWithFlags(ocrt_event event, ocrt_stream stream,
                                     unsigned int flags);
ocrt_result ocrtCtxGetStreamPriorityRange(int *leastPriority,
                                          int *greatestPriority);

ocrt_result ocrtHostAlloc(void **ptr, size_t bytes, unsigned int flags);
ocrt_result ocrtHostFree(void *ptr);
ocrt_result ocrtHostRegister(void *ptr, size_t bytes, unsigned int flags);
ocrt_result ocrtHostUnregister(void *ptr);

/* ---- SA-0159 addition: pointer attribute query -------------------------
 * Thin pass-through to the driver's cuPointerGetAttribute (bound in the
 * driver table since SA-0157). attr carries a CU_POINTER_ATTRIBUTE_* value
 * (public cuda.h enum, transcribed as plain int here — the driver table's
 * signature already takes int). The data type behind `data` follows the
 * driver's per-attribute contract (unsigned int for MEMORY_TYPE /
 * DEVICE_ORDINAL etc.), mirroring cuPointerGetAttribute. Pure addition —
 * nothing above changed behavior. */
ocrt_result ocrtPointerGetAttribute(int attr, void *data, void *ptr);

/* ---- SA-0159 additions: capture-info + driver entry point --------------
 * Pass-throughs for the two symbols torch's lazy CUDA init calls (wall
 * data, 2026-12-18). Both are honest driver pass-throughs — the driver
 * owns the semantics:
 *
 *   ocrtStreamGetCaptureInfo — driver cuStreamGetCaptureInfo_v3 (the
 *       _v3 export matches the runtime's 7-output shape; see
 *       ocrt_driver.h notes). stream == NULL means the legacy NULL
 *       stream (driver semantics). Output pointers pass through as-is
 *       (NULL-output tolerance is the driver's business; the runtime's
 *       __dv(0) defaults make NULL outputs legal for the official API —
 *       the x159 probe records this side's behavior).
 *
 *   ocrtDriverEntryPoint — driver cuGetProcAddress (the driver's own
 *       entry-point resolver; the runtime API cudaGetDriverEntryPoint-
 *       ByVersion documents \sa ::cuGetProcAddress). symbol/fn follow
 *       the driver contract (NULL symbol/fn pre-checked → INVALID_VALUE;
 *       unknown symbol → driver's own not-found shape, passed through).
 *
 * Pure additions — nothing above changed behavior. */
ocrt_result ocrtStreamGetCaptureInfo(void *stream, int *status,
                                     unsigned long long *id, void **graph,
                                     const void **deps, const void **edgeData,
                                     size_t *numDeps);
ocrt_result ocrtDriverEntryPoint(const char *symbol, void **fn,
                                 int cudaVersion, unsigned long long flags,
                                 int *status);

/* ---- SA-0162 additions: function attribute + occupancy ----------------
 * Pass-throughs for the func/attribute family promotion (the flash-
 * attention unblock; SA-0161 appendix A). `attr` carries a
 * CUfunction_attribute value — the runtime cudaFuncAttribute values 8..15
 * coincide with the driver's CU_FUNC_ATTRIBUTE_* 8..15 (public headers +
 * SA-0162 differential probe), so callers pass them through unchanged.
 *
 * NULL `function` passes through to the driver (the driver reports it per
 * its own contract — the ocrtLaunchKernel precedent); the wrapper only
 * guards its own dereference. NULL `pi`/`numBlocks` likewise pass through
 * (the driver's tolerance is its business — the runtime's __dv(0) default
 * semantics stay driver-owned). Pure additions — nothing above changed
 * behavior. */
ocrt_result ocrtFuncGetAttribute(int *pi, int attr, ocrt_function function);
ocrt_result ocrtFuncSetAttribute(ocrt_function function, int attr,
                                 int value);
ocrt_result ocrtOccupancyMaxActiveBlocksPerMultiprocessor(
        int *numBlocks, ocrt_function function, int blockSize,
        size_t dynamicSMemSize);
ocrt_result ocrtOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        int *numBlocks, ocrt_function function, int blockSize,
        size_t dynamicSMemSize, unsigned int flags);

#ifdef __cplusplus
}
#endif
#endif /* OCRT_H */
