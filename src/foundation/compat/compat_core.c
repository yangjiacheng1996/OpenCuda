/*
 * compat_core.c — OpenCuda independent foundation: CUDA runtime
 *                 compatibility layer, shared core implementation
 *                 (SA-0158 / T-foundation-compat-cudart-build).
 *
 * Contains (moved VERBATIM from SA-0157's compat_mem.c where marked, new
 * code marked SA-0158):
 *   1. sticky last-error TLS slot (SA-0157 semantics: public doc
 *      "in the host thread", per library instance);
 *   2. value-based CUresult/ocrt → cudaError mapping table (SA-0157
 *      OQ-4 first batch; provenance tags kept per row);
 *   3. thread-safe lazy init (SA-0158, OQ-20): mutex + atomic flag, and
 *      per-thread current-context binding via ocrtThreadEnsureCtx
 *      (mem.md §2.3 design; official axes 12b/12c).
 *
 * Layering: no driver calls, no dynamic-loader calls here — everything
 * goes through ocrt (src/foundation/ocrt/). No official headers.
 */
#include "ocrt.h"
#include "ocrt_compat.h"
#include "compat_internal.h"

#include <stdatomic.h>
#include <pthread.h>

/* ------------------------------------------------------------------ */
/* sticky last-error (per host thread — public doc semantics, SA-0157) */
/* ------------------------------------------------------------------ */

static _Thread_local int g_last_error = 0; /* cudaError_t storage */

/* ------------------------------------------------------------------ */
/* error mapping: driver/ocrt codes → cudaError values                 */
/* (SA-0157 table — moved verbatim; provenance tags as in mem.md §2.7) */
/* ------------------------------------------------------------------ */

cudaError_t compat_map_error(int r)
{
    switch (r) {
    case 0:   return 0;   /* [D] CUDA_SUCCESS            → cudaSuccess          */
    case 1:   return 1;   /* [D] INVALID_VALUE           → InvalidValue         */
    case 2:   return 2;   /* [D] OUT_OF_MEMORY           → MemoryAllocation     */
                          /*     NAME DIVERGENCE (driver "out of memory" vs     */
                          /*     runtime "memory allocation")                   */
    case 3:   return 3;   /* [D] NOT_INITIALIZED         → InitializationError  */
                          /*     NAME DIVERGENCE                                  */
    case 4:   return 4;   /* [H] DEINITIALIZED           → CudartUnloading      */
                          /*     NAME DIVERGENCE (very different names!)         */
    case 100: return 100; /* [H] NO_DEVICE                → NoDevice            */
    case 101: return 101; /* [H] INVALID_DEVICE           → InvalidDevice       */
                          /*     (SA-0158: cudaSetDevice(invalid) route — the */
                          /*      probe differentially verifies the code;   */
                          /*      cuda.h:2597/2604 both enums agree)       */
    case 200: return 200; /* [D] INVALID_IMAGE           → InvalidKernelImage   */
                          /*     NAME DIVERGENCE (SA-0156 §2.5)                  */
    case 201: return 201; /* [H] INVALID_CONTEXT         → DeviceUninitialized  */
                          /*     NAME DIVERGENCE                                  */
    case 209: return 209; /* [H] NO_BINARY_FOR_GPU       → NoKernelImageForDevice */
                          /*     NAME DIVERGENCE                                  */
    case 218: return 218; /* [H] INVALID_PTX             → InvalidPtx           */
    case 300: return 300; /* [H] INVALID_SOURCE          → InvalidSource        */
    case 301: return 301; /* [H] FILE_NOT_FOUND          → FileNotFound         */
    case 302: return 302; /* [H] SHARED_OBJECT_SYMBOL_NOT_FOUND
                                              → SharedObjectSymbolNotFound      */
    case 303: return 303; /* [H] SHARED_OBJECT_INIT_FAILED
                                              → SharedObjectInitFailed          */
    case 304: return 304; /* [H] OPERATING_SYSTEM        → OperatingSystem      */
    case 400: return 400; /* [D] INVALID_HANDLE          → InvalidResourceHandle */
                          /*     NAME DIVERGENCE (SA-0156 §2.5: the runtime     */
                          /*     enum has no "InvalidHandle" name at all)       */
    case 401: return 401; /* [H] ILLEGAL_STATE           → IllegalState         */
    case 500: return 500; /* [D] NOT_FOUND               → SymbolNotFound       */
                          /*     NAME DIVERGENCE (SA-0156 §2.5)                  */
    case 600: return 600; /* [D] NOT_READY               → NotReady             */
    case 700: return 700; /* [H] ILLEGAL_ADDRESS         → IllegalAddress       */
    case 701: return 701; /* [H] LAUNCH_OUT_OF_RESOURCES → LaunchOutOfResources */
    case 702: return 702; /* [H] LAUNCH_TIMEOUT          → LaunchTimeout        */
    case 712: return 712; /* [D] HOST_MEMORY_ALREADY_REGISTERED
                                              → HostMemoryAlreadyRegistered      */
                          /*     (SA-0158 E-P3: cudaHostRegister double-register */
                          /*      differential — the first miss here produced 999 */
                          /*      via the default arm; observe-first lesson)      */
    case 713: return 713; /* [D] HOST_MEMORY_NOT_REGISTERED
                                              → HostMemoryNotRegistered          */
                          /*     (SA-0158 E-P3: unregister of a range the other  */
                          /*      side already unregistered)                      */
    case 719: return 719; /* [H] LAUNCH_FAILED           → LaunchFailure        */
                          /*     NAME DIVERGENCE (Failed vs Failure)             */
    case 800: return 800; /* [H] NOT_PERMITTED           → NotPermitted         */
    case 801: return 801; /* [H] NOT_SUPPORTED           → NotSupported         */
                          /*     (SA-0158: pinned/register paths can produce it */
                          /*      on devices without the capability)            */
    case 999: return 999; /* [H] UNKNOWN                 → Unknown              */
    default:
        /* Unrecognized driver code, or an ocrt-internal sentinel the
         * driver never produces (e.g. OCRT_ERR_NO_DRIVER = -1001 when
         * libcuda.so.1 is not loadable). v1 collapses both to
         * cudaErrorUnknown; the NO_DRIVER case deserves a dedicated
         * mapping once a no-driver environment can be tested (the
         * official runtime's behavior there is unobservable on this
         * machine — do not guess). */
        return 999;
    }
}

/* Record a non-success result into the per-thread sticky slot. */
void compat_record(cudaError_t e)
{
    g_last_error = e;
}

/* ------------------------------------------------------------------ */
/* lifecycle / error state (SA-0157 semantics, moved here with the     */
/* sticky slot — implementations unchanged)                            */
/* ------------------------------------------------------------------ */

OCRT_COMPAT_API cudaError_t cudaGetLastError(void)
{
    int e = g_last_error;
    g_last_error = 0; /* resets (public doc: cuda_runtime_api.h:1105) */
    return (cudaError_t)e;
}

OCRT_COMPAT_API cudaError_t cudaPeekAtLastError(void)
{
    return (cudaError_t)g_last_error; /* no reset (cuda_runtime_api.h:1167) */
}

/* ------------------------------------------------------------------ */
/* lazy auto-init + per-thread context binding (SA-0158, OQ-20)        */
/*                                                                     */
/* SA-0157 v1 contract (kept): ocrtInit is called at most once, never  */
/* shut down (the compat library lives for the process, like the       */
/* official runtime instance); a failed init is NOT marked done — the  */
/* next entry point retries.                                           */
/*                                                                     */
/* SA-0158 landing (mem.md §2.3):                                     */
/*   - the once-flag is atomic with a mutex around the init itself     */
/*     (concurrent first calls are safe — PyTorch inits from worker    */
/*     threads);                                                       */
/*   - EVERY entering thread binds its current context through         */
/*     ocrtThreadEnsureCtx (lazy primary-ctx bind, official axis 12c:  */
/*     a fresh thread's first runtime call implicitly gets the         */
/*     primary context; without this, worker threads would hit driver  */
/*     "no current context" errors — mem.md §2.3 item 4).              */
/* ------------------------------------------------------------------ */

static atomic_int g_ocrt_init_done = 0;
static pthread_mutex_t g_init_lock = PTHREAD_MUTEX_INITIALIZER;

cudaError_t compat_ensure(void)
{
    ocrt_result r;

    /* Fast path: initialized AND this thread already bound (the bind is
     * per-thread state — a plain per-thread flag avoids a driver call on
     * every entry; the driver call itself is cheap but this keeps the
     * hot path driver-free). */
    static _Thread_local int thread_ctx_bound = 0;

    if (atomic_load_explicit(&g_ocrt_init_done, memory_order_acquire) &&
        thread_ctx_bound) {
        return 0;
    }

    if (!atomic_load_explicit(&g_ocrt_init_done, memory_order_acquire)) {
        pthread_mutex_lock(&g_init_lock);
        if (!atomic_load_explicit(&g_ocrt_init_done, memory_order_relaxed)) {
            r = ocrtInit();
            if (r == OCRT_SUCCESS) {
                atomic_store_explicit(&g_ocrt_init_done, 1,
                                      memory_order_release);
            } else {
                /* init failed: do NOT mark done — the next entry point
                 * retries (SA-0157 contract: a transient failure need not
                 * be permanent; official retry behavior untested — not
                 * guessed at). */
                pthread_mutex_unlock(&g_init_lock);
                return compat_map_error(r);
            }
        }
        pthread_mutex_unlock(&g_init_lock);
    }

    /* First successful entry on THIS thread: bind its current context
     * (lazy primary-ctx bind, mem.md §2.3 item 1 / axis 12c). */
    if (!thread_ctx_bound) {
        r = ocrtThreadEnsureCtx();
        if (r != OCRT_SUCCESS) return compat_map_error(r);
        thread_ctx_bound = 1;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* error-name / error-string tables (SA-0158, OQ-22)                   */
/*                                                                     */
/* Transcribed from the PUBLIC enum cudaError (driver_types.h, enum   */
/* body 199-1124). Observed black-box (SA-0158 E-X1, code-by-code):   */
/*   - cudaGetErrorName  → the enumerator's own name;                 */
/*   - cudaGetErrorString → a separate human-readable description     */
/*     (NOT the name — first implementation guessed "same string" and */
/*     the probe caught 134/134 mismatches; observe-first lesson);    */
/*   - non-enumerator code → "unrecognized error code" for both.      */
/* ------------------------------------------------------------------ */

#define COMPAT_ERR_ENTRY(v, name) { (v), name }

static const struct { int value; const char *name; } kErrorNames[] = {
    COMPAT_ERR_ENTRY(0,    "cudaSuccess"),
    COMPAT_ERR_ENTRY(1,    "cudaErrorInvalidValue"),
    COMPAT_ERR_ENTRY(2,    "cudaErrorMemoryAllocation"),
    COMPAT_ERR_ENTRY(3,    "cudaErrorInitializationError"),
    COMPAT_ERR_ENTRY(4,    "cudaErrorCudartUnloading"),
    COMPAT_ERR_ENTRY(5,    "cudaErrorProfilerDisabled"),
    COMPAT_ERR_ENTRY(6,    "cudaErrorProfilerNotInitialized"),
    COMPAT_ERR_ENTRY(7,    "cudaErrorProfilerAlreadyStarted"),
    COMPAT_ERR_ENTRY(8,    "cudaErrorProfilerAlreadyStopped"),
    COMPAT_ERR_ENTRY(9,    "cudaErrorInvalidConfiguration"),
    COMPAT_ERR_ENTRY(12,   "cudaErrorInvalidPitchValue"),
    COMPAT_ERR_ENTRY(13,   "cudaErrorInvalidSymbol"),
    COMPAT_ERR_ENTRY(16,   "cudaErrorInvalidHostPointer"),
    COMPAT_ERR_ENTRY(17,   "cudaErrorInvalidDevicePointer"),
    COMPAT_ERR_ENTRY(18,   "cudaErrorInvalidTexture"),
    COMPAT_ERR_ENTRY(19,   "cudaErrorInvalidTextureBinding"),
    COMPAT_ERR_ENTRY(20,   "cudaErrorInvalidChannelDescriptor"),
    COMPAT_ERR_ENTRY(21,   "cudaErrorInvalidMemcpyDirection"),
    COMPAT_ERR_ENTRY(22,   "cudaErrorAddressOfConstant"),
    COMPAT_ERR_ENTRY(23,   "cudaErrorTextureFetchFailed"),
    COMPAT_ERR_ENTRY(24,   "cudaErrorTextureNotBound"),
    COMPAT_ERR_ENTRY(25,   "cudaErrorSynchronizationError"),
    COMPAT_ERR_ENTRY(26,   "cudaErrorInvalidFilterSetting"),
    COMPAT_ERR_ENTRY(27,   "cudaErrorInvalidNormSetting"),
    COMPAT_ERR_ENTRY(28,   "cudaErrorMixedDeviceExecution"),
    COMPAT_ERR_ENTRY(31,   "cudaErrorNotYetImplemented"),
    COMPAT_ERR_ENTRY(32,   "cudaErrorMemoryValueTooLarge"),
    COMPAT_ERR_ENTRY(34,   "cudaErrorStubLibrary"),
    COMPAT_ERR_ENTRY(35,   "cudaErrorInsufficientDriver"),
    COMPAT_ERR_ENTRY(36,   "cudaErrorCallRequiresNewerDriver"),
    COMPAT_ERR_ENTRY(37,   "cudaErrorInvalidSurface"),
    COMPAT_ERR_ENTRY(43,   "cudaErrorDuplicateVariableName"),
    COMPAT_ERR_ENTRY(44,   "cudaErrorDuplicateTextureName"),
    COMPAT_ERR_ENTRY(45,   "cudaErrorDuplicateSurfaceName"),
    COMPAT_ERR_ENTRY(46,   "cudaErrorDevicesUnavailable"),
    COMPAT_ERR_ENTRY(49,   "cudaErrorIncompatibleDriverContext"),
    COMPAT_ERR_ENTRY(52,   "cudaErrorMissingConfiguration"),
    COMPAT_ERR_ENTRY(53,   "cudaErrorPriorLaunchFailure"),
    COMPAT_ERR_ENTRY(65,   "cudaErrorLaunchMaxDepthExceeded"),
    COMPAT_ERR_ENTRY(66,   "cudaErrorLaunchFileScopedTex"),
    COMPAT_ERR_ENTRY(67,   "cudaErrorLaunchFileScopedSurf"),
    COMPAT_ERR_ENTRY(68,   "cudaErrorSyncDepthExceeded"),
    COMPAT_ERR_ENTRY(69,   "cudaErrorLaunchPendingCountExceeded"),
    COMPAT_ERR_ENTRY(98,   "cudaErrorInvalidDeviceFunction"),
    COMPAT_ERR_ENTRY(100,  "cudaErrorNoDevice"),
    COMPAT_ERR_ENTRY(101,  "cudaErrorInvalidDevice"),
    COMPAT_ERR_ENTRY(102,  "cudaErrorDeviceNotLicensed"),
    COMPAT_ERR_ENTRY(103,  "cudaErrorSoftwareValidityNotEstablished"),
    COMPAT_ERR_ENTRY(127,  "cudaErrorStartupFailure"),
    COMPAT_ERR_ENTRY(200,  "cudaErrorInvalidKernelImage"),
    COMPAT_ERR_ENTRY(201,  "cudaErrorDeviceUninitialized"),
    COMPAT_ERR_ENTRY(205,  "cudaErrorMapBufferObjectFailed"),
    COMPAT_ERR_ENTRY(206,  "cudaErrorUnmapBufferObjectFailed"),
    COMPAT_ERR_ENTRY(207,  "cudaErrorArrayIsMapped"),
    COMPAT_ERR_ENTRY(208,  "cudaErrorAlreadyMapped"),
    COMPAT_ERR_ENTRY(209,  "cudaErrorNoKernelImageForDevice"),
    COMPAT_ERR_ENTRY(210,  "cudaErrorAlreadyAcquired"),
    COMPAT_ERR_ENTRY(211,  "cudaErrorNotMapped"),
    COMPAT_ERR_ENTRY(212,  "cudaErrorNotMappedAsArray"),
    COMPAT_ERR_ENTRY(213,  "cudaErrorNotMappedAsPointer"),
    COMPAT_ERR_ENTRY(214,  "cudaErrorECCUncorrectable"),
    COMPAT_ERR_ENTRY(215,  "cudaErrorUnsupportedLimit"),
    COMPAT_ERR_ENTRY(216,  "cudaErrorDeviceAlreadyInUse"),
    COMPAT_ERR_ENTRY(217,  "cudaErrorPeerAccessUnsupported"),
    COMPAT_ERR_ENTRY(218,  "cudaErrorInvalidPtx"),
    COMPAT_ERR_ENTRY(219,  "cudaErrorInvalidGraphicsContext"),
    COMPAT_ERR_ENTRY(220,  "cudaErrorNvlinkUncorrectable"),
    COMPAT_ERR_ENTRY(221,  "cudaErrorJitCompilerNotFound"),
    COMPAT_ERR_ENTRY(222,  "cudaErrorUnsupportedPtxVersion"),
    COMPAT_ERR_ENTRY(223,  "cudaErrorJitCompilationDisabled"),
    COMPAT_ERR_ENTRY(224,  "cudaErrorUnsupportedExecAffinity"),
    COMPAT_ERR_ENTRY(225,  "cudaErrorUnsupportedDevSideSync"),
    COMPAT_ERR_ENTRY(226,  "cudaErrorContained"),
    COMPAT_ERR_ENTRY(300,  "cudaErrorInvalidSource"),
    COMPAT_ERR_ENTRY(301,  "cudaErrorFileNotFound"),
    COMPAT_ERR_ENTRY(302,  "cudaErrorSharedObjectSymbolNotFound"),
    COMPAT_ERR_ENTRY(303,  "cudaErrorSharedObjectInitFailed"),
    COMPAT_ERR_ENTRY(304,  "cudaErrorOperatingSystem"),
    COMPAT_ERR_ENTRY(400,  "cudaErrorInvalidResourceHandle"),
    COMPAT_ERR_ENTRY(401,  "cudaErrorIllegalState"),
    COMPAT_ERR_ENTRY(402,  "cudaErrorLossyQuery"),
    COMPAT_ERR_ENTRY(500,  "cudaErrorSymbolNotFound"),
    COMPAT_ERR_ENTRY(600,  "cudaErrorNotReady"),
    COMPAT_ERR_ENTRY(700,  "cudaErrorIllegalAddress"),
    COMPAT_ERR_ENTRY(701,  "cudaErrorLaunchOutOfResources"),
    COMPAT_ERR_ENTRY(702,  "cudaErrorLaunchTimeout"),
    COMPAT_ERR_ENTRY(703,  "cudaErrorLaunchIncompatibleTexturing"),
    COMPAT_ERR_ENTRY(704,  "cudaErrorPeerAccessAlreadyEnabled"),
    COMPAT_ERR_ENTRY(705,  "cudaErrorPeerAccessNotEnabled"),
    COMPAT_ERR_ENTRY(708,  "cudaErrorSetOnActiveProcess"),
    COMPAT_ERR_ENTRY(709,  "cudaErrorContextIsDestroyed"),
    COMPAT_ERR_ENTRY(710,  "cudaErrorAssert"),
    COMPAT_ERR_ENTRY(711,  "cudaErrorTooManyPeers"),
    COMPAT_ERR_ENTRY(712,  "cudaErrorHostMemoryAlreadyRegistered"),
    COMPAT_ERR_ENTRY(713,  "cudaErrorHostMemoryNotRegistered"),
    COMPAT_ERR_ENTRY(714,  "cudaErrorHardwareStackError"),
    COMPAT_ERR_ENTRY(715,  "cudaErrorIllegalInstruction"),
    COMPAT_ERR_ENTRY(716,  "cudaErrorMisalignedAddress"),
    COMPAT_ERR_ENTRY(717,  "cudaErrorInvalidAddressSpace"),
    COMPAT_ERR_ENTRY(718,  "cudaErrorInvalidPc"),
    COMPAT_ERR_ENTRY(719,  "cudaErrorLaunchFailure"),
    COMPAT_ERR_ENTRY(720,  "cudaErrorCooperativeLaunchTooLarge"),
    COMPAT_ERR_ENTRY(721,  "cudaErrorTensorMemoryLeak"),
    COMPAT_ERR_ENTRY(800,  "cudaErrorNotPermitted"),
    COMPAT_ERR_ENTRY(801,  "cudaErrorNotSupported"),
    COMPAT_ERR_ENTRY(802,  "cudaErrorSystemNotReady"),
    COMPAT_ERR_ENTRY(803,  "cudaErrorSystemDriverMismatch"),
    COMPAT_ERR_ENTRY(804,  "cudaErrorCompatNotSupportedOnDevice"),
    COMPAT_ERR_ENTRY(805,  "cudaErrorMpsConnectionFailed"),
    COMPAT_ERR_ENTRY(806,  "cudaErrorMpsRpcFailure"),
    COMPAT_ERR_ENTRY(807,  "cudaErrorMpsServerNotReady"),
    COMPAT_ERR_ENTRY(808,  "cudaErrorMpsMaxClientsReached"),
    COMPAT_ERR_ENTRY(809,  "cudaErrorMpsMaxConnectionsReached"),
    COMPAT_ERR_ENTRY(810,  "cudaErrorMpsClientTerminated"),
    COMPAT_ERR_ENTRY(811,  "cudaErrorCdpNotSupported"),
    COMPAT_ERR_ENTRY(812,  "cudaErrorCdpVersionMismatch"),
    COMPAT_ERR_ENTRY(900,  "cudaErrorStreamCaptureUnsupported"),
    COMPAT_ERR_ENTRY(901,  "cudaErrorStreamCaptureInvalidated"),
    COMPAT_ERR_ENTRY(902,  "cudaErrorStreamCaptureMerge"),
    COMPAT_ERR_ENTRY(903,  "cudaErrorStreamCaptureUnmatched"),
    COMPAT_ERR_ENTRY(904,  "cudaErrorStreamCaptureUnjoined"),
    COMPAT_ERR_ENTRY(905,  "cudaErrorStreamCaptureIsolation"),
    COMPAT_ERR_ENTRY(906,  "cudaErrorStreamCaptureImplicit"),
    COMPAT_ERR_ENTRY(907,  "cudaErrorCapturedEvent"),
    COMPAT_ERR_ENTRY(908,  "cudaErrorStreamCaptureWrongThread"),
    COMPAT_ERR_ENTRY(909,  "cudaErrorTimeout"),
    COMPAT_ERR_ENTRY(910,  "cudaErrorGraphExecUpdateFailure"),
    COMPAT_ERR_ENTRY(911,  "cudaErrorExternalDevice"),
    COMPAT_ERR_ENTRY(912,  "cudaErrorInvalidClusterSize"),
    COMPAT_ERR_ENTRY(913,  "cudaErrorFunctionNotLoaded"),
    COMPAT_ERR_ENTRY(914,  "cudaErrorInvalidResourceType"),
    COMPAT_ERR_ENTRY(915,  "cudaErrorInvalidResourceConfiguration"),
    COMPAT_ERR_ENTRY(999,  "cudaErrorUnknown"),
    COMPAT_ERR_ENTRY(10000, "cudaErrorApiFailureBase"),
};

#define COMPAT_ERR_COUNT ((int)(sizeof(kErrorNames) / sizeof(kErrorNames[0])))

static const char *compat_lookup_error(int e)
{
    int lo = 0, hi = COMPAT_ERR_COUNT - 1;
    /* The table is sorted by value — binary search keeps lookups cheap
     * (frameworks call cudaGetErrorString on every error path). */
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (kErrorNames[mid].value == e) return kErrorNames[mid].name;
        if (kErrorNames[mid].value < e) lo = mid + 1;
        else hi = mid - 1;
    }
    return NULL;
}

/* cudaGetErrorString description table — BLACK-BOX TRANSCRIPTION of the
 * official library's OUTPUT (SA-0158 E-X1, 2026-12-18): every enumerator
 * of the public enum cudaError was fed to the official cudaGetErrorString
 * through its public API and the returned string recorded verbatim.
 * Observed facts encoded here:
 *   - the description is NOT the enumerator name (that is what
 *     cudaGetErrorName returns — separate table above);
 *   - two enumerators share one string (200/300 "device kernel image is
 *     invalid" — verbatim, not "fixed");
 *   - ANY code outside the table → "unrecognized error code" (observed
 *     for 21 non-enumerator values incl. negative and 65535).
 * Provenance: public API output observation (AGENTS.md §6 differential
 * method), not extraction from any binary. */
#define COMPAT_ERRSTR_ENTRY(v, s) { (v), (s) }

static const struct { int value; const char *str; } kErrorStrings[] = {
    COMPAT_ERRSTR_ENTRY(0, "no error"),
    COMPAT_ERRSTR_ENTRY(1, "invalid argument"),
    COMPAT_ERRSTR_ENTRY(2, "out of memory"),
    COMPAT_ERRSTR_ENTRY(3, "initialization error"),
    COMPAT_ERRSTR_ENTRY(4, "driver shutting down"),
    COMPAT_ERRSTR_ENTRY(5, "profiler disabled while using external profiling tool"),
    COMPAT_ERRSTR_ENTRY(6, "profiler not initialized: call cudaProfilerInitialize()"),
    COMPAT_ERRSTR_ENTRY(7, "profiler already started"),
    COMPAT_ERRSTR_ENTRY(8, "profiler already stopped"),
    COMPAT_ERRSTR_ENTRY(9, "invalid configuration argument"),
    COMPAT_ERRSTR_ENTRY(12, "invalid pitch argument"),
    COMPAT_ERRSTR_ENTRY(13, "invalid device symbol"),
    COMPAT_ERRSTR_ENTRY(16, "invalid host pointer"),
    COMPAT_ERRSTR_ENTRY(17, "invalid device pointer"),
    COMPAT_ERRSTR_ENTRY(18, "invalid texture reference"),
    COMPAT_ERRSTR_ENTRY(19, "texture is not bound to a pointer"),
    COMPAT_ERRSTR_ENTRY(20, "invalid channel descriptor"),
    COMPAT_ERRSTR_ENTRY(21, "invalid copy direction for memcpy"),
    COMPAT_ERRSTR_ENTRY(22, "invalid address of constant"),
    COMPAT_ERRSTR_ENTRY(23, "fetch from texture failed"),
    COMPAT_ERRSTR_ENTRY(24, "cannot fetch from a texture that is not bound"),
    COMPAT_ERRSTR_ENTRY(25, "incorrect use of __syncthreads()"),
    COMPAT_ERRSTR_ENTRY(26, "linear filtering not supported for non-float type"),
    COMPAT_ERRSTR_ENTRY(27, "read as normalized float not supported for data type"),
    COMPAT_ERRSTR_ENTRY(28, "device emulation mode and device execution mode cannot be mixed"),
    COMPAT_ERRSTR_ENTRY(31, "feature not yet implemented"),
    COMPAT_ERRSTR_ENTRY(32, "memory size or pointer value too large to fit in 32 bit"),
    COMPAT_ERRSTR_ENTRY(34, "CUDA driver is a stub library"),
    COMPAT_ERRSTR_ENTRY(35, "CUDA driver version is insufficient for CUDA runtime version"),
    COMPAT_ERRSTR_ENTRY(36, "API call is not supported in the installed CUDA driver"),
    COMPAT_ERRSTR_ENTRY(37, "invalid surface reference"),
    COMPAT_ERRSTR_ENTRY(43, "duplicate global variable looked up by string name"),
    COMPAT_ERRSTR_ENTRY(44, "duplicate texture looked up by string name"),
    COMPAT_ERRSTR_ENTRY(45, "duplicate surface looked up by string name"),
    COMPAT_ERRSTR_ENTRY(46, "CUDA-capable device(s) is/are busy or unavailable"),
    COMPAT_ERRSTR_ENTRY(49, "incompatible driver context"),
    COMPAT_ERRSTR_ENTRY(52, "__global__ function call is not configured"),
    COMPAT_ERRSTR_ENTRY(53, "unspecified launch failure in prior launch"),
    COMPAT_ERRSTR_ENTRY(65, "launch would exceed maximum depth of nested launches"),
    COMPAT_ERRSTR_ENTRY(66, "launch failed because kernel uses unsupported, file-scoped textures (texture objects are supported)"),
    COMPAT_ERRSTR_ENTRY(67, "launch failed because kernel uses unsupported, file-scoped surfaces (surface objects are supported)"),
    COMPAT_ERRSTR_ENTRY(68, "cudaDeviceSynchronize failed because caller's grid depth exceeds cudaLimitDevRuntimeSyncDepth"),
    COMPAT_ERRSTR_ENTRY(69, "launch failed because launch would exceed cudaLimitDevRuntimePendingLaunchCount"),
    COMPAT_ERRSTR_ENTRY(98, "invalid device function"),
    COMPAT_ERRSTR_ENTRY(100, "no CUDA-capable device is detected"),
    COMPAT_ERRSTR_ENTRY(101, "invalid device ordinal"),
    COMPAT_ERRSTR_ENTRY(102, "device doesn't have valid Grid license"),
    COMPAT_ERRSTR_ENTRY(103, "integrity checks failed"),
    COMPAT_ERRSTR_ENTRY(127, "startup failure in cuda runtime"),
    COMPAT_ERRSTR_ENTRY(200, "device kernel image is invalid"),
    COMPAT_ERRSTR_ENTRY(201, "invalid device context"),
    COMPAT_ERRSTR_ENTRY(205, "mapping of buffer object failed"),
    COMPAT_ERRSTR_ENTRY(206, "unmapping of buffer object failed"),
    COMPAT_ERRSTR_ENTRY(207, "array is mapped"),
    COMPAT_ERRSTR_ENTRY(208, "resource already mapped"),
    COMPAT_ERRSTR_ENTRY(209, "no kernel image is available for execution on the device"),
    COMPAT_ERRSTR_ENTRY(210, "resource already acquired"),
    COMPAT_ERRSTR_ENTRY(211, "resource not mapped"),
    COMPAT_ERRSTR_ENTRY(212, "resource not mapped as array"),
    COMPAT_ERRSTR_ENTRY(213, "resource not mapped as pointer"),
    COMPAT_ERRSTR_ENTRY(214, "uncorrectable ECC error encountered"),
    COMPAT_ERRSTR_ENTRY(215, "limit is not supported on this architecture"),
    COMPAT_ERRSTR_ENTRY(216, "exclusive-thread device already in use by a different thread"),
    COMPAT_ERRSTR_ENTRY(217, "peer access is not supported between these two devices"),
    COMPAT_ERRSTR_ENTRY(218, "a PTX JIT compilation failed"),
    COMPAT_ERRSTR_ENTRY(219, "invalid OpenGL or DirectX context"),
    COMPAT_ERRSTR_ENTRY(220, "uncorrectable NVLink error detected during the execution"),
    COMPAT_ERRSTR_ENTRY(221, "PTX JIT compiler library not found"),
    COMPAT_ERRSTR_ENTRY(222, "the provided PTX was compiled with an unsupported toolchain."),
    COMPAT_ERRSTR_ENTRY(223, "PTX JIT compilation was disabled"),
    COMPAT_ERRSTR_ENTRY(224, "the provided execution affinity is not supported"),
    COMPAT_ERRSTR_ENTRY(225, "the provided PTX contains unsupported call to cudaDeviceSynchronize"),
    COMPAT_ERRSTR_ENTRY(226, "Invalid access of peer GPU memory over nvlink or a hardware error"),
    COMPAT_ERRSTR_ENTRY(300, "device kernel image is invalid"),
    COMPAT_ERRSTR_ENTRY(301, "file not found"),
    COMPAT_ERRSTR_ENTRY(302, "shared object symbol not found"),
    COMPAT_ERRSTR_ENTRY(303, "shared object initialization failed"),
    COMPAT_ERRSTR_ENTRY(304, "OS call failed or operation not supported on this OS"),
    COMPAT_ERRSTR_ENTRY(400, "invalid resource handle"),
    COMPAT_ERRSTR_ENTRY(401, "the operation cannot be performed in the present state"),
    COMPAT_ERRSTR_ENTRY(402, "attempted introspection would be semantically lossy"),
    COMPAT_ERRSTR_ENTRY(500, "named symbol not found"),
    COMPAT_ERRSTR_ENTRY(600, "device not ready"),
    COMPAT_ERRSTR_ENTRY(700, "an illegal memory access was encountered"),
    COMPAT_ERRSTR_ENTRY(701, "too many resources requested for launch"),
    COMPAT_ERRSTR_ENTRY(702, "the launch timed out and was terminated"),
    COMPAT_ERRSTR_ENTRY(703, "launch uses incompatible texturing mode"),
    COMPAT_ERRSTR_ENTRY(704, "peer access is already enabled"),
    COMPAT_ERRSTR_ENTRY(705, "peer access has not been enabled"),
    COMPAT_ERRSTR_ENTRY(708, "cannot set while device is active in this process"),
    COMPAT_ERRSTR_ENTRY(709, "context is destroyed"),
    COMPAT_ERRSTR_ENTRY(710, "device-side assert triggered"),
    COMPAT_ERRSTR_ENTRY(711, "peer mapping resources exhausted"),
    COMPAT_ERRSTR_ENTRY(712, "part or all of the requested memory range is already mapped"),
    COMPAT_ERRSTR_ENTRY(713, "pointer does not correspond to a registered memory region"),
    COMPAT_ERRSTR_ENTRY(714, "hardware stack error"),
    COMPAT_ERRSTR_ENTRY(715, "an illegal instruction was encountered"),
    COMPAT_ERRSTR_ENTRY(716, "misaligned address"),
    COMPAT_ERRSTR_ENTRY(717, "operation not supported on global/shared address space"),
    COMPAT_ERRSTR_ENTRY(718, "invalid program counter"),
    COMPAT_ERRSTR_ENTRY(719, "unspecified launch failure"),
    COMPAT_ERRSTR_ENTRY(720, "too many blocks in cooperative launch"),
    COMPAT_ERRSTR_ENTRY(721, "tensor memory not completely freed"),
    COMPAT_ERRSTR_ENTRY(800, "operation not permitted"),
    COMPAT_ERRSTR_ENTRY(801, "operation not supported"),
    COMPAT_ERRSTR_ENTRY(802, "system not yet initialized"),
    COMPAT_ERRSTR_ENTRY(803, "system has unsupported display driver / cuda driver combination"),
    COMPAT_ERRSTR_ENTRY(804, "forward compatibility was attempted on non supported HW"),
    COMPAT_ERRSTR_ENTRY(805, "MPS client failed to connect to the MPS control daemon or the MPS server"),
    COMPAT_ERRSTR_ENTRY(806, "the remote procedural call between the MPS server and the MPS client failed"),
    COMPAT_ERRSTR_ENTRY(807, "MPS server is not ready to accept new MPS client requests"),
    COMPAT_ERRSTR_ENTRY(808, "the hardware resources required to create MPS client have been exhausted"),
    COMPAT_ERRSTR_ENTRY(809, "the hardware resources required to support device connections have been exhausted"),
    COMPAT_ERRSTR_ENTRY(810, "the MPS client has been terminated by the server"),
    COMPAT_ERRSTR_ENTRY(811, "is using CUDA Dynamic Parallelism, but the current configuration, like MPS, does not support it"),
    COMPAT_ERRSTR_ENTRY(812, "unsupported interaction between different versions of CUDA Dynamic Parallelism"),
    COMPAT_ERRSTR_ENTRY(900, "operation not permitted when stream is capturing"),
    COMPAT_ERRSTR_ENTRY(901, "operation failed due to a previous error during capture"),
    COMPAT_ERRSTR_ENTRY(902, "operation would result in a merge of separate capture sequences"),
    COMPAT_ERRSTR_ENTRY(903, "capture was not ended in the same stream as it began"),
    COMPAT_ERRSTR_ENTRY(904, "capturing stream has unjoined work"),
    COMPAT_ERRSTR_ENTRY(905, "dependency created on uncaptured work in another stream"),
    COMPAT_ERRSTR_ENTRY(906, "operation would make the legacy stream depend on a capturing blocking stream"),
    COMPAT_ERRSTR_ENTRY(907, "operation not permitted on an event last recorded in a capturing stream"),
    COMPAT_ERRSTR_ENTRY(908, "attempt to terminate a thread-local capture sequence from another thread"),
    COMPAT_ERRSTR_ENTRY(909, "wait operation timed out"),
    COMPAT_ERRSTR_ENTRY(910, "the graph update was not performed because it included changes which violated constraints specific to instantiated graph update"),
    COMPAT_ERRSTR_ENTRY(911, "an async error has occured in external entity outside of CUDA"),
    COMPAT_ERRSTR_ENTRY(912, "a kernel launch error has occurred due to cluster misconfiguration"),
    COMPAT_ERRSTR_ENTRY(913, "the function handle is not loaded when calling an API that requires a loaded function"),
    COMPAT_ERRSTR_ENTRY(914, "one or more resources passed in are not valid resource types for the operation"),
    COMPAT_ERRSTR_ENTRY(915, "one or more resources are insufficient or non-applicable for the operation"),
    COMPAT_ERRSTR_ENTRY(999, "unknown error"),
    COMPAT_ERRSTR_ENTRY(10000, "api failure base"),
};

#define COMPAT_ERRSTR_COUNT ((int)(sizeof(kErrorStrings) / sizeof(kErrorStrings[0])))

/* Observed fallback for any non-enumerator code (21 values probed, all
 * identical — SA-0158 E-X1). */
#define COMPAT_ERRSTR_UNKNOWN "unrecognized error code"

static const char *compat_lookup_errorstr(int e)
{
    int lo = 0, hi = COMPAT_ERRSTR_COUNT - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (kErrorStrings[mid].value == e) return kErrorStrings[mid].str;
        if (kErrorStrings[mid].value < e) lo = mid + 1;
        else hi = mid - 1;
    }
    return NULL;
}

const char *compat_error_name(int e)
{
    const char *s = compat_lookup_error(e);
    /* Observed official fallback (SA-0158 E-X1, 21 non-enumerator values
     * probed incl. negative + 65535): cudaGetErrorName returns
     * "unrecognized error code" — the SAME fallback string as
     * cudaGetErrorString. Not guessed; recorded. */
    return s ? s : COMPAT_ERRSTR_UNKNOWN;
}

const char *compat_error_string(int e)
{
    /* Observed official behavior (SA-0158 E-X1): the description string
     * is NOT the enumerator name — a separate transcribed table above;
     * any non-enumerator code → "unrecognized error code". */
    const char *s = compat_lookup_errorstr(e);
    return s ? s : COMPAT_ERRSTR_UNKNOWN;
}
