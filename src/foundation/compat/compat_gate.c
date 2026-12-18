/*
 * compat_gate.c — OpenCuda independent foundation: CUDA runtime
 *                 compatibility layer, SA-0159 (T-foundation-pytorch-mem-e2e)
 *                 T3 public capability gates (50 symbols).
 *
 * WHY gates exist (loader reality, 2026-12-18):
 *   CPython dlopens extension modules with RTLD_NOW, so `import torch`
 *   requires EVERY cudart symbol referenced by the dependency closure to
 *   exist at load time — including the launch/graph/mempool families that
 *   belong to the SA-0160/0161 tickets. These symbols exist for closure
 *   completeness and declare the boundary honestly:
 *
 *     every gate returns cudaErrorNotSupported (801) and touches NOTHING
 *     else — no sticky error state, no device state, no driver calls.
 *
 *     SA-0160 exception (launch family): a kernel launch that this build
 *     cannot execute must NOT return into a value-discarding caller (the
 *     nvcc stub macro drops the return — OQ-28 silent wall); the launch
 *     entry points now apply the SA-0160 policy (real launch where the
 *     engine covers the path, LOUD abort otherwise — see compat_launch.c
 *     and the launch-family comment below). The remaining gates keep the
 *     silent-801 contract.
 *
 *   Rationale for the no-sticky choice (documented divergence): the
 *   official library never fails these calls, so sticky pollution could
 *   falsely attribute errors in probe-and-ignore consumers. Frameworks
 *   that check return codes (torch's C10_CUDA_CHECK pattern) surface the
 *   801 loudly — that is the kernel-wall signal the E2E records.
 *
 *   Family → owning ticket: launch/library/func-attr/occupancy =
 *   SA-0160 (compat-launch); graph/capture/mempool/IPC/peer/2DAsync =
 *   SA-0161+ (async/graph tickets). Promotion rule: any gate hit on the
 *   memory path (E2E stage log / OCRT_COMPAT_GATE_TRACE=1) is recorded as
 *   wall data and promoted with a differential probe in the owning ticket.
 *
 * Signature note: definitions carry UNNAMED parameters (the named
 * declarations live in ocrt_compat.h) — the gates ignore their arguments
 * by contract; unnamed parameters keep -Wall -Wextra at zero warnings
 * without suppression flags.
 */
#include "ocrt_compat.h"
#include "compat_gate_internal.h"
#include <stdio.h>
#include <stdlib.h>

/* One-shot-per-symbol stderr trace (see compat_gate_internal.h). */
void compat159_gate_trace(const char *sym)
{
    static int enabled = -1;
    if (enabled < 0) enabled = (getenv("OCRT_COMPAT_GATE_TRACE") != NULL);
    if (enabled)
        fprintf(stderr,
                "[ocrt-compat] GATE %s -> cudaErrorNotSupported(801) "
                "[unimplemented; SA-0160/0161 scope]\n", sym);
}

/* ---- launch family (4) — SA-0160 launch policy (OQ-28 loud wall) -----
 *
 * SA-0160 policy change (was: silent 801 gates — OQ-28 silent wall):
 * a kernel launch this build cannot execute must NOT return into a
 * value-discarding caller (the nvcc stub macro casts the result to
 * (void) — crt/host_runtime.h public header; an 801 there is silently
 * dropped and data corrupts — measured by SA-0159 stage-10). Therefore:
 *   - legacy801 mode → EXACT SA-0159 gate behavior (COMPAT_GATE below);
 *   - otherwise → real launch where the engine covers the path
 *     (cudaLaunchKernel), LOUD abort where it does not (ExC / Cooperative
 *     — config-form + cooperative launch stay SA-0161 scope).
 * cudaLaunchHostFunc is NOT a kernel launch (host callback; no data
 * path) — it stays a plain 801 gate; promotion candidate: driver
 * cuLaunchHostFunc (nm-verified present, SA-0159 appendix). */

cudaError_t cudaLaunchKernel(const void *func, struct dim3 gridDim,
                             struct dim3 blockDim,
                             void **args, size_t sharedMem, cudaStream_t stream)
{
    if (compat160_launch_mode() == COMPAT160_MODE_LEGACY801) {
        COMPAT_GATE("cudaLaunchKernel");
    }
    return compat160_public_launch(func, gridDim, blockDim, args,
                                   sharedMem, stream);
}

cudaError_t cudaLaunchKernelExC(const void *config, const void *func, void **args)
{
    (void)config; (void)func; (void)args;
    if (compat160_launch_mode() == COMPAT160_MODE_LEGACY801) {
        COMPAT_GATE("cudaLaunchKernelExC");
    }
    compat160_launch_wall("cudaLaunchKernelExC",
                          "config-form launch not implemented (cudaLaunch"
                          "Config_t transcription = SA-0161 scope); a silent "
                          "skip here could corrupt data — refusing");
    return cudaErrorNotSupported; /* noreturn above; unreachable */
}

cudaError_t cudaLaunchCooperativeKernel(const void *func, struct dim3 gridDim,
                                        struct dim3 blockDim,
                                        void **args, size_t sharedMem,
                                        cudaStream_t stream)
{
    (void)func; (void)gridDim; (void)blockDim;
    (void)args; (void)sharedMem; (void)stream;
    if (compat160_launch_mode() == COMPAT160_MODE_LEGACY801) {
        COMPAT_GATE("cudaLaunchCooperativeKernel");
    }
    compat160_launch_wall("cudaLaunchCooperativeKernel",
                          "cooperative launch not implemented (SA-0161 "
                          "scope); a silent skip here could corrupt data "
                          "— refusing");
    return cudaErrorNotSupported; /* noreturn above; unreachable */
}

cudaError_t cudaLaunchHostFunc(cudaStream_t, cudaHostFn_t, void *)
{
    COMPAT_GATE("cudaLaunchHostFunc");
}

/* ---- library / symbol family (5) — SA-0160 ----------------------------- */

cudaError_t cudaLibraryLoadData(cudaLibrary_t *, const void *, int *,
                                void **, unsigned int, int *, void **,
                                unsigned int)
{
    COMPAT_GATE("cudaLibraryLoadData");
}

cudaError_t cudaLibraryGetKernel(cudaKernel_t *, cudaLibrary_t, const char *)
{
    COMPAT_GATE("cudaLibraryGetKernel");
}

cudaError_t cudaLibraryUnload(cudaLibrary_t)
{
    COMPAT_GATE("cudaLibraryUnload");
}

cudaError_t cudaGetSymbolAddress(void **, const void *)
{
    COMPAT_GATE("cudaGetSymbolAddress");
}

cudaError_t cudaMemcpyToSymbol(const void *, const void *, size_t, size_t,
                               enum cudaMemcpyKind)
{
    COMPAT_GATE("cudaMemcpyToSymbol");
}

/* ---- function attributes / occupancy family (5) — SA-0160 --------------
 *
 * SA-0162 PROMOTION (4 of 5 — the flash-attention unblock; SA-0161
 * appendix A / OQ-A): cudaFuncGetAttributes / cudaFuncSetAttribute /
 * cudaOccupancyMaxActiveBlocksPerMultiprocessor{,WithFlags} moved to
 * compat_funcattr.c (real impls: registry resolve → SA-0160 materialization
 * engine → driver cuFuncGetAttribute / cuFuncSetAttribute / cuOccupancy*
 * pass-through). The symbols stay in the 106-surface map; the gate contract
 * below no longer covers them (the x159 probe's gate table dropped the four
 * entries per the SA-0159 iter-2 precedent — promoted symbols leave the
 * zero-arg-801 table).
 *
 * cudaKernelSetAttributeForDevice STAYS a gate: it consumes a cudaKernel_t
 * produced by cudaLibraryGetKernel (still gated above) — unreachable on
 * every verified path (torch's flash path never touches it; SA-0161 Stage 4
 * gate trace = 0 hits); promotion needs the library family (SA-0163+
 * boundary). ---- */

cudaError_t cudaKernelSetAttributeForDevice(cudaKernel_t, int, int, int)
{
    COMPAT_GATE("cudaKernelSetAttributeForDevice");
}

/* ---- driver entry point (1) — PROMOTED to real impl (SA-0159 iter-2):
 * torch's lazy init calls it (wall data 2026-12-18); now a driver
 * cuGetProcAddress pass-through in compat_x159.c. Symbol stays in the
 * 106-surface map. ---- */

/* ---- graph family (11) — SA-0161+ --------------------------------------- */

cudaError_t cudaGraphAddNode(cudaGraphNode_t *, cudaGraph_t,
                             const cudaGraphNode_t *, const void *,
                             size_t, void *)
{
    COMPAT_GATE("cudaGraphAddNode");
}

cudaError_t cudaGraphConditionalHandleCreate(cudaGraphConditionalHandle *,
                                             cudaGraph_t, unsigned int,
                                             unsigned int)
{
    COMPAT_GATE("cudaGraphConditionalHandleCreate");
}

cudaError_t cudaGraphDestroy(cudaGraph_t)
{
    COMPAT_GATE("cudaGraphDestroy");
}

cudaError_t cudaGraphExecDestroy(cudaGraphExec_t)
{
    COMPAT_GATE("cudaGraphExecDestroy");
}

cudaError_t cudaGraphGetNodes(cudaGraph_t, cudaGraphNode_t *, size_t *)
{
    COMPAT_GATE("cudaGraphGetNodes");
}

cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t *, cudaGraph_t,
                                          unsigned long long)
{
    COMPAT_GATE("cudaGraphInstantiateWithFlags");
}

cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t)
{
    COMPAT_GATE("cudaGraphLaunch");
}

cudaError_t cudaGraphNodeGetDependencies(cudaGraphNode_t,
                                         cudaGraphNode_t *, void *,
                                         size_t *)
{
    COMPAT_GATE("cudaGraphNodeGetDependencies");
}

cudaError_t cudaGraphRetainUserObject(cudaGraph_t, cudaUserObject_t,
                                      unsigned int, unsigned int)
{
    COMPAT_GATE("cudaGraphRetainUserObject");
}

cudaError_t cudaUserObjectCreate(cudaUserObject_t *, void *, cudaHostFn_t,
                                 unsigned int, unsigned int)
{
    COMPAT_GATE("cudaUserObjectCreate");
}

cudaError_t cudaUserObjectRelease(cudaUserObject_t, unsigned int)
{
    COMPAT_GATE("cudaUserObjectRelease");
}

/* ---- stream capture family (6; GetCaptureInfo PROMOTED to real impl —
 *     SA-0159 iter-2: torch's lazy init calls it, wall data 2026-12-18;
 *     now a driver cuStreamGetCaptureInfo_v3 pass-through in
 *     compat_x159.c; symbol stays in the 106-surface map) — SA-0161+ --- */

cudaError_t cudaStreamAddCallback(cudaStream_t, cudaStreamCallback_t,
                                  void *, unsigned int)
{
    COMPAT_GATE("cudaStreamAddCallback");
}

cudaError_t cudaStreamBeginCapture(cudaStream_t, enum cudaStreamCaptureMode)
{
    COMPAT_GATE("cudaStreamBeginCapture");
}

cudaError_t cudaStreamBeginCaptureToGraph(cudaStream_t, cudaGraph_t,
                                          const cudaGraphNode_t *,
                                          const void *, size_t,
                                          enum cudaStreamCaptureMode)
{
    COMPAT_GATE("cudaStreamBeginCaptureToGraph");
}

cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t *)
{
    COMPAT_GATE("cudaStreamEndCapture");
}

cudaError_t cudaStreamUpdateCaptureDependencies(cudaStream_t,
                                                cudaGraphNode_t *,
                                                const void *, size_t,
                                                unsigned int)
{
    COMPAT_GATE("cudaStreamUpdateCaptureDependencies");
}

cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *)
{
    COMPAT_GATE("cudaThreadExchangeStreamCaptureMode");
}

/* ---- memory pool / async allocation family (9) — SA-0161+ --------------- */

cudaError_t cudaMallocAsync(void **, size_t, cudaStream_t)
{
    COMPAT_GATE("cudaMallocAsync");
}

cudaError_t cudaFreeAsync(void *, cudaStream_t)
{
    COMPAT_GATE("cudaFreeAsync");
}

cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t, int, void *)
{
    COMPAT_GATE("cudaMemPoolGetAttribute");
}

cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t, int, void *)
{
    COMPAT_GATE("cudaMemPoolSetAttribute");
}

cudaError_t cudaMemPoolSetAccess(cudaMemPool_t, const void *, size_t)
{
    COMPAT_GATE("cudaMemPoolSetAccess");
}

cudaError_t cudaMemPoolTrimTo(cudaMemPool_t, size_t)
{
    COMPAT_GATE("cudaMemPoolTrimTo");
}

cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t *, int)
{
    COMPAT_GATE("cudaDeviceGetDefaultMemPool");
}

cudaError_t cudaDeviceGetGraphMemAttribute(int, int, void *)
{
    COMPAT_GATE("cudaDeviceGetGraphMemAttribute");
}

cudaError_t cudaDeviceSetGraphMemAttribute(int, int, void *)
{
    COMPAT_GATE("cudaDeviceSetGraphMemAttribute");
}

/* ---- IPC family (5) — SA-0161+ ------------------------------------------ */

cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t *, void *)
{
    COMPAT_GATE("cudaIpcGetMemHandle");
}

cudaError_t cudaIpcOpenMemHandle(void **, cudaIpcMemHandle_t, unsigned int)
{
    COMPAT_GATE("cudaIpcOpenMemHandle");
}

cudaError_t cudaIpcCloseMemHandle(void *)
{
    COMPAT_GATE("cudaIpcCloseMemHandle");
}

cudaError_t cudaIpcGetEventHandle(cudaIpcEventHandle_t *, cudaEvent_t)
{
    COMPAT_GATE("cudaIpcGetEventHandle");
}

cudaError_t cudaIpcOpenEventHandle(cudaEvent_t *, cudaIpcEventHandle_t)
{
    COMPAT_GATE("cudaIpcOpenEventHandle");
}

/* ---- peer family (2) — SA-0161+ (single-GPU host: torch never calls) ---- */

cudaError_t cudaDeviceEnablePeerAccess(int, unsigned int)
{
    COMPAT_GATE("cudaDeviceEnablePeerAccess");
}

cudaError_t cudaMemcpyPeerAsync(void *, int, const void *, int, size_t,
                                cudaStream_t)
{
    COMPAT_GATE("cudaMemcpyPeerAsync");
}

/* ---- pitched async copy (1) — SA-0161 promotion candidate ---------------
 * Driver primitive cuMemcpy2DAsync EXISTS on WSL (nm 2026-12-18); not in
 * the eager closure (libtorch_cuda_linalg-only reference). */

cudaError_t cudaMemcpy2DAsync(void *, size_t, const void *, size_t, size_t,
                              size_t, enum cudaMemcpyKind, cudaStream_t)
{
    COMPAT_GATE("cudaMemcpy2DAsync");
}
