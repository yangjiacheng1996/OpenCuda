/*
 * compat_gate_internal.h — OpenCuda independent foundation: CUDA runtime
 *                     compatibility layer, SA-0159 gate helpers (INTERNAL).
 *
 * Shared by compat_gate.c (public T3 gates) and compat_reg.c (the two
 * internal gates __cudaLaunchKernel / __cudaInitModule).
 *
 * Clean-room note: unchanged from ocrt_compat.h — official names/signatures
 * transcribed from the public specification only.
 */
#ifndef OCRT_COMPAT_GATE_INTERNAL_H
#define OCRT_COMPAT_GATE_INTERNAL_H

/* SA-0162: ocrt_function (the compat160_materialize accessor's output
 * type) — ocrt.h is self-contained; the other declarations in this header
 * keep relying on the caller's ocrt_compat.h include as before. */
#include "ocrt.h"

/* One-shot-per-symbol stderr trace for capability gates.
 *
 * Enabled by OCRT_COMPAT_GATE_TRACE=1; default OFF. The default-OFF choice
 * is what keeps the differential E2E byte-identical when no gate is hit
 * (a gate hit is itself wall data — see the understanding doc). The trace
 * exists for kernel-wall forensics: WHICH gate was hit, when. Benign race
 * on the one-shot flag (worst case: a duplicated line under concurrent
 * first-hits) — forensics-only path, not correctness-relevant. */
void compat159_gate_trace(const char *sym);

/* Gate body: trace once + return cudaErrorNotSupported (801).
 *
 * Gates deliberately do NOT touch sticky error state, device state, or the
 * driver. Rationale (documented divergence): a capability declaration is
 * not a device/runtime error; the official library never fails these calls,
 * so sticky pollution could falsely attribute errors in probe-and-ignore
 * consumers. The returned 801 is the signal — frameworks that check return
 * codes (torch's C10_CUDA_CHECK pattern) surface it loudly. */
#define COMPAT_GATE(sym)                                                 \
    do {                                                                 \
        static int _traced = 0;                                          \
        if (!_traced) { _traced = 1; compat159_gate_trace(sym); }        \
        return cudaErrorNotSupported;                                    \
    } while (0)

/* ======================================================================
 * SA-0160 (T-foundation-compat-launch): kernel-launch policy + LOUD WALL
 *
 * WHY (OQ-28, the silent wall — SA-0159 stage-10 forensics):
 *   The nvcc launch-stub macro discards the launch return value
 *   ((void)__cudaLaunchKernel(...) — crt/host_runtime.h __cudaLaunch,
 *   public header). A plain 801 return on the stub path therefore NEVER
 *   reaches the framework: the kernel does not run, the caller does not
 *   notice, and downstream data is silently corrupt (measured:
 *   torch.full((4,),7.0) → x0=0.0/sum=0.0 vs official 7.0/28.0).
 *
 *   Policy (taskbook SA-0160 stage 1, PM-approved option a/c): a kernel
 *   launch this build cannot execute FAILS LOUDLY (process abort with a
 *   diagnostic) instead of returning into a value-discarding path.
 *   Compute must either really run or fail visibly — never corrupt
 *   silently.
 *
 * Modes (env OCRT_COMPAT_LAUNCH_MODE, parsed once):
 *   unset / "real"  → real launch where the engine covers the path,
 *                     LOUD WALL where it does not (default);
 *   "wall"          → loud wall for every kernel-launch entry point
 *                     (forensics: wall behavior without engine);
 *   "legacy801"     → EXACT SA-0159 gate behavior (one-shot trace + 801,
 *                     no sticky) — regression/forensics only; the x159
 *                     X7 gate-contract probe runs in this mode.
 *
 * The loud wall is deliberately NOT env-disableable to silence: the only
 * escape is legacy801, which re-introduces the documented silent-corruption
 * risk (SA-0159 OQ-28) and exists solely for differential regression.
 * ====================================================================== */

enum {
    COMPAT160_MODE_LEGACY801 = 0,
    COMPAT160_MODE_WALL      = 1,
    COMPAT160_MODE_REAL      = 2
};

/* Cached parse of OCRT_COMPAT_LAUNCH_MODE (benign race on the one-shot
 * flag: same value from the same env; forensics-grade, like the gate
 * trace). */
int compat160_launch_mode(void);

/* LOUD WALL (noreturn): diagnostic on stderr + abort(). Never returns —
 * callers may use it as a tail statement. */
#if defined(__GNUC__)
__attribute__((noreturn))
#endif
void compat160_launch_wall(const char *sym, const char *detail);

/* ---- SA-0160 launch entry points (implemented in compat_launch.c) ----- */

/* __cudaLaunchKernel (internal nvcc-stub path) — token as returned by
 * __cudaGetKernel hit (SA-0160: the registration FUNCTION node, opaque). */
cudaError_t compat160_internal_launch(cudaKernel_t kernel,
                                      struct dim3 gridDim,
                                      struct dim3 blockDim,
                                      void **args, size_t sharedMem,
                                      cudaStream_t stream);

/* cudaLaunchKernel (public path; func = host stub address). */
cudaError_t compat160_public_launch(const void *func,
                                    struct dim3 gridDim,
                                    struct dim3 blockDim,
                                    void **args, size_t sharedMem,
                                    cudaStream_t stream);

/* ---- SA-0160 registry accessors (implemented in compat_reg.c) ---------
 * Borrowed-pointer contract: outputs point into registry-owned storage
 * valid until __cudaUnregisterFatBinary for the owning record. */

/* Look up a registered function by host stub address (public
 * cudaLaunchKernel path). 1 = hit + outputs filled, 0 = miss. */
int compat160_reg_lookup_stub(const void *host_fun,
                              const void **fatbin_out,
                              const char **name_out,
                              const void **key_out);

/* Resolve a __cudaGetKernel token (SA-0160: the function node) to its
 * launch data. 1 = hit + outputs filled, 0 = unresolved (stale/forged). */
int compat160_reg_lookup_token(cudaKernel_t token,
                               const void **fatbin_out,
                               const char **name_out,
                               const void **key_out);

/* ---- SA-0162 pure addition: materialization accessor (compat_launch.c)
 * Resolve one registry node to its materialized driver function via the
 * SA-0160 engine (wrapper → container → ocrtModuleLoadData →
 * ocrtGetFunction; two-level cache). Used by the func/attribute family
 * (compat_funcattr.c) — the launch path keeps calling its own core.
 * Returns OCRT_SUCCESS + *function_out, or an ocrt error / compat
 * sentinel (-1002 v2-unsupported, -1003 bad wrapper). */
int compat160_materialize(const void *fatbin, const void *node,
                          const char *name, ocrt_function *function_out);

#endif /* OCRT_COMPAT_GATE_INTERNAL_H */
