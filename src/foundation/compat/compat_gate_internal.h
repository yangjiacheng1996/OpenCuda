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

#endif /* OCRT_COMPAT_GATE_INTERNAL_H */
