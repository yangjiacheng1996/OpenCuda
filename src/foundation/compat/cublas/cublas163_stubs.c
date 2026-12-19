/*
 * cublas163_stubs.c — SA-0163 compat libcublas: EXISTENCE-FORCED stub tier.
 *
 * Why this file exists (measured, SA-0163 battery run 1): CPython dlopens
 * extension modules with RTLD_NOW (sys.getdlopenflags() == 2 — the SAME
 * fact that forced the 106-symbol libcudart surface, libcudart159.map
 * notes), so EVERY cublas symbol libtorch_cuda references must EXIST in
 * the preload pair at dlopen time — even the ones the GEMM family never
 * calls (the first compat run died at: undefined symbol
 * cublasSgetrfBatched, version libcublas.so.13).
 *
 * Tier model (SA-0159 precedent: "existence forced; BEHAVIOR is tiered"):
 *   - REAL tier  = the Stage-1-traced hot set (cublas163_classic.c) —
 *     true computation on the inherited kernels via ocrt;
 *   - STUB tier  = this file: the remaining referenced symbols (linalg
 *     geqrf/getrf/getrs/gels, trsm, gemv, dot families — torch.linalg /
 *     triangular-solve paths, OUTSIDE the traced matmul family) return
 *     CUBLAS_STATUS_NOT_SUPPORTED (15) — LOUD and honest, never silent,
 *     never approximated. A consumer that calls one gets a visible error
 *     (torch raises), which is the correct behavior for an unimplemented
 *     surface (SA-0160 failure taxonomy: checked entry points map errors).
 *
 * ABI note (why a (void) stub is safe for ANY cublas signature): x86-64
 * SysV — the caller places the first six integer args in registers and the
 * rest on the stack; this stub reads NOTHING and returns 15 in eax. The
 * caller's argument setup is simply ignored. (Recorded design note — the
 * signatures themselves are transcribed in cublas_api.h when SA-0164
 * promotes a family to the real tier.)
 *
 * Red line: no official header, no dl*, no forward — pure status returns.
 */
#include "cublas163_types.h"

#define C163_STUB(name)                                                     \
    cublasStatus_t name(void) { return C163_STATUS_NOT_SUPPORTED; }

/* ---- C (complex fp32) family — torch.linalg / trsm / gemv / dot ---------- */
C163_STUB(cublasCdotc_v2)
C163_STUB(cublasCdotu_v2)
C163_STUB(cublasCgelsBatched)
C163_STUB(cublasCgemmStridedBatched)
C163_STUB(cublasCgemm_v2)
C163_STUB(cublasCgemv_v2)
C163_STUB(cublasCgeqrfBatched)
C163_STUB(cublasCgetrfBatched)
C163_STUB(cublasCgetrsBatched)
C163_STUB(cublasCtrsmBatched)
C163_STUB(cublasCtrsm_v2)

/* ---- D (fp64) family ------------------------------------------------------ */
C163_STUB(cublasDdot_v2)
C163_STUB(cublasDgelsBatched)
C163_STUB(cublasDgemmStridedBatched)
C163_STUB(cublasDgemm_v2)
C163_STUB(cublasDgemv_v2)
C163_STUB(cublasDgeqrfBatched)
C163_STUB(cublasDgetrfBatched)
C163_STUB(cublasDgetrsBatched)
C163_STUB(cublasDtrsmBatched)
C163_STUB(cublasDtrsm_v2)

/* ---- S (fp32) family — the non-GEMM remainder --------------------------- */
C163_STUB(cublasSdot_v2)
C163_STUB(cublasSgelsBatched)
C163_STUB(cublasSgemv_v2)
C163_STUB(cublasSgeqrfBatched)
C163_STUB(cublasSgetrfBatched)
C163_STUB(cublasSgetrsBatched)
/* SA-0174 PROMOTION (gray-zone, reported to PM): cublasStrsmBatched and
 * cublasStrsm_v2 were stubbed HERE (SA-0163 tier) but torch's
 * solve_triangular -> at::cuda::blas::trsmBatched -> cublasStrsmBatched hit
 * the stub's NOT_SUPPORTED at RUNTIME (after the SA-0174 dlopen gap fill
 * resolved the whole torch linalg stack).  The fp32 triangular solve is now
 * REAL in cublas174_trsm.c (OWN clean-room substitution kernel), so these two
 * stub lines are REMOVED (duplicate-definition avoidance).  This is the
 * stub->real promotion the SA-0163 tier was designed for (this file's header:
 * "when SA-0164 promotes a family to the real tier"; OQ-42).  NO real-tier
 * symbol's behaviour changes; the default GEMM path is untouched.  The D/C/Z
 * trsm families (fp64/complex) stay stubbed — recorded boundary (torch's fp32
 * solve_triangular does not touch them). */

/* ---- Z (complex fp64) family ---------------------------------------------- */
C163_STUB(cublasZdotc_v2)
C163_STUB(cublasZdotu_v2)
C163_STUB(cublasZgelsBatched)
C163_STUB(cublasZgemmStridedBatched)
C163_STUB(cublasZgemm_v2)
C163_STUB(cublasZgemv_v2)
C163_STUB(cublasZgeqrfBatched)
C163_STUB(cublasZgetrfBatched)
C163_STUB(cublasZgetrsBatched)
C163_STUB(cublasZtrsmBatched)
C163_STUB(cublasZtrsm_v2)

/* ---- mixed -------------------------------------------------------------- */
C163_STUB(cublasDotEx)
