/*
 * cublas174_gap.c — SA-0174 compat libcublas: cusolver coexistence gap fill.
 *
 * WHY THIS FILE EXISTS (SA-0166 §2.2 gap, re-derived + corrected in SA-0174):
 *   The official libcusolver.so.12 references cublas symbols that torch's
 *   solve_triangular path needs at dlopen time (CPython dlopens extension
 *   modules with RTLD_NOW — every reference must resolve, SA-0163 stub-tier
 *   fact). nm read-only structure observation (public symbol names only):
 *     - 130 DISTINCT cublas* undefined refs (128 @libcublas.so.13 + 2
 *       @libcublasLt.so.13).  NOTE: the SA-0166 "132" token list contained
 *       TWO nm-extraction artifacts — the bare substrings "cublas" and
 *       "cublasLt" taken from the version strings "@libcublas.so.13" /
 *       "@libcublasLt.so.13" (readelf --dyn-syms confirms NO literal symbol
 *       of either name exists).  True distinct refs = 130.
 *     - Our compat surface (libcublas163.map, 58 exports) satisfied 28;
 *       102 were MISSING -> cusolver dlopen FAILED -> torch raised ->
 *       Qwen3.5 chunked prefill BLOCKED (CHUNKED-BLOCKED, SA-0166 r6b).
 *   This file closes the 102-symbol gap in two tiers:
 *
 *   TIER A — config-family setters WITH public signatures (cublas_api.h),
 *            real but simple (validate + record + SUCCESS):
 *     - cublasSetAtomicsMode      (cublas_api.h:268; enum :118)
 *     - cublasSetEmulationStrategy(cublas_api.h:281; enum :~225-233)
 *     Honesty note: our kernels carry NO atomics-mode- or
 *     emulation-mode-dependent path (deterministic true-fp32 / WMMA fp32-acc;
 *     SA-0163/0170), so the recorded mode is BEHAVIORALLY MOOT — the same
 *     pattern as cublasSetSmCountTarget (stored, dispatch ignores it,
 *     cublas163_classic.c).  We accept the request, record it, and return
 *     SUCCESS; nothing is silently approximated because there is no
 *     atomic/emulation variant to approximate.
 *
 *   TIER B — the remaining 100 symbols: EXISTENCE-FORCED stub tier with an
 *            env-gated discovery trace.  All return
 *            CUBLAS_STATUS_NOT_SUPPORTED (15) — LOUD and honest (SA-0159/0163
 *            tier model: a consumer that calls one gets a visible error).
 *            With OCRT_C163_STUB_TRACE=1 the FIRST call of each stub prints
 *            one stderr line naming it — this is the discovery instrument
 *            for the Edison iteration (stub -> expose which symbols cusolver
 *            ACTUALLY calls in the solve_triangular path -> promote those to
 *            the real tier in a follow-up step).  Default (env unset) = the
 *            plain (void) stub: byte-identical behaviour to the SA-0163 stub
 *            tier (no output, status 15).
 *
 *            Two Tier-B members are NOT plain "config no-ops" and are called
 *            out here for honesty:
 *              - cublasSetMatrixAsync (cublas_api.h:359) is a DATA-MOVEMENT
 *                utility (strided device->device matrix copy), not a mode
 *                setter — a silent no-op would SKIP the copy (wrong data), so
 *                it stays a loud stub until a real strided copy is implemented.
 *              - cublasSetEnvironmentMode has NO public declaration in the
 *                CUDA 13.0.88 headers (nm-observed only) — no signature can be
 *                transcribed with a citation, so it stays a loud stub; a real
 *                implementation would be signature-guessing (recorded
 *                boundary).
 *
 * ABI note (why a (void) stub is safe for ANY cublas signature): x86-64 SysV
 *   — the caller places the first six integer/pointer args in registers and
 *   the rest on the stack; this stub reads NOTHING and returns 15 in eax.
 *   The caller's argument setup is simply ignored.  (Same design note as
 *   cublas163_stubs.c; signatures are transcribed from cublas_api.h when a
 *   family is promoted to the real tier.)
 *
 * CLEAN ROOM (red line §2 / taskbook SA-0174 §二.1): symbol names = public
 *   cublas headers (cublas_api.h) + nm/readelf read-only structure
 *   observation; the no-op/stub/record implementations are OURS.  No official
 *   implementation was observed, decompiled, or extracted.  No dl*, no
 *   forward layer, no official CUDA header include (the compat build gets NO
 *   CUDA include path — types are transcribed below with citations).
 */
#include "cublas163_internal.h"

#include <stdio.h>
#include <stdlib.h>

/* ---- transcribed public enums (cublas_api.h) -------------------------------- */

/* cublasAtomicsMode_t (cublas_api.h:118) */
typedef enum {
    C163_ATOMICS_NOT_ALLOWED = 0,
    C163_ATOMICS_ALLOWED     = 1
} c163_atomics_mode_t;

/* cublasEmulationStrategy_t (cublas_api.h:~225-233) */
typedef enum {
    C163_EMULATION_STRATEGY_DEFAULT     = 0,
    C163_EMULATION_STRATEGY_PERFORMANT  = 1,
    C163_EMULATION_STRATEGY_EAGER       = 2
} c163_emulation_strategy_t;

/* ---- discovery trace gate (env-gated; SA-0167/0170 benign-race pattern) ----
 * OCRT_C163_STUB_TRACE=1 -> first call of each Tier-B stub prints one stderr
 * line naming it.  Default off -> byte-identical to the plain SA-0163 stub
 * (no output; status 15).  Single int; every thread computes the same value —
 * no torn state. */
static int c163_gap_trace_on(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("OCRT_C163_STUB_TRACE");
        v = (e && e[0] == '1') ? 1 : 0;
    }
    return v;
}

/* ---- Tier A: config-family record (file-static, keyed by handle pointer;
 * keeps the change ADDITIVE — no field added to the existing handle struct,
 * no existing symbol's behaviour touched) ------------------------------------ */
#define C163_GAP_REC_MAX 16
struct c163_gap_rec {
    void *handle;
    int   kind;          /* 0 = atomics, 1 = emulation */
    int   value;
};
static struct c163_gap_rec g_gap_rec[C163_GAP_REC_MAX];
static int g_gap_rec_n = 0;

static void c163_gap_record(void *handle, int kind, int value) {
    /* best-effort record for debugging; bounded table, overwrite-oldest.
     * No lock: a benign data race on a debug record is acceptable (the
     * record is NOT read on any compute path). */
    int i;
    for (i = 0; i < g_gap_rec_n; ++i) {
        if (g_gap_rec[i].handle == handle) {
            g_gap_rec[i].kind  = kind;
            g_gap_rec[i].value = value;
            return;
        }
    }
    if (g_gap_rec_n < C163_GAP_REC_MAX) {
        g_gap_rec[g_gap_rec_n].handle = handle;
        g_gap_rec[g_gap_rec_n].kind   = kind;
        g_gap_rec[g_gap_rec_n].value  = value;
        g_gap_rec_n++;
    }
}

/* Tier A signatures (transcribed from cublas_api.h — see citations above). */
cublasStatus_t cublasSetAtomicsMode(cublasHandle_t handle,
                                    c163_atomics_mode_t mode) {
    if (!c163_handle_validate(handle)) {
        return C163_STATUS_INVALID_VALUE;
    }
    c163_gap_record(handle, 0, (int)mode);
    return C163_STATUS_SUCCESS;   /* behaviourally moot — see file header */
}

cublasStatus_t cublasSetEmulationStrategy(
        cublasHandle_t handle, c163_emulation_strategy_t strategy) {
    if (!c163_handle_validate(handle)) {
        return C163_STATUS_INVALID_VALUE;
    }
    c163_gap_record(handle, 1, (int)strategy);
    return C163_STATUS_SUCCESS;   /* behaviourally moot — see file header */
}

/* ---- Tier B: existence-forced stub tier (100 symbols) ----------------------
 * Each returns NOT_SUPPORTED; with the trace env on, the first call names the
 * symbol on stderr (discovery instrument).  (void) signature = ABI-safe for
 * any cublas prototype (x86-64 SysV; see file header). */
#define C163_GAP_STUB(name)                                                    \
    cublasStatus_t name(void) {                                               \
        static int notified_ = 0;                                             \
        if (!notified_ && c163_gap_trace_on()) {                              \
            notified_ = 1;                                                    \
            fprintf(stderr, "OCRT-C163-GAP-STUB-CALLED %s\n", #name);         \
        }                                                                      \
        return C163_STATUS_NOT_SUPPORTED;                                      \
    }

/* -- C (complex fp32) family (23) -- */
C163_GAP_STUB(cublasCaxpy_v2)
C163_GAP_STUB(cublasCcopy_v2_64)
C163_GAP_STUB(cublasCdgmm)
C163_GAP_STUB(cublasCgeam_64)
C163_GAP_STUB(cublasCgemmStridedBatched_64)
C163_GAP_STUB(cublasCgemm_v2_64)
C163_GAP_STUB(cublasCgemvStridedBatched_64)
C163_GAP_STUB(cublasCgemv_v2_64)
C163_GAP_STUB(cublasCgerc_v2_64)
C163_GAP_STUB(cublasCgeru_v2_64)
C163_GAP_STUB(cublasChemm_v2_64)
C163_GAP_STUB(cublasChemv_v2_64)
C163_GAP_STUB(cublasCher2k_v2_64)
C163_GAP_STUB(cublasCherk_v2)
C163_GAP_STUB(cublasCscal_v2_64)
C163_GAP_STUB(cublasCsrot_v2_64)
C163_GAP_STUB(cublasCsscal_v2_64)
C163_GAP_STUB(cublasCswap_v2_64)
C163_GAP_STUB(cublasCsyrkx)
C163_GAP_STUB(cublasCtrmm_v2_64)
C163_GAP_STUB(cublasCtrmv_v2_64)
C163_GAP_STUB(cublasCtrsm_v2_64)
C163_GAP_STUB(cublasCtrsv_v2)

/* -- D (fp64) family (25) -- */
C163_GAP_STUB(cublasDaxpy_v2)
C163_GAP_STUB(cublasDcopy_v2_64)
C163_GAP_STUB(cublasDdgmm)
C163_GAP_STUB(cublasDgeam_64)
C163_GAP_STUB(cublasDgemmStridedBatched_64)
C163_GAP_STUB(cublasDgemm_v2_64)
C163_GAP_STUB(cublasDgemvStridedBatched_64)
C163_GAP_STUB(cublasDgemv_v2_64)
C163_GAP_STUB(cublasDger_v2)
C163_GAP_STUB(cublasDger_v2_64)
C163_GAP_STUB(cublasDnrm2_v2)
C163_GAP_STUB(cublasDrot_v2_64)
C163_GAP_STUB(cublasDscal_v2)
C163_GAP_STUB(cublasDscal_v2_64)
C163_GAP_STUB(cublasDswap_v2_64)
C163_GAP_STUB(cublasDsymm_v2_64)
C163_GAP_STUB(cublasDsymv_v2_64)
C163_GAP_STUB(cublasDsyr2k_v2_64)
C163_GAP_STUB(cublasDsyrk_v2)
C163_GAP_STUB(cublasDsyrkx)
C163_GAP_STUB(cublasDtrmm_v2_64)
C163_GAP_STUB(cublasDtrmv_v2_64)
C163_GAP_STUB(cublasDtrsm_v2_64)
C163_GAP_STUB(cublasDtrsv_v2)
C163_GAP_STUB(cublasDznrm2_v2)

/* -- I (index-returning amax) family (4) -- */
C163_GAP_STUB(cublasIcamax_v2)
C163_GAP_STUB(cublasIdamax_v2)
C163_GAP_STUB(cublasIsamax_v2)
C163_GAP_STUB(cublasIzamax_v2)

/* -- S (fp32) family (23) -- */
C163_GAP_STUB(cublasSaxpy_v2)
C163_GAP_STUB(cublasScnrm2_v2)
C163_GAP_STUB(cublasScopy_v2_64)
C163_GAP_STUB(cublasSdgmm)
C163_GAP_STUB(cublasSgeam_64)
C163_GAP_STUB(cublasSgemmStridedBatched_64)
C163_GAP_STUB(cublasSgemm_v2_64)
C163_GAP_STUB(cublasSgemvStridedBatched_64)
C163_GAP_STUB(cublasSgemv_v2_64)
C163_GAP_STUB(cublasSger_v2_64)
C163_GAP_STUB(cublasSnrm2_v2)
C163_GAP_STUB(cublasSrot_v2_64)
C163_GAP_STUB(cublasSscal_v2_64)
C163_GAP_STUB(cublasSswap_v2_64)
C163_GAP_STUB(cublasSsymm_v2_64)
C163_GAP_STUB(cublasSsymv_v2_64)
C163_GAP_STUB(cublasSsyr2k_v2_64)
C163_GAP_STUB(cublasSsyrk_v2)
C163_GAP_STUB(cublasSsyrkx)
C163_GAP_STUB(cublasStrmm_v2_64)
C163_GAP_STUB(cublasStrmv_v2_64)
C163_GAP_STUB(cublasStrsm_v2_64)
C163_GAP_STUB(cublasStrsv_v2)

/* -- Z (complex fp64) family (23) -- */
C163_GAP_STUB(cublasZaxpy_v2)
C163_GAP_STUB(cublasZcopy_v2_64)
C163_GAP_STUB(cublasZdgmm)
C163_GAP_STUB(cublasZdrot_v2_64)
C163_GAP_STUB(cublasZdscal_v2_64)
C163_GAP_STUB(cublasZgeam_64)
C163_GAP_STUB(cublasZgemmStridedBatched_64)
C163_GAP_STUB(cublasZgemm_v2_64)
C163_GAP_STUB(cublasZgemvStridedBatched_64)
C163_GAP_STUB(cublasZgemv_v2_64)
C163_GAP_STUB(cublasZgerc_v2_64)
C163_GAP_STUB(cublasZgeru_v2_64)
C163_GAP_STUB(cublasZhemm_v2_64)
C163_GAP_STUB(cublasZhemv_v2_64)
C163_GAP_STUB(cublasZher2k_v2_64)
C163_GAP_STUB(cublasZherk_v2)
C163_GAP_STUB(cublasZscal_v2_64)
C163_GAP_STUB(cublasZswap_v2_64)
C163_GAP_STUB(cublasZsyrkx)
C163_GAP_STUB(cublasZtrmm_v2_64)
C163_GAP_STUB(cublasZtrmv_v2_64)
C163_GAP_STUB(cublasZtrsm_v2_64)
C163_GAP_STUB(cublasZtrsv_v2)

/* -- config/data-movement members kept as loud stubs (2) -- */
C163_GAP_STUB(cublasSetMatrixAsync)       /* data movement — not a no-op */
C163_GAP_STUB(cublasSetEnvironmentMode)   /* no public signature — boundary */

/* Cusolver-gap Tier B total = 23 + 25 + 4 + 23 + 23 + 2 = 100.  With the
 * 2 Tier-A config setters above, THIS section covers the 102 cusolver-gap
 * symbols.  The libtorch_cuda_linalg gap (87 more real C cublas symbols —
 * see the next section) is a SEPARATE, later-discovered layer: torch's
 * solve_triangular dlopens libtorch_cuda_linalg.so, whose own 135 cublas
 * refs must also resolve (SA-0174 discovery; SA-0166 grounding had scoped
 * the gap to cusolver only). */
/* ---- SA-0174 libtorch_cuda_linalg gap (87 real C cublas symbols) ----
 * torch.linalg.solve_triangular dlopens libtorch_cuda_linalg.so (torch's
 * linalg extension; DT_NEEDED libcusolver + libcublas + libcusparse).  Its
 * 135 real C cublas refs (@libcublas.so.13) must ALL resolve at RTLD_NOW
 * dlopen — 48 were satisfied by the SA-0163 surface + the cusolver gap fill,
 * these 87 close the rest.  (The 21 Itanium-mangled _Z refs in the same
 * library — at::cuda::blas::trsm/getrs/gels/geqrf wrappers — carry NO
 * libcublas version tag and resolve from libtorch_cuda.so; correctly out
 * of scope.)  Same tier model: existence-forced stubs, NOT_SUPPORTED,
 * env-gated discovery trace.  Extension = ADD symbols only. */
C163_GAP_STUB(cublasCcopy_v2)
C163_GAP_STUB(cublasCgemmBatched)
C163_GAP_STUB(cublasCgerc_v2)
C163_GAP_STUB(cublasCgeru_v2)
C163_GAP_STUB(cublasChemm_v2)
C163_GAP_STUB(cublasChemv_v2)
C163_GAP_STUB(cublasCher2_v2)
C163_GAP_STUB(cublasCher2k_v2)
C163_GAP_STUB(cublasCher_v2)
C163_GAP_STUB(cublasCrot_v2)
C163_GAP_STUB(cublasCrotg_v2)
C163_GAP_STUB(cublasCscal_v2)
C163_GAP_STUB(cublasCsrot_v2)
C163_GAP_STUB(cublasCsscal_v2)
C163_GAP_STUB(cublasCswap_v2)
C163_GAP_STUB(cublasCsymm_v2)
C163_GAP_STUB(cublasCsymv_v2)
C163_GAP_STUB(cublasCsyr2_v2)
C163_GAP_STUB(cublasCsyr2k_v2)
C163_GAP_STUB(cublasCsyr_v2)
C163_GAP_STUB(cublasCsyrk_v2)
C163_GAP_STUB(cublasCtrmm_v2)
C163_GAP_STUB(cublasCtrmv_v2)
C163_GAP_STUB(cublasDasum_v2)
C163_GAP_STUB(cublasDcopy_v2)
C163_GAP_STUB(cublasDgemmBatched)
C163_GAP_STUB(cublasDrot_v2)
C163_GAP_STUB(cublasDrotg_v2)
C163_GAP_STUB(cublasDrotm_v2)
C163_GAP_STUB(cublasDrotmg_v2)
C163_GAP_STUB(cublasDswap_v2)
C163_GAP_STUB(cublasDsymm_v2)
C163_GAP_STUB(cublasDsymv_v2)
C163_GAP_STUB(cublasDsyr2_v2)
C163_GAP_STUB(cublasDsyr2k_v2)
C163_GAP_STUB(cublasDsyr_v2)
C163_GAP_STUB(cublasDtrmm_v2)
C163_GAP_STUB(cublasDtrmv_v2)
C163_GAP_STUB(cublasDzasum_v2)
C163_GAP_STUB(cublasGetMatrixAsync)
C163_GAP_STUB(cublasGetVectorAsync)
C163_GAP_STUB(cublasIcamin_v2)
C163_GAP_STUB(cublasIdamin_v2)
C163_GAP_STUB(cublasIsamin_v2)
C163_GAP_STUB(cublasIzamin_v2)
C163_GAP_STUB(cublasSasum_v2)
C163_GAP_STUB(cublasScasum_v2)
C163_GAP_STUB(cublasScopy_v2)
C163_GAP_STUB(cublasSetVectorAsync)
C163_GAP_STUB(cublasSgemmBatched)
C163_GAP_STUB(cublasSger_v2)
C163_GAP_STUB(cublasSrot_v2)
C163_GAP_STUB(cublasSrotg_v2)
C163_GAP_STUB(cublasSrotm_v2)
C163_GAP_STUB(cublasSrotmg_v2)
C163_GAP_STUB(cublasSscal_v2)
C163_GAP_STUB(cublasSswap_v2)
C163_GAP_STUB(cublasSsymm_v2)
C163_GAP_STUB(cublasSsymv_v2)
C163_GAP_STUB(cublasSsyr2_v2)
C163_GAP_STUB(cublasSsyr2k_v2)
C163_GAP_STUB(cublasSsyr_v2)
C163_GAP_STUB(cublasStrmm_v2)
C163_GAP_STUB(cublasStrmv_v2)
C163_GAP_STUB(cublasZcopy_v2)
C163_GAP_STUB(cublasZdrot_v2)
C163_GAP_STUB(cublasZdscal_v2)
C163_GAP_STUB(cublasZgemmBatched)
C163_GAP_STUB(cublasZgerc_v2)
C163_GAP_STUB(cublasZgeru_v2)
C163_GAP_STUB(cublasZhemm_v2)
C163_GAP_STUB(cublasZhemv_v2)
C163_GAP_STUB(cublasZher2_v2)
C163_GAP_STUB(cublasZher2k_v2)
C163_GAP_STUB(cublasZher_v2)
C163_GAP_STUB(cublasZrot_v2)
C163_GAP_STUB(cublasZrotg_v2)
C163_GAP_STUB(cublasZscal_v2)
C163_GAP_STUB(cublasZswap_v2)
C163_GAP_STUB(cublasZsymm_v2)
C163_GAP_STUB(cublasZsymv_v2)
C163_GAP_STUB(cublasZsyr2_v2)
C163_GAP_STUB(cublasZsyr2k_v2)
C163_GAP_STUB(cublasZsyr_v2)
C163_GAP_STUB(cublasZsyrk_v2)
C163_GAP_STUB(cublasZtrmm_v2)
C163_GAP_STUB(cublasZtrmv_v2)
