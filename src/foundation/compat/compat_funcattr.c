/*
 * compat_funcattr.c — OpenCuda independent foundation: CUDA runtime
 *                   compatibility layer, SA-0162 (T-foundation-func-attr-
 *                   promote) func/attribute family PROMOTION (gate 801 →
 *                   real impl).
 *
 * WHAT THIS FILE IS
 * -----------------
 * The four promoted symbols of the SA-0159 T3 "function attributes /
 * occupancy" gate family (SA-0161 appendix A / OQ-A — the flash-attention
 * unblock; SA-0161 §2.3 measured the ONLY functional gap of the minimal LLM
 * path as cudaFuncSetAttribute → 801 → torch.AcceleratorError):
 *
 *   cudaFuncSetAttribute                            (cuda_runtime_api.h:4030)
 *   cudaFuncGetAttributes                           (cuda_runtime_api.h:3971)
 *   cudaOccupancyMaxActiveBlocksPerMultiprocessor   (cuda_runtime_api.h:4276)
 *   cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags
 *                                                   (cuda_runtime_api.h:4352)
 *
 * cudaKernelSetAttributeForDevice stays a gate (compat_gate.c): it consumes
 * a cudaKernel_t produced by cudaLibraryGetKernel (still gated) — promotion
 * needs the library family (SA-0163+ boundary). The symbols stay in the
 * 106-surface map (libcudart159.map UNCHANGED).
 *
 * Implementation chain (SA-0160 engine reuse — the taskbook's "物化句柄"):
 *
 *   func (host stub address, the registry key __cudaGetKernel/cudaLaunchKernel
 *   use — public doc: "pointer to a function that executes on the device",
 *   declared __global__; nvcc registration stores exactly this address)
 *     → compat160_reg_lookup_stub (registry: record fatbin + device name +
 *       function-node key; SA-0162 hash-accelerated — OQ-33)
 *     → compat160_materialize (SA-0160 engine: wrapper → container →
 *       ocrtModuleLoadData → ocrtGetFunction; two-level cache unchanged)
 *     → ocrt driver pass-through (SA-0162 pure additions):
 *       cuFuncGetAttribute / cuFuncSetAttribute /
 *       cuOccupancyMaxActiveBlocksPerMultiprocessor{,WithFlags}
 *       (base names — nm + cuda.h double-checked, ocrt_driver.h notes)
 *
 * Behavior matrix (BLACK-BOX OBSERVED on the official library, SA-0162
 * probe sa0162_funcattr_probe.cu, official side 2026-12-18 — the assembly
 * rules below are transcribed observations, not guesses):
 *
 *   - cudaFuncGetAttributes assembles struct cudaFuncAttributes from the
 *     driver's PER-ATTRIBUTE queries (public \sa link: ::cuFuncGetAttribute;
 *     probe D): every field == the driver query value (field↔attr mapping:
 *     sharedSizeBytes←1, constSizeBytes←2, localSizeBytes←3,
 *     maxThreadsPerBlock←0, numRegs←4, ptxVersion←5, binaryVersion←6,
 *     cacheModeCA←7, maxDynamicSharedSizeBytes←8,
 *     preferredShmemCarveout←9, clusterDimMustBeSet←10,
 *     requiredClusterWidth/Height/Depth←11/12/13,
 *     nonPortableClusterSizeAllowed←14,
 *     clusterSchedulingPolicyPreference←15 — note the struct order differs
 *     from the attr numbering for 14/15);
 *   - reserved[16]: the official does NOT touch it (caller bytes survive —
 *     probe P0: pre-filled 0xAA stayed 0xAA; unlike the
 *     cudaPointerAttributes.reserved ASLR case — different field, different
 *     behavior, observed separately);
 *   - all 16 driver attribute queries succeed for a registered kernel
 *     (probe D, both kernels) — the failure path below is therefore an
 *     unprobed edge (documented: first failing query → mapped error +
 *     sticky; partially-filled struct — the official's internal-failure
 *     behavior is unobservable and not guessed);
 *   - attr values pass through UNCHANGED: the runtime cudaFuncAttribute
 *     settable values 8..15 are numerically identical to the driver
 *     CU_FUNC_ATTRIBUTE_* 8..15 (driver_types.h:1787+ vs cuda.h enum —
 *     both read 2026-12-18); the driver owns validation (probe P2:
 *     read-only attr 0 → 1, negative value → 1, over-optin → 1,
 *     unknown attr 999 → 1, cluster attr (10,1) → 1 — all INVALID_VALUE,
 *     all recorded into sticky);
 *   - func resolution edges (probe P3, official): func == NULL → 98
 *     cudaErrorInvalidDeviceFunction; func = an existing-but-unregistered
 *     host address → 400 cudaErrorInvalidResourceHandle (the official
 *     doc's "does not exist → assumed cudaKernel_t and used as is" lands
 *     as the driver's handle rejection — mirrored by returning 400 on a
 *     registry miss); BOTH recorded into sticky;
 *   - every failure records into sticky; success leaves it clean (the
 *     official's standard failure model — probe P2/P3/P5 sticky columns);
 *   - occupancy is a driver pass-through (probe P5: values equal the
 *     driver's own cuOccupancy* answers — D vs P5 cross-check; garbage
 *     flags → the driver's ret + written numBlocks, passed through).
 *
 * Failure taxonomy (SA-0160 precedent): these are CHECKED entry points
 * (torch's C10_CUDA_CHECK pattern consumes the return — the flash gap was
 * exactly a checked 801 surfacing as AcceleratorError), so a resolution/
 * materialization failure returns the mapped error + sticky — NOT the loud
 * wall (the wall exists for value-DISCARDING stub paths; these are not).
 *
 * Thread model: SA-0158 pattern — compat_ensure() first (thread-safe lazy
 * init + per-thread context bind; the attribute/occupancy queries are
 * device-context-bound), failures recorded into the per-thread sticky slot.
 * The registry lookup + materialization caches carry their own locks
 * (compat_reg.c g_reg_mtx / compat_launch.c g_mat_mtx — lock ordering per
 * compat_launch.c: registry first, tables second, never held simultaneously
 * by this path: lookup completes before materialize starts).
 *
 * Clean-room note (AGENTS.md §2): official names/signatures/semantics
 * transcribed from public cuda_runtime_api.h + driver_types.h + cuda.h +
 * black-box observation of the official library's public behavior (the
 * differential probe above). No official userspace library implementation
 * referenced; driver access solely via ocrt.
 */
#include "ocrt.h"
#include "ocrt_compat.h"
#include "compat_internal.h"
#include "compat_gate_internal.h"

/* ---- driver CUfunction_attribute values used for the GetAttributes
 * assembly (public cuda.h enum — transcribed; the runtime struct fields
 * map 1:1 as observed, see the file header) -------------------------- */
#define FA162_CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK        0
#define FA162_CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES            1
#define FA162_CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES             2
#define FA162_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES             3
#define FA162_CU_FUNC_ATTRIBUTE_NUM_REGS                     4
#define FA162_CU_FUNC_ATTRIBUTE_PTX_VERSION                  5
#define FA162_CU_FUNC_ATTRIBUTE_BINARY_VERSION               6
#define FA162_CU_FUNC_ATTRIBUTE_CACHE_MODE_CA                7
#define FA162_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES 8
#define FA162_CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT 9
#define FA162_CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET     10
#define FA162_CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH       11
#define FA162_CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT      12
#define FA162_CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH       13
#define FA162_CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED 14
#define FA162_CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE 15

/* Resolve func (host stub address) → materialized driver function.
 * Returns cudaSuccess + *fn_out, or the cudaError the caller records
 * (edge semantics OBSERVED — file header; NULL → 98, registry miss → 400).
 * Materialization failure → mapped driver/ocrt error (checked-path model:
 * return, not wall — see the file header). */
static cudaError_t compat162_resolve(const void *func, ocrt_function *fn_out)
{
    const void *fatbin = NULL, *node = NULL;
    const char *name = NULL;
    cudaError_t e = compat_ensure();
    int r;

    if (e != cudaSuccess) return e;
    *fn_out = NULL;

    if (func == NULL) return cudaErrorInvalidDeviceFunction; /* 98 — probe P3 */

    /* registry: host stub address → (record fatbin, device name, node).
     * A miss mirrors the official's observed 400 for an existing-but-
     * unregistered address (probe P3: the official's "assume cudaKernel_t"
     * fallback lands as the driver's handle rejection). */
    if (!compat160_reg_lookup_stub(func, &fatbin, &name, &node))
        return cudaErrorInvalidResourceHandle; /* 400 — probe P3 */

    /* SA-0160 materialization engine (wrapper → container → driver module
     * → function; two-level cache; borrowed-pointer contract per the
     * accessors). */
    r = compat160_materialize(fatbin, node, name, fn_out);
    if (r != OCRT_SUCCESS) return compat_map_error(r);
    if (*fn_out == NULL) return cudaErrorInvalidResourceHandle;
    return cudaSuccess;
}

/* --------------------------------------------------------------------- */
/* cudaFuncSetAttribute (cuda_runtime_api.h:4030)                        */
/* --------------------------------------------------------------------- */
/* attr passes through unchanged (enum values 8..15 identical runtime/
 * driver — file header); the driver owns validation + stickying inputs.
 * Public doc return list: cudaSuccess / cudaErrorInvalidDeviceFunction /
 * cudaErrorInvalidValue — all reproduced via the observed matrix. */
cudaError_t cudaFuncSetAttribute(const void *func, int attr, int value)
{
    ocrt_function fn = NULL;
    cudaError_t e = compat162_resolve(func, &fn);
    ocrt_result r;

    if (e != cudaSuccess) { compat_record(e); return e; }

    r = ocrtFuncSetAttribute(fn, attr, value);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error((int)r);
        compat_record(e);
        return e;
    }
    return cudaSuccess;
}

/* --------------------------------------------------------------------- */
/* cudaFuncGetAttributes (cuda_runtime_api.h:3971)                       */
/* --------------------------------------------------------------------- */
/* Field-by-field driver assembly — the mapping is the OBSERVED official
 * behavior (probe P0/P0b/D: every field == the driver query value;
 * reserved[16] untouched). All 16 queries succeed for a registered kernel
 * (probe D); a failing query returns the mapped error (unprobed edge —
 * the official's internal-failure behavior is not observable; documented,
 * not guessed). Public doc return list: cudaSuccess /
 * cudaErrorInvalidDeviceFunction. */
cudaError_t cudaFuncGetAttributes(struct cudaFuncAttributes *attr,
                                  const void *func)
{
    ocrt_function fn = NULL;
    cudaError_t e = compat162_resolve(func, &fn);
    ocrt_result r;
    int v;

    if (e != cudaSuccess) { compat_record(e); return e; }

    /* size_t fields: the driver query writes an int (public cuda.h
     * signature); values are byte counts ≥ 0 — widened on assignment. */
    r = ocrtFuncGetAttribute(&v, FA162_CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn);
    if (r != OCRT_SUCCESS) { e = compat_map_error((int)r); compat_record(e); return e; }
    attr->sharedSizeBytes = (size_t)v;

    r = ocrtFuncGetAttribute(&v, FA162_CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, fn);
    if (r != OCRT_SUCCESS) { e = compat_map_error((int)r); compat_record(e); return e; }
    attr->constSizeBytes = (size_t)v;

    r = ocrtFuncGetAttribute(&v, FA162_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn);
    if (r != OCRT_SUCCESS) { e = compat_map_error((int)r); compat_record(e); return e; }
    attr->localSizeBytes = (size_t)v;

    r = ocrtFuncGetAttribute(&attr->maxThreadsPerBlock,
                             FA162_CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn);
    if (r != OCRT_SUCCESS) { e = compat_map_error((int)r); compat_record(e); return e; }

    r = ocrtFuncGetAttribute(&attr->numRegs, FA162_CU_FUNC_ATTRIBUTE_NUM_REGS, fn);
    if (r != OCRT_SUCCESS) { e = compat_map_error((int)r); compat_record(e); return e; }

    r = ocrtFuncGetAttribute(&attr->ptxVersion, FA162_CU_FUNC_ATTRIBUTE_PTX_VERSION, fn);
    if (r != OCRT_SUCCESS) { e = compat_map_error((int)r); compat_record(e); return e; }

    r = ocrtFuncGetAttribute(&attr->binaryVersion, FA162_CU_FUNC_ATTRIBUTE_BINARY_VERSION, fn);
    if (r != OCRT_SUCCESS) { e = compat_map_error((int)r); compat_record(e); return e; }

    r = ocrtFuncGetAttribute(&attr->cacheModeCA, FA162_CU_FUNC_ATTRIBUTE_CACHE_MODE_CA, fn);
    if (r != OCRT_SUCCESS) { e = compat_map_error((int)r); compat_record(e); return e; }

    r = ocrtFuncGetAttribute(&attr->maxDynamicSharedSizeBytes,
                             FA162_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn);
    if (r != OCRT_SUCCESS) { e = compat_map_error((int)r); compat_record(e); return e; }

    r = ocrtFuncGetAttribute(&attr->preferredShmemCarveout,
                             FA162_CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, fn);
    if (r != OCRT_SUCCESS) { e = compat_map_error((int)r); compat_record(e); return e; }

    r = ocrtFuncGetAttribute(&attr->clusterDimMustBeSet,
                             FA162_CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET, fn);
    if (r != OCRT_SUCCESS) { e = compat_map_error((int)r); compat_record(e); return e; }

    r = ocrtFuncGetAttribute(&attr->requiredClusterWidth,
                             FA162_CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH, fn);
    if (r != OCRT_SUCCESS) { e = compat_map_error((int)r); compat_record(e); return e; }

    r = ocrtFuncGetAttribute(&attr->requiredClusterHeight,
                             FA162_CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT, fn);
    if (r != OCRT_SUCCESS) { e = compat_map_error((int)r); compat_record(e); return e; }

    r = ocrtFuncGetAttribute(&attr->requiredClusterDepth,
                             FA162_CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH, fn);
    if (r != OCRT_SUCCESS) { e = compat_map_error((int)r); compat_record(e); return e; }

    /* NOTE the struct-order asymmetry (observed): nonPortable ← attr 14,
     * schedulingPolicy ← attr 15 (the struct lists them the other way —
     * driver_types.h:1663-1780 field order vs cuda.h enum values). */
    r = ocrtFuncGetAttribute(&attr->nonPortableClusterSizeAllowed,
                             FA162_CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, fn);
    if (r != OCRT_SUCCESS) { e = compat_map_error((int)r); compat_record(e); return e; }

    r = ocrtFuncGetAttribute(&attr->clusterSchedulingPolicyPreference,
                             FA162_CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE, fn);
    if (r != OCRT_SUCCESS) { e = compat_map_error((int)r); compat_record(e); return e; }

    /* reserved[16]: NOT touched — the official leaves caller bytes
     * (probe P0: 0xAA survived; file header). */
    return cudaSuccess;
}

/* --------------------------------------------------------------------- */
/* cudaOccupancyMaxActiveBlocksPerMultiprocessor{,WithFlags}             */
/* (cuda_runtime_api.h:4276 / :4352)                                     */
/* --------------------------------------------------------------------- */
/* Driver pass-through (public \sa links: ::cuOccupancy*); the driver owns
 * the calculation + validation (probe P5: runtime values == driver values;
 * blockSize=0 → 1 + sticky; garbage flags → the driver's ret + written
 * numBlocks — passed through). The WithFlags flags parameter is
 * unsigned int on BOTH sides (cuda.h:21673 — same width; pass-through). */
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        int *numBlocks, const void *func, int blockSize,
        size_t dynamicSMemSize)
{
    ocrt_function fn = NULL;
    cudaError_t e = compat162_resolve(func, &fn);
    ocrt_result r;

    if (e != cudaSuccess) { compat_record(e); return e; }

    r = ocrtOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, fn,
                                                      blockSize,
                                                      dynamicSMemSize);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error((int)r);
        compat_record(e);
        return e;
    }
    return cudaSuccess;
}

cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        int *numBlocks, const void *func, int blockSize,
        size_t dynamicSMemSize, unsigned int flags)
{
    ocrt_function fn = NULL;
    cudaError_t e = compat162_resolve(func, &fn);
    ocrt_result r;

    if (e != cudaSuccess) { compat_record(e); return e; }

    r = ocrtOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
            numBlocks, fn, blockSize, dynamicSMemSize, flags);
    if (r != OCRT_SUCCESS) {
        e = compat_map_error((int)r);
        compat_record(e);
        return e;
    }
    return cudaSuccess;
}
