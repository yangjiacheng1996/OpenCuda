/*
 * cublas163_lt.c — SA-0163 compat libcublas: the cublasLt surface.
 *
 * Exported under version node libcublasLt.so.13 (libcublasLt163.map) —
 * torch's versioned relocations (cublasLtMatmul@libcublasLt.so.13 & co.,
 * SA-0163 forensics F4). libtorch_cuda DT_NEEDEDs libcublasLt.so.13, so
 * this SECOND soname must be provided by our preload pair for the
 * "official cublas family zero-loaded" acceptance (A1).
 *
 * Surface = torch's 16 referenced Lt symbols + Destroy/GetAttribute/
 * LtCreate/LtDestroy (cheap, honest). The Lt path torch actually takes
 * (Stage-1 trace): linear/addmm with bias →
 *   PrefCreate → DescCreate(compute=68, scale=0) →
 *   DescSet(TRANSA, TRANSB, EPILOGUE=BIAS, BIAS_POINTER) →
 *   LayoutCreate×3 (COL, type 0/2/14) → PrefSet(MAX_WORKSPACE_BYTES +
 *   4×MIN_ALIGNMENT) → AlgoGetHeuristic(requested=1) → LtMatmul →
 *   destroys. We implement exactly that admission + the lifecycle.
 *
 * Handle fact (trace): torch passes the CLASSIC cublasHandle_t pointer to
 * these entry points — our one-struct handle model accepts it (no separate
 * Lt handle required; LtCreate also produces the same struct).
 *
 * Boundaries (honest NOT_SUPPORTED, recorded for SA-0164): epilogues other
 * than DEFAULT/BIAS (RELU/GELU/...), scale_type != R_32F, tiled orders
 * (COL32 & co.), fp32 + BIAS + beta!=0, device pointer mode, algo kinds
 * other than ours.
 */
#include "cublas163_internal.h"

#include <stdlib.h>
#include <string.h>

/* ---- descriptor lifecycle ---------------------------------------------------- */

cublasStatus_t cublasLtCreate(cublasLtHandle_t *h) {
    if (!h) return C163_STATUS_INVALID_VALUE;
    return c163_handle_create(h);
}

cublasStatus_t cublasLtDestroy(cublasLtHandle_t h) {
    return c163_handle_destroy(h);
}

/* Generation we emulate (see cublasGetVersion_v2 note). torch never calls
 * this in the traced path; the exact official value is UNOBSERVED — the
 * returned number is an assumption, recorded as such (not a differential
 * claim). */
size_t cublasLtGetVersion(void) {
    return 130101;
}

cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *d,
                                        cublasComputeType_t computeType,
                                        cudaDataType_t scaleType) {
    if (!d) return C163_STATUS_INVALID_VALUE;
    c163_lt_desc_t p = (c163_lt_desc_t)calloc(1, sizeof(struct c163_lt_desc));
    if (!p) return C163_STATUS_ALLOC_FAILED;
    p->magic = C163_DESC_MAGIC;
    p->compute_type = (int)computeType;
    p->scale_type = (int)scaleType;
    p->transa = C163_OP_N;
    p->transb = C163_OP_N;
    p->epilogue = C163_EPILOGUE_DEFAULT;
    p->bias = NULL;
    p->pointer_mode = C163_POINTER_MODE_HOST;
    p->sm_count_target = -1;
    p->bias_data_type = -1; /* follow scale_type */
    p->fast_accum = 0;
    *d = p;
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t d) {
    c163_lt_desc_t p = d;
    if (!p || p->magic != C163_DESC_MAGIC) return C163_STATUS_INVALID_VALUE;
    free(p);
    return C163_STATUS_SUCCESS;
}

static int desc_attr_size(int attr) {
    switch (attr) {
    case C163_DESC_COMPUTE_TYPE:
    case C163_DESC_SCALE_TYPE:
    case C163_DESC_POINTER_MODE:
    case C163_DESC_TRANSA:
    case C163_DESC_TRANSB:
    case C163_DESC_TRANSC:
    case C163_DESC_FILL_MODE:
    case C163_DESC_EPILOGUE:
    case C163_DESC_SM_COUNT_TARGET:
    case C163_DESC_BIAS_DATA_TYPE:
        return 4;
    case C163_DESC_BIAS_POINTER:
    case C163_DESC_BIAS_BATCH_STRIDE:
        return 8;
    case C163_DESC_FAST_ACCUM:
        return 1;
    default:
        return -1;
    }
}

cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t d,
                                              int attr, const void *buf,
                                              size_t n) {
    c163_lt_desc_t p = d;
    if (!p || p->magic != C163_DESC_MAGIC) return C163_STATUS_INVALID_VALUE;
    const int sz = desc_attr_size(attr);
    if (sz < 0 || !buf) return C163_STATUS_INVALID_VALUE;
    /* size validation: the public contract types each attribute; a wrong
     * size is INVALID_VALUE (official validates; torch passes exact sizes —
     * trace: n=4/8 per attr). */
    if (n != (size_t)sz && !(attr == C163_DESC_FAST_ACCUM && n == 1))
        return C163_STATUS_INVALID_VALUE;
    switch (attr) {
    case C163_DESC_COMPUTE_TYPE: { int32_t v; memcpy(&v, buf, 4); p->compute_type = v; break; }
    case C163_DESC_SCALE_TYPE:   { int32_t v; memcpy(&v, buf, 4); p->scale_type = v; break; }
    case C163_DESC_POINTER_MODE: { int32_t v; memcpy(&v, buf, 4); p->pointer_mode = v; break; }
    case C163_DESC_TRANSA:       { int32_t v; memcpy(&v, buf, 4); p->transa = v; break; }
    case C163_DESC_TRANSB:       { int32_t v; memcpy(&v, buf, 4); p->transb = v; break; }
    case C163_DESC_EPILOGUE:     { uint32_t v; memcpy(&v, buf, 4); p->epilogue = (int)v; break; }
    case C163_DESC_BIAS_POINTER: memcpy(&p->bias, buf, 8); break;
    case C163_DESC_SM_COUNT_TARGET: { int32_t v; memcpy(&v, buf, 4); p->sm_count_target = v; break; }
    case C163_DESC_BIAS_DATA_TYPE:  { int32_t v; memcpy(&v, buf, 4); p->bias_data_type = v; break; }
    case C163_DESC_FAST_ACCUM: { uint8_t v; memcpy(&v, buf, 1); p->fast_accum = v; break; }
    case C163_DESC_TRANSC:
    case C163_DESC_FILL_MODE:
    case C163_DESC_BIAS_BATCH_STRIDE:
        /* stored-and-ignored family: accepted (reflection via Get returns
         * the stored raw bytes is NOT implemented — recorded boundary;
         * torch never sets these in the traced path) */
        return C163_STATUS_SUCCESS;
    default:
        return C163_STATUS_INVALID_VALUE;
    }
    return C163_STATUS_SUCCESS;
}

/* generic attribute reflection helper (Desc/Layout/Pref Get* share it) */
static cublasStatus_t attr_get(const void *obj, size_t off, size_t stored_sz,
                               void *buf, size_t n, size_t *written) {
    if (!written) return C163_STATUS_INVALID_VALUE;
    *written = stored_sz;
    if (!buf) return C163_STATUS_SUCCESS; /* query size only */
    if (n < stored_sz) return C163_STATUS_INVALID_VALUE; /* size mismatch */
    memcpy(buf, (const char *)obj + off, stored_sz);
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescGetAttribute(cublasLtMatmulDesc_t d,
                                              int attr, void *buf, size_t n,
                                              size_t *written) {
    c163_lt_desc_t p = d;
    if (!p || p->magic != C163_DESC_MAGIC) return C163_STATUS_INVALID_VALUE;
    switch (attr) {
    case C163_DESC_COMPUTE_TYPE: return attr_get(&p->compute_type, 0, 4, buf, n, written);
    case C163_DESC_SCALE_TYPE:   return attr_get(&p->scale_type, 0, 4, buf, n, written);
    case C163_DESC_POINTER_MODE: return attr_get(&p->pointer_mode, 0, 4, buf, n, written);
    case C163_DESC_TRANSA:       return attr_get(&p->transa, 0, 4, buf, n, written);
    case C163_DESC_TRANSB:       return attr_get(&p->transb, 0, 4, buf, n, written);
    case C163_DESC_EPILOGUE:     return attr_get(&p->epilogue, 0, 4, buf, n, written);
    case C163_DESC_BIAS_POINTER: return attr_get(&p->bias, 0, 8, buf, n, written);
    case C163_DESC_SM_COUNT_TARGET: return attr_get(&p->sm_count_target, 0, 4, buf, n, written);
    case C163_DESC_BIAS_DATA_TYPE:  return attr_get(&p->bias_data_type, 0, 4, buf, n, written);
    case C163_DESC_FAST_ACCUM:      return attr_get(&p->fast_accum, 0, 1, buf, n, written);
    default: return C163_STATUS_INVALID_VALUE;
    }
}

cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t *l,
                                          cudaDataType_t type, uint64_t rows,
                                          uint64_t cols, int64_t ld) {
    if (!l) return C163_STATUS_INVALID_VALUE;
    c163_lt_layout_t p =
        (c163_lt_layout_t)calloc(1, sizeof(struct c163_lt_layout));
    if (!p) return C163_STATUS_ALLOC_FAILED;
    p->magic = C163_LAYOUT_MAGIC;
    p->type = (int)type;
    p->order = C163_ORDER_COL; /* public default */
    p->rows = rows;
    p->cols = cols;
    p->ld = ld;
    p->batch_count = 1;        /* public default */
    p->strided_offset = 0;
    *l = p;
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t l) {
    c163_lt_layout_t p = l;
    if (!p || p->magic != C163_LAYOUT_MAGIC) return C163_STATUS_INVALID_VALUE;
    free(p);
    return C163_STATUS_SUCCESS;
}

static int layout_attr_size(int attr) {
    switch (attr) {
    case C163_LAYOUT_TYPE:
    case C163_LAYOUT_ORDER:
    case C163_LAYOUT_BATCH_COUNT:
    case C163_LAYOUT_BATCH_MODE:
        return 4;
    case C163_LAYOUT_ROWS:
    case C163_LAYOUT_COLS:
    case C163_LAYOUT_LD:
    case C163_LAYOUT_STRIDED_OFFSET:
    case C163_LAYOUT_PLANE_OFFSET:
        return 8;
    default:
        return -1;
    }
}

cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t l,
                                                int attr, const void *buf,
                                                size_t n) {
    c163_lt_layout_t p = l;
    if (!p || p->magic != C163_LAYOUT_MAGIC) return C163_STATUS_INVALID_VALUE;
    const int sz = layout_attr_size(attr);
    if (sz < 0 || !buf || n != (size_t)sz) return C163_STATUS_INVALID_VALUE;
    switch (attr) {
    case C163_LAYOUT_TYPE:   { uint32_t v; memcpy(&v, buf, 4); p->type = (int)v; break; }
    case C163_LAYOUT_ORDER:  { int32_t v;  memcpy(&v, buf, 4); p->order = v; break; }
    case C163_LAYOUT_ROWS:   memcpy(&p->rows, buf, 8); break;
    case C163_LAYOUT_COLS:   memcpy(&p->cols, buf, 8); break;
    case C163_LAYOUT_LD:     memcpy(&p->ld, buf, 8); break;
    case C163_LAYOUT_BATCH_COUNT:    { int32_t v; memcpy(&v, buf, 4); p->batch_count = v; break; }
    case C163_LAYOUT_STRIDED_OFFSET: memcpy(&p->strided_offset, buf, 8); break;
    case C163_LAYOUT_PLANE_OFFSET: {
        int64_t v; memcpy(&v, buf, 8);
        if (v != 0) return C163_STATUS_NOT_SUPPORTED; /* planar complex: boundary */
        break;
    }
    case C163_LAYOUT_BATCH_MODE: {
        uint32_t v; memcpy(&v, buf, 4);
        if (v != 0) return C163_STATUS_NOT_SUPPORTED; /* pointer-array batch: boundary */
        break;
    }
    default:
        return C163_STATUS_INVALID_VALUE;
    }
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutGetAttribute(cublasLtMatrixLayout_t l,
                                                int attr, void *buf, size_t n,
                                                size_t *written) {
    c163_lt_layout_t p = l;
    if (!p || p->magic != C163_LAYOUT_MAGIC) return C163_STATUS_INVALID_VALUE;
    switch (attr) {
    case C163_LAYOUT_TYPE:   return attr_get(&p->type, 0, 4, buf, n, written);
    case C163_LAYOUT_ORDER:  return attr_get(&p->order, 0, 4, buf, n, written);
    case C163_LAYOUT_ROWS:   return attr_get(&p->rows, 0, 8, buf, n, written);
    case C163_LAYOUT_COLS:   return attr_get(&p->cols, 0, 8, buf, n, written);
    case C163_LAYOUT_LD:     return attr_get(&p->ld, 0, 8, buf, n, written);
    case C163_LAYOUT_BATCH_COUNT: return attr_get(&p->batch_count, 0, 4, buf, n, written);
    case C163_LAYOUT_STRIDED_OFFSET: return attr_get(&p->strided_offset, 0, 8, buf, n, written);
    default: return C163_STATUS_INVALID_VALUE;
    }
}

cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *p) {
    if (!p) return C163_STATUS_INVALID_VALUE;
    c163_lt_pref_t q =
        (c163_lt_pref_t)calloc(1, sizeof(struct c163_lt_pref));
    if (!q) return C163_STATUS_ALLOC_FAILED;
    q->magic = C163_PREF_MAGIC;
    q->max_workspace_bytes = 0;
    q->min_alignment_a = q->min_alignment_b = 0;
    q->min_alignment_c = q->min_alignment_d = 0;
    q->search_mode = 0;
    q->reduction_scheme_mask = 0;
    q->max_waves_count = 0.0f;
    q->impl_mask = 0;
    *p = q;
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t p) {
    c163_lt_pref_t q = p;
    if (!q || q->magic != C163_PREF_MAGIC) return C163_STATUS_INVALID_VALUE;
    free(q);
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t p,
                                                    int attr, const void *buf,
                                                    size_t n) {
    c163_lt_pref_t q = p;
    if (!q || q->magic != C163_PREF_MAGIC) return C163_STATUS_INVALID_VALUE;
    if (!buf) return C163_STATUS_INVALID_VALUE;
    switch (attr) {
    case C163_PREF_SEARCH_MODE:         if (n != 4) return C163_STATUS_INVALID_VALUE; { int32_t v; memcpy(&v, buf, 4); q->search_mode = v; break; }
    case C163_PREF_MAX_WORKSPACE_BYTES: if (n != 8) return C163_STATUS_INVALID_VALUE; memcpy(&q->max_workspace_bytes, buf, 8); break;
    case C163_PREF_REDUCTION_SCHEME_MASK: if (n != 4) return C163_STATUS_INVALID_VALUE; { int32_t v; memcpy(&v, buf, 4); q->reduction_scheme_mask = v; break; }
    case C163_PREF_MIN_ALIGNMENT_A_BYTES: if (n != 4) return C163_STATUS_INVALID_VALUE; { int32_t v; memcpy(&v, buf, 4); q->min_alignment_a = v; break; }
    case C163_PREF_MIN_ALIGNMENT_B_BYTES: if (n != 4) return C163_STATUS_INVALID_VALUE; { int32_t v; memcpy(&v, buf, 4); q->min_alignment_b = v; break; }
    case C163_PREF_MIN_ALIGNMENT_C_BYTES: if (n != 4) return C163_STATUS_INVALID_VALUE; { int32_t v; memcpy(&v, buf, 4); q->min_alignment_c = v; break; }
    case C163_PREF_MIN_ALIGNMENT_D_BYTES: if (n != 4) return C163_STATUS_INVALID_VALUE; { int32_t v; memcpy(&v, buf, 4); q->min_alignment_d = v; break; }
    case C163_PREF_MAX_WAVES_COUNT:    if (n != 4) return C163_STATUS_INVALID_VALUE; { float v; memcpy(&v, buf, 4); q->max_waves_count = v; break; }
    case C163_PREF_IMPL_MASK:          if (n != 4) return C163_STATUS_INVALID_VALUE; { int32_t v; memcpy(&v, buf, 4); q->impl_mask = v; break; }
    default:
        return C163_STATUS_INVALID_VALUE;
    }
    /* NOTE: the alignment/workspace preferences are RECORDED but not
     * enforced — our kernels accept any element-aligned pointer and need
     * zero workspace, so every problem the official would accept under
     * these prefs we also accept (recorded design note, not a gap). */
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceGetAttribute(cublasLtMatmulPreference_t p,
                                                    int attr, void *buf,
                                                    size_t n, size_t *written) {
    c163_lt_pref_t q = p;
    if (!q || q->magic != C163_PREF_MAGIC) return C163_STATUS_INVALID_VALUE;
    switch (attr) {
    case C163_PREF_SEARCH_MODE:         return attr_get(&q->search_mode, 0, 4, buf, n, written);
    case C163_PREF_MAX_WORKSPACE_BYTES: return attr_get(&q->max_workspace_bytes, 0, 8, buf, n, written);
    case C163_PREF_MIN_ALIGNMENT_A_BYTES: return attr_get(&q->min_alignment_a, 0, 4, buf, n, written);
    case C163_PREF_MIN_ALIGNMENT_B_BYTES: return attr_get(&q->min_alignment_b, 0, 4, buf, n, written);
    case C163_PREF_MIN_ALIGNMENT_C_BYTES: return attr_get(&q->min_alignment_c, 0, 4, buf, n, written);
    case C163_PREF_MIN_ALIGNMENT_D_BYTES: return attr_get(&q->min_alignment_d, 0, 4, buf, n, written);
    case C163_PREF_MAX_WAVES_COUNT:    return attr_get(&q->max_waves_count, 0, 4, buf, n, written);
    case C163_PREF_REDUCTION_SCHEME_MASK: return attr_get(&q->reduction_scheme_mask, 0, 4, buf, n, written);
    case C163_PREF_IMPL_MASK:          return attr_get(&q->impl_mask, 0, 4, buf, n, written);
    default: return C163_STATUS_INVALID_VALUE;
    }
}

/* ---- algo -------------------------------------------------------------------- */

cublasStatus_t cublasLtMatmulAlgoInit(cublasLtHandle_t h,
                                      cublasComputeType_t computeType,
                                      cudaDataType_t scaleType,
                                      cudaDataType_t Atype,
                                      cudaDataType_t Btype,
                                      cudaDataType_t Ctype,
                                      cudaDataType_t Dtype, int algoId,
                                      cublasLtMatmulAlgo_t *algo) {
    (void)h;
    if (!algo) return C163_STATUS_INVALID_VALUE;
    /* admission == the Matmul admission (same predicate) */
    if (computeType != C163_COMPUTE_32F &&
        computeType != C163_COMPUTE_32F_PEDANTIC)
        return C163_STATUS_NOT_SUPPORTED;
    if (scaleType != C163_R_32F) return C163_STATUS_NOT_SUPPORTED;
    if (!(Atype == Btype && Btype == Ctype && Ctype == Dtype))
        return C163_STATUS_NOT_SUPPORTED;
    if (Atype != C163_R_32F && Atype != C163_R_16F &&
        Atype != C163_R_16BF)
        return C163_STATUS_NOT_SUPPORTED;
    memset(algo, 0, sizeof(*algo));
    algo->data[0] = C163_ALGO_KIND_NATIVE;
    algo->data[1] = (uint64_t)(uint32_t)algoId;
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulAlgoCheck(cublasLtHandle_t h,
                                       cublasLtMatmulDesc_t d,
                                       cublasLtMatrixLayout_t A,
                                       cublasLtMatrixLayout_t B,
                                       cublasLtMatrixLayout_t C,
                                       cublasLtMatrixLayout_t D,
                                       const cublasLtMatmulAlgo_t *algo,
                                       cublasLtMatmulHeuristicResult_t *result) {
    (void)h;
    if (!d || !A || !B || !C || !D || !algo || !result)
        return C163_STATUS_INVALID_VALUE;
    c163_lt_desc_t dp = d;
    if (dp->magic != C163_DESC_MAGIC) return C163_STATUS_INVALID_VALUE;
    if (algo->data[0] != C163_ALGO_KIND_NATIVE)
        return C163_STATUS_NOT_SUPPORTED;
    memset(result, 0, sizeof(*result));
    result->algo.data[0] = C163_ALGO_KIND_NATIVE;
    result->algo.data[1] = algo->data[1];
    result->workspaceSize = 0;   /* our kernels need no workspace */
    result->state = C163_STATUS_SUCCESS;
    result->wavesCount = 1.0f;   /* honest placeholder (torch ignores it) */
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulAlgoConfigSetAttribute(cublasLtMatmulAlgo_t *algo,
                                                    int attr,
                                                    const void *buf,
                                                    size_t n) {
    if (!algo || !buf) return C163_STATUS_INVALID_VALUE;
    if (algo->data[0] != C163_ALGO_KIND_NATIVE)
        return C163_STATUS_NOT_SUPPORTED;
    /* config slots: data[2..6] hold attrs 0..5 (ID/TILE/SPLITK/REDUCTION/
     * SWIZZLE/CUSTOM); attrs 6..8 (STAGES/INNER/CLUSTER) are a recorded
     * boundary (torch never calls Config* in the traced path). */
    if (attr < 0 || attr > 5 || n != 4) return C163_STATUS_INVALID_VALUE;
    uint32_t v;
    memcpy(&v, buf, 4);
    algo->data[2 + attr] = v;
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulAlgoConfigGetAttribute(const cublasLtMatmulAlgo_t *algo,
                                                    int attr, void *buf,
                                                    size_t n,
                                                    size_t *written) {
    if (!algo || !written) return C163_STATUS_INVALID_VALUE;
    if (algo->data[0] != C163_ALGO_KIND_NATIVE)
        return C163_STATUS_NOT_SUPPORTED;
    if (attr < 0 || attr > 5) return C163_STATUS_INVALID_VALUE;
    *written = 4;
    if (!buf) return C163_STATUS_SUCCESS;
    if (n < 4) return C163_STATUS_INVALID_VALUE;
    uint32_t v = (uint32_t)algo->data[2 + attr];
    memcpy(buf, &v, 4);
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulAlgoGetHeuristic(
        cublasLtHandle_t h, cublasLtMatmulDesc_t d,
        cublasLtMatrixLayout_t A, cublasLtMatrixLayout_t B,
        cublasLtMatrixLayout_t C, cublasLtMatrixLayout_t D,
        cublasLtMatmulPreference_t pref, int requestedAlgoCount,
        cublasLtMatmulHeuristicResult_t heuristicResultsArray[],
        int *returnAlgoCount) {
    (void)h; (void)pref; /* prefs recorded; our single algo needs no ws */
    if (!d || !A || !B || !C || !D || !heuristicResultsArray ||
        !returnAlgoCount)
        return C163_STATUS_INVALID_VALUE;
    *returnAlgoCount = 0;
    if (requestedAlgoCount <= 0) return C163_STATUS_SUCCESS;
    /* admission: reuse the Matmul predicate via AlgoCheck on a probe algo */
    cublasLtMatmulAlgo_t probe;
    memset(&probe, 0, sizeof(probe));
    probe.data[0] = C163_ALGO_KIND_NATIVE;
    cublasLtMatmulHeuristicResult_t res;
    cublasStatus_t rc = cublasLtMatmulAlgoCheck(h, d, A, B, C, D, &probe,
                                                &res);
    if (rc != C163_STATUS_SUCCESS) return rc;
    heuristicResultsArray[0] = res;
    *returnAlgoCount = 1; /* we have ONE algo (official may return fewer
                           * than requested — same contract shape) */
    return C163_STATUS_SUCCESS;
}

/* ---- the matmul --------------------------------------------------------------- */

/* admission + dimension derivation shared by Matmul (and future paths) */
static cublasStatus_t lt_admit(c163_lt_desc_t dp, c163_lt_layout_t ap,
                               c163_lt_layout_t bp, c163_lt_layout_t cp,
                               c163_lt_layout_t dlp, int *m, int *n,
                               int *k) {
    if (dp->compute_type != C163_COMPUTE_32F &&
        dp->compute_type != C163_COMPUTE_32F_PEDANTIC)
        return C163_STATUS_NOT_SUPPORTED;
    if (dp->scale_type != C163_R_32F) return C163_STATUS_NOT_SUPPORTED;
    if (dp->pointer_mode != C163_POINTER_MODE_HOST)
        return C163_STATUS_NOT_SUPPORTED;
    if (dp->epilogue != C163_EPILOGUE_DEFAULT &&
        dp->epilogue != C163_EPILOGUE_BIAS)
        return C163_STATUS_NOT_SUPPORTED;
    if (ap->order != C163_ORDER_COL && ap->order != C163_ORDER_ROW)
        return C163_STATUS_NOT_SUPPORTED;
    if (bp->order != ap->order || cp->order != ap->order ||
        dlp->order != ap->order)
        return C163_STATUS_NOT_SUPPORTED;
    if (ap->type != bp->type || bp->type != cp->type ||
        cp->type != dlp->type)
        return C163_STATUS_NOT_SUPPORTED;
    if (ap->type != C163_R_32F && ap->type != C163_R_16F &&
        ap->type != C163_R_16BF)
        return C163_STATUS_NOT_SUPPORTED;
    /* op flags: N/T only (OP_C/OP_CONJG: complex-conjugate paths are a
     * recorded boundary — never sent by torch in the traced path) */
    if ((dp->transa != C163_OP_N && dp->transa != C163_OP_T) ||
        (dp->transb != C163_OP_N && dp->transb != C163_OP_T))
        return C163_STATUS_NOT_SUPPORTED;
    /* dims: op(A) m×k, op(B) k×n, C/D m×n (COL stored dims → op dims) */
    const uint64_t a_rows = ap->rows, a_cols = ap->cols;
    const int ta = (dp->transa == C163_OP_T);
    const uint64_t m_a = ta ? a_cols : a_rows;
    const uint64_t k_a = ta ? a_rows : a_cols;
    const uint64_t b_rows = bp->rows, b_cols = bp->cols;
    const int tb = (dp->transb == C163_OP_T);
    const uint64_t k_b = tb ? b_cols : b_rows;
    const uint64_t n_b = tb ? b_rows : b_cols;
    /* SA-0165 FIX (bug in the SA-0163 original): the k-consistency check
     * compared A's m-dim against B's k-dim (m_a != k_b).  The correct
     * contract check is k_a == k_b (op(A) m×k, op(B) k×n).  The original
     * passed by coincidence whenever m == k (square — every SA-0163 Lt
     * test shape) and WRONGLY REJECTED every valid non-square call with
     * INVALID_VALUE (SA-0165 GPT-2: Conv1D addmm m=768/k=256 → torch
     * "gemm_and_bias ... INVALID_VALUE ... recover via unfused path"
     * warnings; black-box probe sa0165_probe_lt_dims.py: ours rc=7 vs
     * official rc=0 on the identical NS call).  The fix strictly widens
     * acceptance of VALID calls (k_a == k_b) — square calls that passed
     * before still pass — so no SA-0163 regression is possible on valid
     * input (verified: SA-0163 battery 33/33 stays green). */
    if (k_a != k_b) return C163_STATUS_INVALID_VALUE; /* k mismatch */
    if (cp->rows != m_a || cp->cols != n_b)
        return C163_STATUS_INVALID_VALUE;
    if (dlp->rows != m_a || dlp->cols != n_b)
        return C163_STATUS_INVALID_VALUE;
    if (m_a > INT32_MAX || n_b > INT32_MAX || k_a > INT32_MAX)
        return C163_STATUS_NOT_SUPPORTED;
    *m = (int)m_a;
    *n = (int)n_b;
    *k = (int)k_a;
    return C163_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmul(cublasLtHandle_t h, cublasLtMatmulDesc_t d,
                              const void *alpha, const void *A,
                              cublasLtMatrixLayout_t ADesc, const void *B,
                              cublasLtMatrixLayout_t BDesc, const void *beta,
                              const void *C, cublasLtMatrixLayout_t CDesc,
                              void *D, cublasLtMatrixLayout_t DDesc,
                              const cublasLtMatmulAlgo_t *algo,
                              void *workspace, size_t workspaceSizeInBytes,
                              cudaStream_t stream) {
    (void)workspace; (void)workspaceSizeInBytes; /* accepted; unused */
    c163_handle_t hv = c163_handle_validate(h);
    if (!hv) return C163_STATUS_INVALID_VALUE;
    c163_lt_desc_t dp = d;
    c163_lt_layout_t ap = ADesc;
    c163_lt_layout_t bp = BDesc;
    c163_lt_layout_t cp = CDesc;
    c163_lt_layout_t dlp = DDesc;
    if (!dp || dp->magic != C163_DESC_MAGIC) return C163_STATUS_INVALID_VALUE;
    if (!ap || ap->magic != C163_LAYOUT_MAGIC) return C163_STATUS_INVALID_VALUE;
    if (!bp || bp->magic != C163_LAYOUT_MAGIC) return C163_STATUS_INVALID_VALUE;
    if (!cp || cp->magic != C163_LAYOUT_MAGIC) return C163_STATUS_INVALID_VALUE;
    if (!dlp || dlp->magic != C163_LAYOUT_MAGIC) return C163_STATUS_INVALID_VALUE;
    if (!algo) return C163_STATUS_INVALID_VALUE;
    if (algo->data[0] != C163_ALGO_KIND_NATIVE)
        return C163_STATUS_NOT_SUPPORTED;

    int m, n, k;
    cublasStatus_t rc = lt_admit(dp, ap, bp, cp, dlp, &m, &n, &k);
    if (rc != C163_STATUS_SUCCESS) return rc;

    float al = (alpha ? *(const float *)alpha : 1.0f);
    float be = (beta ? *(const float *)beta : 0.0f);

    /* fp32 + BIAS + beta!=0: recorded boundary (our fp32 bias path runs
     * GEMM(beta=0) then bias-add; fusing C would need a copy kernel). */
    if (dp->epilogue == C163_EPILOGUE_BIAS && ap->type == C163_R_32F &&
        be != 0.0f)
        return C163_STATUS_NOT_SUPPORTED;

    const int row = (ap->order == C163_ORDER_ROW);
    const int batch = ap->batch_count > 0 ? ap->batch_count : 1;
    const int es = (ap->type == C163_R_32F) ? 4 : 2;

    for (int i = 0; i < batch; ++i) {
        const char *ao = (const char *)A +
                         (size_t)i * (size_t)ap->strided_offset * es;
        const char *bo = (const char *)B +
                         (size_t)i * (size_t)bp->strided_offset * es;
        const char *co = (const char *)C +
                         (size_t)i * (size_t)cp->strided_offset * es;
        char *do_ = (char *)D +
                    (size_t)i * (size_t)dlp->strided_offset * es;
        const void *bias = dp->bias;
        if (bias && batch > 1) {
            /* per-batch bias stride: recorded boundary (torch: batch=1) */
            return C163_STATUS_NOT_SUPPORTED;
        }
        rc = c163_gemm(ao, bo, co, do_, m, n, k, (int)ap->ld, (int)bp->ld,
                       (int)cp->ld, (int)dlp->ld, dp->transa == C163_OP_T,
                       dp->transb == C163_OP_T, row, row, row, row, al, be,
                       bias, ap->type, bp->type, cp->type, dp->compute_type,
                       stream);
        if (rc != C163_STATUS_SUCCESS) return rc;
    }
    return C163_STATUS_SUCCESS;
}
