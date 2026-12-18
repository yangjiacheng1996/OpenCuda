/*
 * cublas163_types.h — SA-0163 compat libcublas: transcription of the PUBLIC
 * cublas type/enum surface needed by the minimal GEMM-independence proof.
 *
 * CLEAN-ROOM SOURCE DISCIPLINE (taskbook SA-0163 §二.1): every value below
 * is transcribed from the PUBLIC declarations of CUDA 13.0.88 —
 *   /usr/local/cuda-13.0/include/cublas_api.h   (cublasStatus_t,
 *       cublasOperation_t, cublasPointerMode_t, cublasMath_t,
 *       cublasComputeType_t, cublasGemmAlgo_t, function signatures)
 *   /usr/local/cuda-13.0/include/library_types.h (cudaDataType)
 *   /usr/local/cuda-13.0/include/cublasLt.h     (Lt opaque structs,
 *       attribute enums, epilogue enum, order enum, HeuristicResult)
 * — with the source line cited per block. NO official implementation was
 * observed beyond its public outputs (black-box differential, SA-0161/0163
 * trace). This file is compiled into the compat libs; the compat build gets
 * NO CUDA include path (SA-0158/0162 discipline) — hence the transcription.
 *
 * ABI notes: C enums are int-sized; the Lt "opaque" descriptor structs are
 * fixed-size public structs (data[N] u64) — our handles/descriptors are our
 * OWN allocations behind those pointer types (torch treats them as opaque;
 * the public headers say so), except where the public layout IS the ABI
 * (cublasLtMatmulAlgo_t / cublasLtMatmulHeuristicResult_t — passed by value
 * / filled by us, so their layout must match the public declaration).
 */
#ifndef CUBLAS163_TYPES_H
#define CUBLAS163_TYPES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- cublasStatus_t (cublas_api.h:89-100) ------------------------------- */
typedef enum {
    C163_STATUS_SUCCESS            = 0,
    C163_STATUS_NOT_INITIALIZED    = 1,
    C163_STATUS_ALLOC_FAILED       = 3,
    C163_STATUS_INVALID_VALUE      = 7,
    C163_STATUS_ARCH_MISMATCH      = 8,
    C163_STATUS_MAPPING_ERROR      = 11,
    C163_STATUS_EXECUTION_FAILED   = 13,
    C163_STATUS_INTERNAL_ERROR     = 14,
    C163_STATUS_NOT_SUPPORTED      = 15,
    C163_STATUS_LICENSE_ERROR      = 16
} c163_status_t;

/* ---- cublasOperation_t (cublas_api.h:108-114) --------------------------- */
typedef enum {
    C163_OP_N = 0,
    C163_OP_T = 1,
    C163_OP_C = 2,
    C163_OP_CONJG = 3
} c163_operation_t;

/* ---- cublasPointerMode_t (cublas_api.h:116) ----------------------------- */
typedef enum {
    C163_POINTER_MODE_HOST   = 0,
    C163_POINTER_MODE_DEVICE = 1
} c163_pointer_mode_t;

/* ---- cublasMath_t (cublas_api.h:171-193) -------------------------------- */
typedef enum {
    C163_DEFAULT_MATH     = 0,
    C163_TENSOR_OP_MATH   = 1,
    C163_PEDANTIC_MATH    = 2,
    C163_TF32_TENSOR_OP_MATH = 3,
    C163_FP32_EMULATED_BF16X9_MATH = 4,
    C163_FP64_EMULATED_FIXEDPOINT_MATH = 8,
    C163_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION = 16
} c163_math_t;

/* ---- cudaDataType (library_types.h:57-94; only the reals we serve) ------ */
typedef enum {
    C163_R_16F  = 2,
    C163_R_16BF = 14,
    C163_R_32F  = 0,
    C163_R_64F  = 1
} c163_datatype_t;

/* ---- cublasComputeType_t (cublas_api.h:205-219) -------------------------- */
typedef enum {
    C163_COMPUTE_16F             = 64,
    C163_COMPUTE_16F_PEDANTIC    = 65,
    C163_COMPUTE_32F             = 68,
    C163_COMPUTE_32F_PEDANTIC    = 69,
    C163_COMPUTE_32F_FAST_16F    = 74,
    C163_COMPUTE_32F_FAST_16BF   = 75,
    C163_COMPUTE_32F_FAST_TF32   = 77,
    C163_COMPUTE_32F_EMULATED_16BFX9 = 78,
    C163_COMPUTE_64F             = 70,
    C163_COMPUTE_64F_PEDANTIC    = 71,
    C163_COMPUTE_32I             = 72,
    C163_COMPUTE_32I_PEDANTIC    = 73
} c163_compute_t;

/* ---- cublasGemmAlgo_t (cublas_api.h:121-168; values we must accept) ----- */
#define C163_GEMM_DEFAULT          (-1)
#define C163_GEMM_DEFAULT_TENSOR_OP 99

/* ---- handles: OUR structs behind the public opaque pointer types ---------
 * Public: typedef struct cublasContext* cublasHandle_t (cublas_api.h:236-237)
 * and typedef struct cublasLtContext* cublasLtHandle_t (cublasLt.h:67) —
 * HANDLES ARE POINTERS. SA-0163 trace fact: torch passes the SAME
 * cublasHandle_t pointer to the cublasLt* entry points (cublasLtMatmul
 * handle == cublasCreate_v2 handle — trace_stderr evidence), so ONE handle
 * struct serves both surfaces. Descriptor types follow the same shape
 * (public: pointers to fixed-size opaque structs, cublasLt.h:100-145). */
typedef struct c163_handle   *c163_handle_t;
typedef c163_handle_t         c163_lt_handle_t;
typedef struct c163_lt_desc   *c163_lt_desc_t;   /* cublasLtMatmulDesc_t   */
typedef struct c163_lt_layout *c163_lt_layout_t; /* cublasLtMatrixLayout_t */
typedef struct c163_lt_pref   *c163_lt_pref_t;   /* cublasLtMatmulPreference_t */

/* ---- cublasLt public-layout structs (layout IS the ABI) ------------------ */

/* cublasLtMatmulAlgo_t (cublasLt.h:113-115): semi-opaque data[8] u64. */
typedef struct { uint64_t data[8]; } c163_lt_algo_t;

/* cublasLtMatmulHeuristicResult_t (cublasLt.h:2222-2245): exact field
 * order/sizes — we FILL this structure for the caller. */
typedef struct {
    c163_lt_algo_t algo;
    size_t         workspaceSize;
    c163_status_t  state;
    float          wavesCount;
    int            reserved[4];
} c163_lt_heur_result_t;

/* Descriptor types: pointers (see handle note above). */

/* ---- official-name aliases (signature readability; the official headers
 * are NOT included — these are our transcriptions wearing the public names,
 * so the .c files read like the public API they implement) ------------------ */
typedef c163_status_t       cublasStatus_t;
typedef c163_operation_t    cublasOperation_t;
typedef c163_pointer_mode_t cublasPointerMode_t;
typedef c163_math_t         cublasMath_t;
typedef c163_datatype_t     cudaDataType_t;
typedef c163_compute_t      cublasComputeType_t;
typedef c163_handle_t       cublasHandle_t;
typedef c163_lt_handle_t    cublasLtHandle_t;
typedef c163_lt_desc_t      cublasLtMatmulDesc_t;
typedef c163_lt_layout_t    cublasLtMatrixLayout_t;
typedef c163_lt_pref_t      cublasLtMatmulPreference_t;
typedef c163_lt_algo_t      cublasLtMatmulAlgo_t;
typedef c163_lt_heur_result_t cublasLtMatmulHeuristicResult_t;
typedef void               *cudaStream_t; /* OQ-9: == driver CUstream */

/* ---- cublasLt attribute enums (cublasLt.h) -------------------------------- */

/* cublasLtMatmulDescAttributes_t (cublasLt.h:1268-1596; subset we serve) */
#define C163_DESC_COMPUTE_TYPE   0
#define C163_DESC_SCALE_TYPE     1
#define C163_DESC_POINTER_MODE   2
#define C163_DESC_TRANSA         3
#define C163_DESC_TRANSB         4
#define C163_DESC_TRANSC         5
#define C163_DESC_FILL_MODE      6
#define C163_DESC_EPILOGUE       7
#define C163_DESC_BIAS_POINTER   8
#define C163_DESC_BIAS_BATCH_STRIDE 10
#define C163_DESC_SM_COUNT_TARGET   15
#define C163_DESC_FAST_ACCUM         25
#define C163_DESC_BIAS_DATA_TYPE     26

/* cublasEpilogue_t (cublasLt.h:1933-2050; values we serve / must recognize) */
#define C163_EPILOGUE_DEFAULT    1
#define C163_EPILOGUE_RELU       2
#define C163_EPILOGUE_BIAS       4
#define C163_EPILOGUE_RELU_BIAS  6
#define C163_EPILOGUE_GELU       32

/* cublasLtMatrixLayoutAttribute_t (cublasLt.h:1108-1185) */
#define C163_LAYOUT_TYPE             0
#define C163_LAYOUT_ORDER            1
#define C163_LAYOUT_ROWS             2
#define C163_LAYOUT_COLS             3
#define C163_LAYOUT_LD               4
#define C163_LAYOUT_BATCH_COUNT      5
#define C163_LAYOUT_STRIDED_OFFSET   6
#define C163_LAYOUT_PLANE_OFFSET     7
#define C163_LAYOUT_BATCH_MODE       8

/* cublasLtOrder_t (cublasLt.h:1055-1092; we serve COL/ROW — the kernels
 * carry row/col flags; tiled orders are a recorded boundary) */
#define C163_ORDER_COL 0
#define C163_ORDER_ROW 1

/* cublasLtMatmulPreferenceAttributes_t (cublasLt.h:2082-2151) */
#define C163_PREF_SEARCH_MODE          0
#define C163_PREF_MAX_WORKSPACE_BYTES  1
#define C163_PREF_REDUCTION_SCHEME_MASK 3
#define C163_PREF_MIN_ALIGNMENT_A_BYTES 5
#define C163_PREF_MIN_ALIGNMENT_B_BYTES 6
#define C163_PREF_MIN_ALIGNMENT_C_BYTES 7
#define C163_PREF_MIN_ALIGNMENT_D_BYTES 8
#define C163_PREF_MAX_WAVES_COUNT      9
#define C163_PREF_IMPL_MASK            12

/* cublasLtMatmulAlgoConfigAttributes_t (cublasLt.h:2518-2570) */
#define C163_ALGO_CONFIG_ID              0
#define C163_ALGO_CONFIG_TILE_ID         1
#define C163_ALGO_CONFIG_SPLITK_NUM      2
#define C163_ALGO_CONFIG_REDUCTION_SCHEME 3
#define C163_ALGO_CONFIG_CTA_SWIZZLING   4
#define C163_ALGO_CONFIG_CUSTOM_OPTION   5
#define C163_ALGO_CONFIG_STAGES_ID       6
#define C163_ALGO_CONFIG_INNER_SHAPE_ID  7
#define C163_ALGO_CONFIG_CLUSTER_SHAPE_ID 8

#ifdef __cplusplus
}
#endif
#endif /* CUBLAS163_TYPES_H */
