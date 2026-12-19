/*
 * cublas174_trsm_kernel.cu — SA-0174 compat libcublas: OWN clean-room
 * triangular-solve (trsm) kernels, fp32.
 *
 * WHY: torch.linalg.solve_triangular (the Qwen3.5 chunked-prefill UT-transform
 * solve) dispatches -> at::cuda::blas::trsmBatched -> cublasStrsmBatched.  The
 * SA-0163 stub tier returned NOT_SUPPORTED there, blocking the solve at RUNTIME
 * (dlopen already resolved after the SA-0174 cusolver + libtorch_cuda_linalg
 * gap fill).  This kernel is the REAL triangular solve — the SA-0174
 * promote-stub-to-real step for the fp32 trsm family (the model's dtype).
 *
 * ALGORITHM (public BLAS trsm contract — column-major; NOT from any NVIDIA
 * implementation): right-looking in-place substitution.  The solution
 * OVERWRITES the RHS B (cublasStrsmBatched/v2 are in-place: B[] is
 * float*).  One thread owns one column (side=LEFT) / one row (side=RIGHT) of
 * the RHS and substitutes independently — no inter-thread communication, no
 * shared memory, no local array (B is updated in place).
 *
 *   side=LEFT :  op(A) . X = alpha . B    (op(A) m x m triangular; X,B m x n)
 *   side=RIGHT:  X . op(A) = alpha . B    (op(A) n x n triangular; X,B m x n)
 *
 * op(A)(r,c) = transA ? A(c,r) : A(r,c);  column-major A(row,col)=A[col*lda+row]
 *   => opA(R,C) = transA ? A[R*lda + C] : A[C*lda + R].
 * effUplo = triangular direction of op(A) = (transA==0) ? uplo : flip(uplo)
 *   (transposing flips lower<->upper).  unit => diagonal is implicitly 1 and
 *   the STORED diagonal is never read (BLAS contract).
 *
 * CLEAN ROOM: own design from the public BLAS/LAPACK trsm specification
 * (substitution is textbook numerical linear algebra); symbol/enum names from
 * the public cublas headers; no official implementation observed.  nvcc
 * builtin headers only (no CUDA/cublas/driver headers — SA-0163/0167/0170
 * precedent).  src/kernels/ untouched (this is a NEW own kernel).
 */

/* op(A)(R,C) element access (column-major stored A, leading dim lda). */
static __device__ __forceinline__ float c163_opA(const float *__restrict__ A,
                                                 int lda, int R, int C,
                                                 int transA) {
    /* transA==0: op(A)=A   -> A(R,C) = A[C*lda + R]
     * transA!=0: op(A)=A^T -> A(C,R) = A[R*lda + C] */
    return transA ? A[(size_t)R * lda + C] : A[(size_t)C * lda + R];
}

/* ---- side = LEFT: op(A) . X = alpha . B, op(A) m x m, X/B m x n ----------
 * One thread per COLUMN j of X/B.  Column j is contiguous (column-major):
 * Bcol[i] = B[j*ldb + i].  Right-looking substitution, in place. */
extern "C" __global__ void c163_trsm_left_fp32(
        int m, int n, float alpha,
        const float *__restrict__ A, int lda,
        float *__restrict__ B, int ldb,
        int effUplo,   /* 0 = op(A) lower (forward subst), 1 = upper (back) */
        int unit,      /* 1 = unit diagonal (skip div, never read stored) */
        int transA)    /* 1 = op(A) = A^T */
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;   /* column */
    if (j >= n) return;
    float *__restrict__ Bcol = B + (size_t)j * ldb;        /* B(:, j) */

    /* scale the RHS column by alpha */
    for (int i = 0; i < m; ++i) Bcol[i] *= alpha;

    if (effUplo == 0) {
        /* op(A) LOWER -> forward substitution (i = 0 .. m-1) */
        for (int i = 0; i < m; ++i) {
            if (!unit) Bcol[i] /= c163_opA(A, lda, i, i, transA);
            for (int k = i + 1; k < m; ++k) {
                /* op(A)(k,i): row k >= col i (lower triangle) */
                Bcol[k] -= c163_opA(A, lda, k, i, transA) * Bcol[i];
            }
        }
    } else {
        /* op(A) UPPER -> back substitution (i = m-1 .. 0) */
        for (int i = m - 1; i >= 0; --i) {
            if (!unit) Bcol[i] /= c163_opA(A, lda, i, i, transA);
            for (int k = 0; k < i; ++k) {
                /* op(A)(k,i): row k < col i (upper triangle) */
                Bcol[k] -= c163_opA(A, lda, k, i, transA) * Bcol[i];
            }
        }
    }
}

/* ---- side = RIGHT: X . op(A) = alpha . B, op(A) n x n, X/B m x n ---------
 * One thread per ROW i of X/B.  Row i of column-major B is strided:
 * Brow[k] = B[k*ldb + i].  Solve x_i . op(A) = alpha . b_i by substitution
 * over the n entries of the row. */
extern "C" __global__ void c163_trsm_right_fp32(
        int m, int n, float alpha,
        const float *__restrict__ A, int lda,
        float *__restrict__ B, int ldb,
        int effUplo, int unit, int transA)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   /* row */
    if (i >= m) return;
    float *__restrict__ Brow = B + i;                      /* B(i, 0) */

    /* scale the RHS row by alpha (strided by ldb) */
    for (int c = 0; c < n; ++c) Brow[(size_t)c * ldb] *= alpha;

    if (effUplo == 0) {
        /* op(A) LOWER: x[k] depends on x[j], j>k -> back substitution
         * (k = n-1 .. 0); a solved x[k] feeds equations k2 < k via op(A)(k,k2) */
        for (int k = n - 1; k >= 0; --k) {
            if (!unit) Brow[(size_t)k * ldb] /= c163_opA(A, lda, k, k, transA);
            for (int k2 = 0; k2 < k; ++k2) {
                Brow[(size_t)k2 * ldb] -=
                    c163_opA(A, lda, k, k2, transA) * Brow[(size_t)k * ldb];
            }
        }
    } else {
        /* op(A) UPPER: x[k] depends on x[j], j<k -> forward substitution
         * (k = 0 .. n-1); a solved x[k] feeds equations k2 > k via op(A)(k,k2) */
        for (int k = 0; k < n; ++k) {
            if (!unit) Brow[(size_t)k * ldb] /= c163_opA(A, lda, k, k, transA);
            for (int k2 = k + 1; k2 < n; ++k2) {
                Brow[(size_t)k2 * ldb] -=
                    c163_opA(A, lda, k, k2, transA) * Brow[(size_t)k * ldb];
            }
        }
    }
}
