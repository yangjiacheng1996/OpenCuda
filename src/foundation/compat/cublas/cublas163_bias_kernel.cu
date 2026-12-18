// cublas163_bias_kernel.cu — SA-0163 compat libcublas · OWN new kernel
// (clean-room design; NOT an inherited asset — the fp32 GEMM kernel carries
// no bias parameter, and the cublasLt BIAS epilogue for fp32 outputs needs
// D[i,j] += bias[i] after the GEMM).
//
// Semantics (cublasLt EPILOGUE_BIAS, public doc: "Bias vector length must
// match matrix D rows count ... broadcasted to all columns"):
//   D(i,j) += bias(i)   for the COLUMN-major D (ld = ldd elements between
//   columns); bias has >= m elements, output type = fp32 here (half types
//   use the inherited kernels' NATIVE bias — added in the fp32 accumulator
//   before output rounding, same order as the official epilogue).
//
// Rounding-sequence parity note (fp32): the caller runs GEMM with beta=0
// (D = alpha*op(A)op(B), fp32 acc -> fp32 store: no extra rounding) and
// THEN this kernel adds bias (one fp32 rounding of acc+bias) — identical
// rounding sequence to the official fp32 epilogue (acc+bias, one rounding).
//
// Layout: one thread per output element; grid covers ceil(m*? ) — simple
// 1D-over-columns × 2D tile; no shared memory; no tensor cores.
// blockDim = 256; each block handles a 32(row)×8(col) patch? — keep it
// dead simple: thread linear id over (m*n) column-major elements.

extern "C" __global__ void c163_bias_add_col(float *__restrict__ D,
                                             const float *__restrict__ bias,
                                             int m, int n, int ldd) {
    const long long tid =
        (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)m * (long long)n;
    if (tid >= total) {
        return;
    }
    // column-major element index: i = tid % m (row), j = tid / m (column)
    const int i = (int)(tid % (long long)m);
    const int j = (int)(tid / (long long)m);
    D[(long long)j * ldd + i] += bias[i];
}
