/*
 * ocrt_ml_kernels.cu — SA-0156 spike: minimal test kernels for the
 * module / launch service.
 *
 * Clean-room note (AGENTS.md §2): these are OUR OWN kernel sources,
 * written for this project and compiled with the public nvcc toolchain
 * into CUBIN / PTX images that the driver loads. No official binary,
 * no disassembly, nothing extracted — the images are inputs we produced.
 *
 * extern "C" keeps the exported kernel names stable and predictable for
 * cuModuleGetFunction (C++ linkage would mangle names with parameter
 * encodings, which we deliberately do not want to depend on).
 */

/* out[i] = in[i] + addend, for i < n. Exercises 4-argument packing:
 * two device pointers, a float, and an int. */
extern "C" __global__ void ocrt_ml_add1_kernel(const float *in, float *out,
                                               float addend, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] + addend;
}

/* out[i] = in[i], for i < n. Minimal two-pointer copy kernel: exercises
 * a second entry point in the same module (multi-function module model). */
extern "C" __global__ void ocrt_ml_dup_kernel(const float *in, float *out,
                                              int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i];
}
