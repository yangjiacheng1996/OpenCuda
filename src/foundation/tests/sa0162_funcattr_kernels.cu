/*
 * sa0162_funcattr_kernels.cu — SA-0162 (T-foundation-func-attr-promote)
 * probe kernels. OWN SOURCE (clean room: written by us, compiled by the
 * public nvcc 13.0 toolchain — same pattern as sa0160_kernels.cu).
 *
 * Two kernels covering the func/attribute family under promotion:
 *   fa_fill   — extern "C", 3 args (ptr, n, val): plain kernel (the
 *               attribute baseline; also the P7 launch-sanity kernel).
 *   fa_smem64 — extern "C", dynamic shared memory consumer: the
 *               FLASH-ATTENTION attribute shape (SA-0161 §2.3: host raises
 *               cudaFuncAttributeMaxDynamicSharedMemorySize above the 48KB
 *               default, then launches with >48KB dynamic smem).
 *               DATA-VERIFYING (pitfall 7): sm[i]=1.5f*i; out[...]=2*sm[i]
 *               → a stub-discarded launch failure (attribute NOT in effect)
 *               would leave out[] wrong/zero — caught by the probe, not
 *               passed silently.
 */

extern "C" __global__ void fa_fill(float *out, int n, float val)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = val;
}

extern "C" __global__ void fa_smem64(int n, float *out)
{
    extern __shared__ float sm[];
    int i = threadIdx.x;
    (void)n;
    sm[i] = 1.5f * (float)i;
    __syncthreads();
    out[blockIdx.x * blockDim.x + i] = 2.0f * sm[i];
}
