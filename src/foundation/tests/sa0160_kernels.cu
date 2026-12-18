/*
 * sa0160_kernels.cu — SA-0160 (T-foundation-compat-launch) stage-2/3 probe
 * kernels. OWN SOURCE (clean room: written by us, compiled by the public
 * nvcc 13.0 toolchain — same pattern as SA-0156's ocrt_ml_kernels.cu).
 *
 * Three kernels covering the registration/launch axes under investigation:
 *   e1_fill  — extern "C" (plain symbol name), 3 args (ptr, int, float):
 *              the simplest fill path (torch.full analogue);
 *   e1_scale — C++ linkage (mangled device symbol), 4 args: observes what
 *              deviceName the nvcc registration passes for C++ kernels
 *              (torch's kernels are C++ — decides cuModuleGetFunction
 *              name feasibility);
 *   e1_smem  — extern "C", dynamic shared memory launch: exercises the
 *              sharedMem path of the launch chain.
 */

extern "C" __global__ void e1_fill(float *out, int n, float val)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = val;
}

__global__ void e1_scale(float *out, const float *in, int n, float scale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * scale;
}

extern "C" __global__ void e1_smem(int n, float *out)
{
    extern __shared__ float sm[];
    int i = threadIdx.x;
    if (i < n) sm[i] = 1.5f * (float)i;
    __syncthreads();
    if (i < n) out[i] = sm[i] + 0.5f;
}