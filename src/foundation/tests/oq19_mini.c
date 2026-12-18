/*
 * oq19_mini.c — SA-0158 OQ-19 experiment vehicle (TEST-ONLY).
 *
 * A minimal program linking the OFFICIAL cudart and doing one allocation +
 * memset + D2H + free. Its ELF will carry:
 *   - DT_NEEDED libcudart.so.13
 *   - a .gnu.version_r entry for libcudart.so.13
 *   - versioned undefined refs (cudaMalloc@libcudart.so.13, ...)
 * exactly like PyTorch's .so files (verified by readelf on torch libs).
 * We then load it against candidate compat .so replacements (drop-in via
 * LD_LIBRARY_PATH, or LD_PRELOAD) and observe glibc behavior.
 */
#include <stdio.h>
#include <string.h>
#include <cuda_runtime.h>

int main(void)
{
    void *p = NULL;
    unsigned char host[64];
    cudaError_t e;

    e = cudaMalloc(&p, 4096);
    printf("cudaMalloc      -> %d ptr=%p\n", (int)e, p);
    if (e != cudaSuccess) return 1;

    e = cudaMemset(p, 0xA5, 64);
    printf("cudaMemset      -> %d\n", (int)e);

    e = cudaMemcpy(host, p, 64, cudaMemcpyDeviceToHost);
    printf("cudaMemcpy D2H  -> %d byte0=%02X\n", (int)e, host[0]);

    e = cudaFree(p);
    printf("cudaFree        -> %d\n", (int)e);

    printf("lastError       -> %d\n", (int)cudaGetLastError());
    printf("OQ19-MINI-OK\n");
    return 0;
}
