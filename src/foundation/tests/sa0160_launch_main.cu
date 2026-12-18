/*
 * sa0160_launch_main.cu — SA-0160 stage-2/3 TEST-ONLY launch-path probe.
 *
 * PHASE E2 (runs FIRST — before any runtime launch, because under a wall
 * build the runtime launch aborts the process): driver-direct acceptance
 * of the fatbin blob FILE (nvcc -fatbin output; header-equivalence with
 * the in-binary registration blob is checked via the obs-shim hexdump):
 *   cuModuleLoadData / cuModuleLoadFatBinary / cuLibraryLoadData → name
 *   lookup (cuModuleGetFunction / cuLibraryGetKernel+cuKernelGetFunction)
 *   → cuLaunchKernel → D2H data verification. dlopen libcuda = TEST-ONLY
 *   (taskbook-allowed observation pattern; the compat product never does
 *   this).
 *
 * PHASE R: runtime launches via the nvcc stub path (official or compat,
 * depending on LD_PRELOAD) + deterministic data verification. Output is
 * diff-able byte-for-byte between the compat and official runs.
 *
 * Clean-room: kernel stubs declared here, defined in sa0160_kernels.cu
 * (own source). Public cuda.h API names only.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <dlfcn.h>
#include <cuda_runtime.h>

/* kernel stub declarations (defined in sa0160_kernels.cu) */
extern "C" __global__ void e1_fill(float *out, int n, float val);
__global__ void e1_scale(float *out, const float *in, int n, float scale);
extern "C" __global__ void e1_smem(int n, float *out);

#define E1_N 1024

/* ================================================================== */
/* PHASE E2 — TEST-ONLY driver acceptance of the fatbin blob          */
/* ================================================================== */

/* typedef'd driver table (SA-0156 pitfall-1: nvcc frontend rejects
 * repeated anonymous function-pointer typedefs in one TU) */
typedef int    (*fn_cuInit)(unsigned int);
typedef int    (*fn_cuDeviceGet)(int *, int);
typedef int    (*fn_cuCtxSetCurrent)(void *);
typedef int    (*fn_cuDevicePrimaryCtxRetain)(void **, int);
typedef int    (*fn_cuModuleLoadData)(void **, const void *);
typedef int    (*fn_cuModuleLoadFatBinary)(void **, const void *);
typedef int    (*fn_cuModuleGetFunction)(void **, void *, const char *);
typedef int    (*fn_cuLibraryLoadData)(void **, const void *, int *, void **,
                                       unsigned int, int *, void **,
                                       unsigned int);
typedef int    (*fn_cuLibraryGetKernel)(void **, void *, const char *);
typedef int    (*fn_cuKernelGetFunction)(void **, void *);
typedef int    (*fn_cuMemAlloc_v2)(unsigned long long *, unsigned long long);
typedef int    (*fn_cuMemFree_v2)(unsigned long long);
typedef int    (*fn_cuMemcpyHtoD_v2)(unsigned long long, const void *,
                                     unsigned long long);
typedef int    (*fn_cuMemcpyDtoH_v2)(void *, unsigned long long,
                                     unsigned long long);
typedef int    (*fn_cuLaunchKernel)(void *, unsigned int, unsigned int,
                                    unsigned int, unsigned int, unsigned int,
                                    unsigned int, unsigned int, void *,
                                    void **, void **);

struct drv {
    void *h;
    fn_cuInit cuInit;
    fn_cuDeviceGet cuDeviceGet;
    fn_cuCtxSetCurrent cuCtxSetCurrent;
    fn_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain;
    fn_cuModuleLoadData cuModuleLoadData;
    fn_cuModuleLoadFatBinary cuModuleLoadFatBinary;
    fn_cuModuleGetFunction cuModuleGetFunction;
    fn_cuLibraryLoadData cuLibraryLoadData;
    fn_cuLibraryGetKernel cuLibraryGetKernel;
    fn_cuKernelGetFunction cuKernelGetFunction;
    fn_cuMemAlloc_v2 cuMemAlloc;
    fn_cuMemFree_v2 cuMemFree;
    fn_cuMemcpyHtoD_v2 cuMemcpyHtoD;
    fn_cuMemcpyDtoH_v2 cuMemcpyDtoH;
    fn_cuLaunchKernel cuLaunchKernel;
};

static int read_file(const char *path, unsigned char **buf, size_t *len)
{
    FILE *f = fopen(path, "rb");
    long n;
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) { fclose(f); return -1; }
    *buf = (unsigned char *)malloc((size_t)n);
    if (!*buf) { fclose(f); return -1; }
    if (fread(*buf, 1, (size_t)n, f) != (size_t)n) { free(*buf); fclose(f); return -1; }
    *len = (size_t)n;
    fclose(f);
    return 0;
}

static void e2_run(struct drv *d, const char *blob_path, const char *kname)
{
    unsigned char *blob = NULL;
    size_t blob_len = 0;
    int dev = 0, rc;
    void *ctx = NULL, *mod = NULL, *func = NULL, *lib = NULL, *kern = NULL;
    unsigned long long dptr = 0;
    float *host = NULL;
    int i, ok = 1;
    float val = 7.0f;

    printf("== E2 driver acceptance (blob=%s kernel=%s) ==\n", blob_path, kname);
    fflush(stdout);

    if (read_file(blob_path, &blob, &blob_len) != 0) {
        printf("E2 BLOB-READ-FAIL %s\n", blob_path);
        return;
    }
    printf("E2 blob bytes=%zu header=", blob_len);
    for (i = 0; i < 16; i++) printf("%02x", blob[i]);
    printf("\n");

    rc = d->cuInit(0u);                      printf("E2 cuInit=%d\n", rc);
    rc = d->cuDeviceGet(&dev, 0);            printf("E2 cuDeviceGet=%d\n", rc);
    rc = d->cuDevicePrimaryCtxRetain(&ctx, dev);
    printf("E2 primaryCtxRetain=%d\n", rc);
    rc = d->cuCtxSetCurrent(ctx);            printf("E2 ctxSetCurrent=%d\n", rc);

    /* attempt 1: cuModuleLoadData (public doc: accepts cubin or FATBIN) */
    rc = d->cuModuleLoadData(&mod, blob);
    printf("E2 cuModuleLoadData=%d\n", rc);
    if (rc == 0) {
        rc = d->cuModuleGetFunction(&func, mod, kname);
        printf("E2 cuModuleGetFunction(%s)=%d\n", kname, rc);
        /* C++ mangled-name lookup axis (torch kernels are C++ — the
         * registration passes the MANGLED name as deviceName; verify the
         * driver resolves it from the same container) */
        {
            void *f2 = NULL;
            int rc2 = d->cuModuleGetFunction(&f2, mod,
                                             "_Z8e1_scalePfPKfif");
            printf("E2 cuModuleGetFunction(mangled _Z8e1_scalePfPKfif)=%d\n",
                   rc2);
        }
    }

    /* attempt 2 (always attempted, recorded): cuModuleLoadFatBinary */
    {
        void *mod2 = NULL;
        int rc2 = d->cuModuleLoadFatBinary(&mod2, blob);
        printf("E2 cuModuleLoadFatBinary=%d\n", rc2);
        if (rc2 == 0) {
            void *f2 = NULL;
            int rc3 = d->cuModuleGetFunction(&f2, mod2, kname);
            printf("E2 fatbinGetFunction(%s)=%d\n", kname, rc3);
            if (f2 && !func) func = f2;
        }
    }

    /* attempt 3 (always attempted, recorded): cuLibraryLoadData + kernel */
    {
        int rc2 = d->cuLibraryLoadData(&lib, blob, NULL, NULL, 0u, NULL, NULL, 0u);
        printf("E2 cuLibraryLoadData=%d\n", rc2);
        if (rc2 == 0) {
            int rc3 = d->cuLibraryGetKernel(&kern, lib, kname);
            printf("E2 cuLibraryGetKernel(%s)=%d\n", kname, rc3);
            if (rc3 == 0) {
                int rc4 = d->cuKernelGetFunction(&func, kern);
                printf("E2 cuKernelGetFunction=%d\n", rc4);
            }
        }
    }

    if (func == NULL) {
        printf("E2 VERDICT: NO-FUNCTION (all load/name paths failed)\n");
        return;
    }

    /* launch the resolved kernel through the driver: fill E1_N floats */
    host = (float *)malloc(E1_N * sizeof(float));
    rc = d->cuMemAlloc(&dptr, (unsigned long long)E1_N * sizeof(float));
    printf("E2 cuMemAlloc=%d\n", rc);
    {
        int n_arg = E1_N;
        void *params3[3];
        params3[0] = &dptr;
        params3[1] = &n_arg;
        params3[2] = &val;
        rc = d->cuLaunchKernel(func, (E1_N + 127) / 128, 1, 1,
                               128, 1, 1, 0u, NULL, params3, NULL);
        printf("E2 cuLaunchKernel=%d\n", rc);
    }
    rc = d->cuMemcpyDtoH(host, dptr, (unsigned long long)E1_N * sizeof(float));
    printf("E2 cuMemcpyDtoH=%d\n", rc);
    for (i = 0; i < E1_N; i++)
        if (host[i] != 7.0f) { ok = 0; break; }
    printf("E2 VERDICT: %s (all %d floats == 7.0)\n",
           ok ? "DATA-OK" : "DATA-BAD", E1_N);
    d->cuMemFree(dptr);
    free(host);
}

static struct drv load_drv(void)
{
    struct drv d;
    memset(&d, 0, sizeof(d));
    d.h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!d.h) { fprintf(stderr, "E2 FATAL: %s\n", dlerror()); exit(9); }
#define BIND(field, name) do { \
        d.field = (typeof(d.field))dlsym(d.h, name); \
        if (!d.field) { fprintf(stderr, "E2 FATAL: missing %s\n", name); exit(9); } \
    } while (0)
    BIND(cuInit, "cuInit");
    BIND(cuDeviceGet, "cuDeviceGet");
    BIND(cuCtxSetCurrent, "cuCtxSetCurrent");
    BIND(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    BIND(cuModuleLoadData, "cuModuleLoadData");
    BIND(cuModuleLoadFatBinary, "cuModuleLoadFatBinary");
    BIND(cuModuleGetFunction, "cuModuleGetFunction");
    BIND(cuLibraryLoadData, "cuLibraryLoadData");
    BIND(cuLibraryGetKernel, "cuLibraryGetKernel");
    BIND(cuKernelGetFunction, "cuKernelGetFunction");
    BIND(cuMemAlloc, "cuMemAlloc_v2");
    BIND(cuMemFree, "cuMemFree_v2");
    BIND(cuMemcpyHtoD, "cuMemcpyHtoD_v2");
    BIND(cuMemcpyDtoH, "cuMemcpyDtoH_v2");
    BIND(cuLaunchKernel, "cuLaunchKernel");
#undef BIND
    return d;
}

/* ================================================================== */
/* main                                                                */
/* ================================================================== */

int main(int argc, char **argv)
{
    struct drv d;
    const char *blob_path = (argc > 1) ? argv[1] : getenv("OCRT_E1_BLOB");
    float *d_in = NULL, *d_fill = NULL, *d_scale = NULL, *d_smem = NULL;
    float *h = NULL;
    int i, rc, ok = 1;

    setvbuf(stdout, NULL, _IONBF, 0);
    printf("SA0160-LAUNCH-PATH-START\n");

    /* ---- PHASE E2 first (wall builds abort at PHASE R) ---- */
    d = load_drv();
    if (blob_path != NULL)
        e2_run(&d, blob_path, "e1_fill");
    else
        printf("E2 SKIPPED (no blob path; set argv[1] or OCRT_E1_BLOB)\n");

    /* ---- PHASE R: runtime launches via the nvcc stub path ---- */
    printf("== R runtime launches (stub path) ==\n");
    rc = cudaMalloc((void **)&d_in, E1_N * sizeof(float));
    printf("R cudaMalloc in=%d\n", rc);
    rc = cudaMalloc((void **)&d_fill, E1_N * sizeof(float));
    printf("R cudaMalloc fill=%d\n", rc);
    rc = cudaMalloc((void **)&d_scale, E1_N * sizeof(float));
    printf("R cudaMalloc scale=%d\n", rc);
    rc = cudaMalloc((void **)&d_smem, 64 * sizeof(float));
    printf("R cudaMalloc smem=%d\n", rc);

    h = (float *)malloc(E1_N * sizeof(float));
    for (i = 0; i < E1_N; i++) h[i] = 0.5f * (float)i;
    rc = cudaMemcpy(d_in, h, E1_N * sizeof(float), cudaMemcpyHostToDevice);
    printf("R H2D=%d\n", rc);

    e1_fill<<<(E1_N + 127) / 128, 128>>>(d_fill, E1_N, 7.0f);
    rc = cudaDeviceSynchronize();
    printf("R fill launch sync=%d\n", rc);

    e1_scale<<<(E1_N + 127) / 128, 128>>>(d_scale, d_in, E1_N, 2.0f);
    rc = cudaDeviceSynchronize();
    printf("R scale launch sync=%d\n", rc);

    e1_smem<<<4, 64, 64 * sizeof(float)>>>(64, d_smem);
    rc = cudaDeviceSynchronize();
    printf("R smem launch sync=%d\n", rc);

    /* verify + print deterministic fingerprints (diff-able) */
    rc = cudaMemcpy(h, d_fill, E1_N * sizeof(float), cudaMemcpyDeviceToHost);
    printf("R D2H fill=%d\n", rc);
    for (i = 0; i < E1_N; i++)
        if (h[i] != 7.0f) { ok = 0; break; }
    printf("R FILL %s (all==7.0)\n", ok ? "OK" : "BAD");

    ok = 1;
    rc = cudaMemcpy(h, d_scale, E1_N * sizeof(float), cudaMemcpyDeviceToHost);
    printf("R D2H scale=%d\n", rc);
    for (i = 0; i < E1_N; i++)
        if (h[i] != (0.5f * (float)i) * 2.0f) { ok = 0; break; }
    printf("R SCALE %s (out==in*2)\n", ok ? "OK" : "BAD");

    ok = 1;
    rc = cudaMemcpy(h, d_smem, 64 * sizeof(float), cudaMemcpyDeviceToHost);
    printf("R D2H smem=%d\n", rc);
    for (i = 0; i < 64; i++)
        if (h[i] != 1.5f * (float)i + 0.5f) { ok = 0; break; }
    printf("R SMEM %s (out==1.5i+0.5)\n", ok ? "OK" : "BAD");

    /* NOTE: stub addresses are ASLR-dependent — intentionally NOT printed
     * (determinism: the compat-vs-official run logs must diff byte-for-byte;
     * the obs-shim records addresses for forensics instead). */

    cudaFree(d_in); cudaFree(d_fill); cudaFree(d_scale); cudaFree(d_smem);
    free(h);
    printf("SA0160-LAUNCH-PATH-DONE\n");
    return 0;
}