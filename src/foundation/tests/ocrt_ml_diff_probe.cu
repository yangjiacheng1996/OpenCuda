/*
 * ocrt_ml_diff_probe.cu — SA-0156 spike: behavioral differential probe for
 * the module/launch service — ocrt (independent, driver-API-only) vs the
 * OFFICIAL launch paths:
 *   - official runtime cudaLaunchKernel (on our own __global__ reference
 *     kernel, compiled into this probe by nvcc), and
 *   - official driver cuLaunchKernel / cuModule* (observed via dlopen of
 *     libcuda.so.1 from this TEST-ONLY tool — never from the foundation).
 *
 * ⚠ TEST-ONLY OBSERVER — NOT part of the foundation.
 *   Links libcudart solely to *observe official public behavior*
 *   (AGENTS.md §6). The foundation tree (src/foundation/ocrt/) contains
 *   zero cudart references — enforced by build_and_run.sh red-line
 *   checks (gcc -E grep + ldd).
 *
 * Clean-room: the reference kernel below is OUR OWN source (same math as
 * tests/kernels/ocrt_ml_kernels.cu), compiled by the public nvcc. Only
 * public documented API surface is called on both sides. Mismatches are
 * *recorded*, not asserted away. Exit code 0 = probe completed.
 *
 * Usage: ocrt_ml_diff_probe <cubin> [ptx]
 */
#include "ocrt.h"

#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 */

#include <cuda_runtime.h>

#include <dlfcn.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_mismatches = 0; /* axes where official and ocrt diverge */

#define INFO(...)  do { printf("  "); printf(__VA_ARGS__); printf("\n"); fflush(stdout); } while (0)

/* deterministic pattern source (xorshift64*) — same PRNG as earlier tests */
static uint64_t g_xs = 0x853c49e6748fea9bULL;
static uint64_t xs_next(void)
{
    g_xs ^= g_xs >> 12;
    g_xs ^= g_xs << 25;
    g_xs ^= g_xs >> 27;
    return g_xs * 0x2545F4914F6CDD1DULL;
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

/* OUR OWN reference kernel — same math as ocrt_ml_add1_kernel. Compiled
 * into this probe by nvcc so the official cudaLaunchKernel path can be
 * observed side by side (clean-room: our source, public toolchain). */
__global__ void ref_add1_kernel(const float *in, float *out, float addend,
                                int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] + addend;
}

/* ---- official DRIVER entry points, observed via dlopen (TEST-ONLY) ----
 * Opaque-pointer signatures; the probe never feeds these into the
 * foundation — they exist only to record official driver behavior.
 * NOTE: every pointer type goes through a typedef — writing the same
 * anonymous function-pointer type twice in one translation unit makes
 * the nvcc front end reject the assignment with two *identical-looking*
 * signatures (hit during SA-0156; minimal repro confirmed). */
typedef int (*drv_dev_get_fn)(int *, int);
typedef int (*drv_prim_retain_fn)(void **, int);
typedef int (*drv_ctx_set_fn)(void *);
typedef int (*drv_prim_release_fn)(int);
typedef int (*drv_mod_load_fn)(void **, const char *);
typedef int (*drv_mod_load_data_fn)(void **, const void *);
typedef int (*drv_mod_unload_fn)(void *);
typedef int (*drv_mod_get_fn_fn)(void **, void *, const char *);
typedef int (*drv_launch_fn)(void *, unsigned, unsigned, unsigned, unsigned,
                             unsigned, unsigned, unsigned, void *, void **,
                             void **);

struct drv_direct {
    void *h;
    drv_dev_get_fn cuDeviceGet;
    drv_prim_retain_fn cuDevicePrimaryCtxRetain;
    drv_ctx_set_fn cuCtxSetCurrent;
    drv_prim_release_fn cuDevicePrimaryCtxRelease;
    drv_mod_load_fn cuModuleLoad;
    drv_mod_load_data_fn cuModuleLoadData;
    drv_mod_unload_fn cuModuleUnload;
    drv_mod_get_fn_fn cuModuleGetFunction;
    drv_launch_fn cuLaunchKernel;
    int ok;
};

static int drv_direct_init(struct drv_direct *d)
{
    memset(d, 0, sizeof(*d));
    d->h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (d->h == NULL) return -1;
    d->cuDeviceGet = (drv_dev_get_fn)dlsym(d->h, "cuDeviceGet");
    d->cuDevicePrimaryCtxRetain =
        (drv_prim_retain_fn)dlsym(d->h, "cuDevicePrimaryCtxRetain");
    d->cuCtxSetCurrent = (drv_ctx_set_fn)dlsym(d->h, "cuCtxSetCurrent");
    d->cuDevicePrimaryCtxRelease =
        (drv_prim_release_fn)dlsym(d->h, "cuDevicePrimaryCtxRelease_v2");
    d->cuModuleLoad = (drv_mod_load_fn)dlsym(d->h, "cuModuleLoad");
    d->cuModuleLoadData =
        (drv_mod_load_data_fn)dlsym(d->h, "cuModuleLoadData");
    d->cuModuleUnload = (drv_mod_unload_fn)dlsym(d->h, "cuModuleUnload");
    d->cuModuleGetFunction =
        (drv_mod_get_fn_fn)dlsym(d->h, "cuModuleGetFunction");
    d->cuLaunchKernel = (drv_launch_fn)dlsym(d->h, "cuLaunchKernel");
    d->ok = (d->cuDeviceGet && d->cuDevicePrimaryCtxRetain &&
             d->cuCtxSetCurrent && d->cuDevicePrimaryCtxRelease &&
             d->cuModuleLoad && d->cuModuleLoadData && d->cuModuleUnload &&
             d->cuModuleGetFunction && d->cuLaunchKernel);
    if (!d->ok) return -1;

    /* make a context current for the driver-direct observations: retain
     * the same primary context cudart uses (reference-counted, safe) */
    {
        int dev = 0;
        void *ctx = NULL;
        if (d->cuDeviceGet(&dev, 0) != 0) return -1;
        if (d->cuDevicePrimaryCtxRetain(&ctx, dev) != 0) return -1;
        if (d->cuCtxSetCurrent(ctx) != 0) return -1;
    }
    return 0;
}

static void drv_direct_release(struct drv_direct *d)
{
    int dev = 0;
    if (d->ok && d->cuDeviceGet(&dev, 0) == 0) {
        d->cuCtxSetCurrent(NULL);
        d->cuDevicePrimaryCtxRelease(dev);
    }
    if (d->h != NULL) dlclose(d->h);
}

static unsigned int grid_for(int n, int block)
{
    return (unsigned int)((n + block - 1) / block);
}

/* fill host floats with a deterministic pattern */
static void fill_floats(float *buf, int n)
{
    for (int i = 0; i < n; i++)
        buf[i] = (float)(int)(xs_next() >> 33) * 0.001f - 100.0f;
}

int main(int argc, char **argv)
{
    const char *cubin_path = (argc > 1) ? argv[1] : NULL;
    const char *ptx_path = (argc > 2) ? argv[2] : NULL;
    int runtime_v = 0, driver_v = 0;
    char name[256] = {0};
    struct drv_direct dd;
    ocrt_module mod = NULL;
    ocrt_function f_add1 = NULL;

    setvbuf(stdout, NULL, _IOLBF, 0);
    printf("== ocrt module/launch vs official — differential probe (SA-0156) ==\n");
    printf("   (observer tool: links cudart + dlopens libcuda ONLY to observe\n");
    printf("    official behavior; the foundation itself does neither)\n");

    if (cubin_path == NULL) {
        printf("usage: ocrt_ml_diff_probe <cubin> [ptx]\n");
        return 2;
    }

    if (ocrtInit() != OCRT_SUCCESS) { printf("PROBE FAIL: ocrtInit\n"); return 1; }
    cudaFree(NULL); /* nudge cudart init */
    if (drv_direct_init(&dd) != 0) {
        printf("PROBE FAIL: driver-direct observer unavailable\n");
        return 1;
    }

    /* -- 0. environment -------------------------------------------------- */
    printf("[0] environment\n");
    cudaRuntimeGetVersion(&runtime_v);
    driver_v = ocrtDriverVersion();
    ocrtDeviceName(name, (int)sizeof(name));
    INFO("cudart version=%d  driver(ocrt) version=%d  device=%s", runtime_v,
         driver_v, name);

    /* ocrt module + function for the whole probe */
    if (ocrtModuleLoad(&mod, cubin_path) != OCRT_SUCCESS ||
        ocrtGetFunction(&f_add1, mod, "ocrt_ml_add1_kernel") != OCRT_SUCCESS) {
        printf("PROBE FAIL: ocrt module/function setup\n");
        return 1;
    }

    /* -- 1. launch result parity (official __global__ vs ocrt cubin) -----
     * Same input, same math: official cudaLaunchKernel on our reference
     * kernel vs ocrtLaunchKernel on our cubin. Outputs must be bitwise
     * equal (IEEE single add is deterministic). */
    printf("[1] launch result parity (cudaLaunchKernel vs ocrtLaunchKernel)\n");
    {
        const int n = 1u << 20;
        const float addend = 1.5f;
        size_t bytes = (size_t)n * sizeof(float);
        float *hin = (float *)malloc(bytes);
        float *hout_c = (float *)malloc(bytes);
        float *hout_o = (float *)malloc(bytes);
        void *dev_in_c = NULL, *dev_out_c = NULL;
        void *dev_in_o = NULL, *dev_out_o = NULL;
        void *args_c[4];
        void *args_o[4];
        int bad = 0, bad_o = 0;
        ocrt_stream s = NULL;

        fill_floats(hin, n);
        cudaMalloc(&dev_in_c, bytes);
        cudaMalloc(&dev_out_c, bytes);
        ocrtMalloc(&dev_in_o, bytes);
        ocrtMalloc(&dev_out_o, bytes);
        cudaMemcpy(dev_in_c, hin, bytes, cudaMemcpyHostToDevice);
        ocrtMemcpy(dev_in_o, hin, bytes, OCRT_MEMCPY_HOST_TO_DEVICE);
        ocrtStreamCreate(&s, OCRT_STREAM_DEFAULT);

        /* official side */
        args_c[0] = &dev_in_c;
        args_c[1] = &dev_out_c;
        args_c[2] = (void *)&addend;
        args_c[3] = (void *)&n;
        cudaError_t rc = cudaLaunchKernel((const void *)ref_add1_kernel,
                                          dim3(grid_for(n, 256), 1, 1),
                                          dim3(256, 1, 1), args_c, 0, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(hout_c, dev_out_c, bytes, cudaMemcpyDeviceToHost);

        /* ocrt side */
        args_o[0] = &dev_in_o;
        args_o[1] = &dev_out_o;
        args_o[2] = (void *)&addend;
        args_o[3] = (void *)&n;
        ocrt_result ro = ocrtLaunchKernel(f_add1, grid_for(n, 256), 1, 1,
                                          256, 1, 1, 0, s, args_o, NULL);
        ocrtStreamSynchronize(s);
        ocrtMemcpy(hout_o, dev_out_o, bytes, OCRT_MEMCPY_DEVICE_TO_HOST);

        for (int i = 0; i < n; i++) {
            float want = hin[i] + addend;
            if (memcmp(&want, &hout_c[i], sizeof(float)) != 0) bad++;
            if (memcmp(&want, &hout_o[i], sizeof(float)) != 0) bad_o++;
        }
        INFO("cuda launch=%d verify=%s | ocrt launch=%d verify=%s",
             (int)rc, bad == 0 ? "OK" : "BAD", (int)ro,
             bad_o == 0 ? "OK" : "BAD");
        INFO("bitwise equal across APIs: %s",
             memcmp(hout_c, hout_o, bytes) == 0 ? "YES" : "NO");
        if (rc != cudaSuccess || ro != OCRT_SUCCESS || bad || bad_o ||
            memcmp(hout_c, hout_o, bytes) != 0) {
            g_mismatches++;
            INFO("  → MISMATCH — investigate");
        }
        cudaFree(dev_in_c); cudaFree(dev_out_c);
        ocrtFree(dev_in_o); ocrtFree(dev_out_o);
        ocrtStreamDestroy(s);
        free(hin); free(hout_c); free(hout_o);
    }

    /* -- 2. cross-API buffers (the PyTorch scenario) ----------------------
     * a) memory allocated by the OFFICIAL runtime + kernel launched by
     *    ocrt (framework allocates, our foundation computes);
     * b) memory allocated by ocrt + kernel launched by the official
     *    runtime. Both must produce correct results (primary context =
     *    one address space, SA-0154). */
    printf("[2] cross-API buffers (cudaMalloc + ocrt launch / reverse)\n");
    {
        const int n = 1u << 18;
        const float addend = -2.25f;
        size_t bytes = (size_t)n * sizeof(float);
        float *hin = (float *)malloc(bytes);
        float *hout = (float *)malloc(bytes);
        void *dev_c = NULL, *dev_o = NULL;
        int bad_a = 0, bad_b = 0;

        fill_floats(hin, n);

        /* a) cudaMalloc buffers + ocrt kernel */
        cudaMalloc(&dev_c, bytes);
        cudaMemcpy(dev_c, hin, bytes, cudaMemcpyHostToDevice);
        {
            void *args[4] = { &dev_c, &dev_c, (void *)&addend, (void *)&n };
            /* in-place: out buffer = same allocation; kernel reads then
             * writes each element exactly once — safe for this kernel */
            ocrt_result r = ocrtLaunchKernel(f_add1, grid_for(n, 256), 1, 1,
                                             256, 1, 1, 0, NULL, args, NULL);
            ocrtStreamSynchronize(NULL);
            INFO("cudaMalloc buffer + ocrt launch → %d", (int)r);
            cudaMemcpy(hout, dev_c, bytes, cudaMemcpyDeviceToHost);
            for (int i = 0; i < n; i++) {
                float want = hin[i] + addend;
                if (memcmp(&want, &hout[i], sizeof(float)) != 0) bad_a++;
            }
        }
        cudaFree(dev_c);

        /* b) ocrtMalloc buffers + official kernel */
        ocrtMalloc(&dev_o, bytes);
        ocrtMemcpy(dev_o, hin, bytes, OCRT_MEMCPY_HOST_TO_DEVICE);
        {
            void *args[4] = { &dev_o, &dev_o, (void *)&addend, (void *)&n };
            cudaError_t rc = cudaLaunchKernel((const void *)ref_add1_kernel,
                                              dim3(grid_for(n, 256), 1, 1),
                                              dim3(256, 1, 1), args, 0,
                                              nullptr);
            cudaDeviceSynchronize();
            INFO("ocrtMalloc buffer + cuda launch → %d", (int)rc);
            ocrtMemcpy(hout, dev_o, bytes, OCRT_MEMCPY_DEVICE_TO_HOST);
            for (int i = 0; i < n; i++) {
                float want = hin[i] + addend;
                if (memcmp(&want, &hout[i], sizeof(float)) != 0) bad_b++;
            }
        }
        ocrtFree(dev_o);

        INFO("a) cudaMalloc+ocrt kernel: %s | b) ocrtMalloc+cuda kernel: %s",
             bad_a == 0 ? "OK" : "BAD", bad_b == 0 ? "OK" : "BAD");
        if (bad_a || bad_b) g_mismatches++;
        free(hin); free(hout);
    }

    /* -- 3. cross-API completion visibility (kernel writes) ---------------
     * ocrt kernel writes + official sync/read; official kernel writes +
     * ocrt sync/read. Extends SA-0155 S5 from memory ops to kernel exec. */
    printf("[3] cross-API completion visibility (kernel writes)\n");
    {
        const int n = 1u << 18;
        const float addend = 0.75f;
        size_t bytes = (size_t)n * sizeof(float);
        float *hin = (float *)malloc(bytes);
        float *hout = (float *)malloc(bytes);
        void *dev_c = NULL, *dev_o = NULL;
        ocrt_stream s = NULL;
        int ok1, ok2;

        fill_floats(hin, n);

        /* ocrt stream launch → official sync + read */
        cudaMalloc(&dev_c, bytes);
        cudaMemcpy(dev_c, hin, bytes, cudaMemcpyHostToDevice);
        ocrtStreamCreate(&s, OCRT_STREAM_DEFAULT);
        {
            void *args[4] = { &dev_c, &dev_c, (void *)&addend, (void *)&n };
            ocrtLaunchKernel(f_add1, grid_for(n, 256), 1, 1, 256, 1, 1, 0,
                             s, args, NULL);
        }
        cudaMemcpy(hout, dev_c, bytes, cudaMemcpyDeviceToHost); /* sync read */
        ok1 = 1;
        for (int i = 0; i < n; i++) {
            float want = hin[i] + addend;
            if (memcmp(&want, &hout[i], sizeof(float)) != 0) ok1 = 0;
        }
        INFO("ocrt-stream kernel write + cuda D2H read: %s",
             ok1 ? "VERIFIED" : "MISMATCH");

        /* official launch → ocrt sync + read */
        ocrtMalloc(&dev_o, bytes);
        ocrtMemcpy(dev_o, hin, bytes, OCRT_MEMCPY_HOST_TO_DEVICE);
        {
            void *args[4] = { &dev_o, &dev_o, (void *)&addend, (void *)&n };
            cudaLaunchKernel((const void *)ref_add1_kernel,
                             dim3(grid_for(n, 256), 1, 1), dim3(256, 1, 1),
                             args, 0, nullptr);
        }
        cudaDeviceSynchronize();
        ocrtMemcpy(hout, dev_o, bytes, OCRT_MEMCPY_DEVICE_TO_HOST);
        ok2 = 1;
        for (int i = 0; i < n; i++) {
            float want = hin[i] + addend;
            if (memcmp(&want, &hout[i], sizeof(float)) != 0) ok2 = 0;
        }
        INFO("cuda kernel write + ocrt D2H read: %s",
             ok2 ? "VERIFIED" : "MISMATCH");

        if (!ok1 || !ok2) g_mismatches++;
        ocrtStreamDestroy(s);
        cudaFree(dev_c);
        ocrtFree(dev_o);
        free(hin); free(hout);
    }

    /* -- 4. error-shape table (observed values, all sides) ---------------- */
    printf("[4] error-code shape (observed)\n");
    {
        /* 4a. missing kernel name: official driver-direct vs ocrt */
        void *drv_mod = NULL, *drv_fn = NULL;
        if (dd.cuModuleLoad(&drv_mod, cubin_path) == 0) {
            int rdd = dd.cuModuleGetFunction(&drv_fn, drv_mod,
                                             "ocrt_ml_no_such_kernel");
            ocrt_function tmp = NULL;
            int roc = ocrtGetFunction(&tmp, mod, "ocrt_ml_no_such_kernel");
            INFO("getFunction missing name: driver-direct=%d ocrt=%d "
                 "(public doc: NOT_FOUND=500)", rdd, roc);
            if ((rdd == 0) != (roc == 0)) g_mismatches++;
            dd.cuModuleUnload(drv_mod);
        }

        /* 4b. zero grid dimension: driver-direct vs ocrt vs runtime,
         * each with a REAL function handle (clean single-axis probe) */
        {
            void *drv_mod2 = NULL, *drv_fn2 = NULL;
            int rdd = -1, roc = -1;
            cudaError_t rcu;
            if (dd.cuModuleLoad(&drv_mod2, cubin_path) == 0 &&
                dd.cuModuleGetFunction(&drv_fn2, drv_mod2,
                                       "ocrt_ml_add1_kernel") == 0) {
                rdd = dd.cuLaunchKernel(drv_fn2, 0, 1, 1, 256, 1, 1, 0,
                                        NULL, NULL, NULL);
                dd.cuModuleUnload(drv_mod2);
            }
            roc = ocrtLaunchKernel(f_add1, 0, 1, 1, 256, 1, 1, 0, NULL,
                                   NULL, NULL);
            rcu = cudaLaunchKernel((const void *)ref_add1_kernel,
                                   dim3(0, 1, 1), dim3(256, 1, 1), NULL, 0,
                                   nullptr);
            INFO("launch grid_x=0: driver-direct=%d ocrt=%d runtime=%d "
                 "(recorded; expect nonzero rejection on all sides)",
                 rdd, roc, (int)rcu);
            if (rdd == 0 || roc == 0 || rcu == cudaSuccess) {
                INFO("  → a side ACCEPTED zero grid — recorded, investigate");
            }
        }

        /* 4c. kernelParams AND extra both set */
        {
            void *params[4] = { NULL, NULL, NULL, NULL };
            void *extra[1] = { NULL };
            int roc = ocrtLaunchKernel(f_add1, 1, 1, 1, 256, 1, 1, 0, NULL,
                                       params, extra);
            INFO("launch params+extra both set: ocrt=%d (%s) [public doc: "
                 "INVALID_VALUE=1]", roc, ocrtErrorString(roc));
            if (roc == OCRT_SUCCESS) g_mismatches++;
        }

        /* 4d. garbage image: driver-direct vs ocrt */
        {
            static const char kJunk[] = "definitely not a module image";
            void *bad_mod = NULL;
            ocrt_module obad = NULL;
            int rdd = dd.cuModuleLoadData(&bad_mod, kJunk);
            int roc = ocrtModuleLoadData(&obad, kJunk);
            INFO("loadData(garbage): driver-direct=%d ocrt=%d [recorded]",
                 rdd, roc);
            if ((rdd == 0) != (roc == 0)) {
                g_mismatches++;
                INFO("  → success/failure diverges — investigate");
            }
            if (rdd == 0) dd.cuModuleUnload(bad_mod);
        }

        /* 4e. numeric coincidence check on the shared code namespace.
         * NOTE (observed, SA-0156): runtime enum NAMES differ from driver
         * names at the same values — e.g. 400 is cudaErrorInvalidResourceHandle
         * (runtime) vs CUDA_ERROR_INVALID_HANDLE (driver); 500 is
         * cudaErrorSymbolNotFound vs CUDA_ERROR_NOT_FOUND. The compat layer
         * must map by VALUE, and this name divergence is recorded for the
         * mapping table (foundation OQ-4). */
        INFO("numeric: cudaSuccess=%d OCRT_SUCCESS=%d | invalidValue=%d/%d |"
             " notReady=%d/%d | invalidResourceHandle=%d INVALID_HANDLE=%d",
             (int)cudaSuccess, (int)OCRT_SUCCESS, (int)cudaErrorInvalidValue,
             (int)OCRT_ERROR_INVALID_VALUE, (int)cudaErrorNotReady,
             (int)OCRT_ERROR_NOT_READY, (int)cudaErrorInvalidResourceHandle,
             (int)OCRT_ERROR_INVALID_HANDLE);
    }

    /* -- 5. stream wait event parity (cross-stream ordering) --------------
     * Same scenario both sides: A: buf →(+1)→ tmp, record ev on A;
     * B: wait ev, tmp →(+2)→ out. Correct output proves B waited. */
    printf("[5] cudaStreamWaitEvent vs ocrtStreamWaitEvent ordering\n");
    {
        const int n = 1u << 14;
        size_t bytes = (size_t)n * sizeof(float);
        float *hin = (float *)malloc(bytes);
        float *hc = (float *)malloc(bytes);
        float *ho = (float *)malloc(bytes);
        void *dev_a_c = NULL, *dev_t_c = NULL, *dev_o_c = NULL;
        void *dev_a_o = NULL, *dev_t_o = NULL, *dev_o_o = NULL;
        cudaStream_t ca = NULL, cb = NULL;
        cudaEvent_t cev = NULL;
        ocrt_stream oa = NULL, ob = NULL;
        ocrt_event oev = NULL;
        int bad_c = 0, bad_o = 0;

        fill_floats(hin, n);

        /* official side */
        cudaMalloc(&dev_a_c, bytes);
        cudaMalloc(&dev_t_c, bytes);
        cudaMalloc(&dev_o_c, bytes);
        cudaStreamCreate(&ca);
        cudaStreamCreate(&cb);
        cudaEventCreate(&cev);
        cudaMemcpy(dev_a_c, hin, bytes, cudaMemcpyHostToDevice);
        {
            const float a1 = 1.0f, a2 = 2.0f;
            void *args1[4] = { &dev_a_c, &dev_t_c, (void *)&a1, (void *)&n };
            void *args2[4] = { &dev_t_c, &dev_o_c, (void *)&a2, (void *)&n };
            cudaLaunchKernel((const void *)ref_add1_kernel,
                             dim3(grid_for(n, 256), 1, 1), dim3(256, 1, 1),
                             args1, 0, ca);
            cudaEventRecord(cev, ca);
            cudaStreamWaitEvent(cb, cev, 0);
            cudaLaunchKernel((const void *)ref_add1_kernel,
                             dim3(grid_for(n, 256), 1, 1), dim3(256, 1, 1),
                             args2, 0, cb);
            cudaStreamSynchronize(cb);
        }
        cudaMemcpy(hc, dev_o_c, bytes, cudaMemcpyDeviceToHost);

        /* ocrt side */
        ocrtMalloc(&dev_a_o, bytes);
        ocrtMalloc(&dev_t_o, bytes);
        ocrtMalloc(&dev_o_o, bytes);
        ocrtStreamCreate(&oa, OCRT_STREAM_DEFAULT);
        ocrtStreamCreate(&ob, OCRT_STREAM_DEFAULT);
        ocrtEventCreate(&oev, OCRT_EVENT_DEFAULT);
        ocrtMemcpyAsync(dev_a_o, hin, bytes, OCRT_MEMCPY_HOST_TO_DEVICE, oa);
        {
            const float a1 = 1.0f, a2 = 2.0f;
            void *args1[4] = { &dev_a_o, &dev_t_o, (void *)&a1, (void *)&n };
            void *args2[4] = { &dev_t_o, &dev_o_o, (void *)&a2, (void *)&n };
            ocrtLaunchKernel(f_add1, grid_for(n, 256), 1, 1, 256, 1, 1, 0,
                             oa, args1, NULL);
            ocrtEventRecord(oev, oa);
            ocrtStreamWaitEvent(ob, oev, OCRT_EVENT_WAIT_DEFAULT);
            ocrtLaunchKernel(f_add1, grid_for(n, 256), 1, 1, 256, 1, 1, 0,
                             ob, args2, NULL);
            ocrtStreamSynchronize(ob);
        }
        ocrtMemcpy(ho, dev_o_o, bytes, OCRT_MEMCPY_DEVICE_TO_HOST);

        for (int i = 0; i < n; i++) {
            float t = hin[i] + 1.0f;
            float want = t + 2.0f;
            if (memcmp(&want, &hc[i], sizeof(float)) != 0) bad_c++;
            if (memcmp(&want, &ho[i], sizeof(float)) != 0) bad_o++;
        }
        INFO("official ordering verify: %s | ocrt ordering verify: %s | "
             "cross-bitwise equal: %s",
             bad_c == 0 ? "OK" : "BAD", bad_o == 0 ? "OK" : "BAD",
             memcmp(hc, ho, bytes) == 0 ? "YES" : "NO");
        if (bad_c || bad_o || memcmp(hc, ho, bytes) != 0) g_mismatches++;

        cudaStreamDestroy(ca); cudaStreamDestroy(cb); cudaEventDestroy(cev);
        ocrtStreamDestroy(oa); ocrtStreamDestroy(ob); ocrtEventDestroy(oev);
        cudaFree(dev_a_c); cudaFree(dev_t_c); cudaFree(dev_o_c);
        ocrtFree(dev_a_o); ocrtFree(dev_t_o); ocrtFree(dev_o_o);
        free(hin); free(hc); free(ho);
    }

    /* -- 6. elapsed-time magnitude (same work, both sides) ---------------- */
    printf("[6] event elapsed magnitude around a large launch\n");
    {
        const int n = 1u << 22; /* 16 MiB */
        size_t bytes = (size_t)n * sizeof(float);
        float *hin = (float *)malloc(bytes);
        void *dev_c = NULL, *dev_o = NULL;
        cudaStream_t sc = NULL;
        cudaEvent_t cs = NULL, ce = NULL;
        ocrt_stream so = NULL;
        ocrt_event es = NULL, ee = NULL;
        float ms_c = -1.0f, ms_o = -1.0f;
        double t0;

        fill_floats(hin, n);
        cudaMalloc(&dev_c, bytes);
        ocrtMalloc(&dev_o, bytes);
        cudaMemcpy(dev_c, hin, bytes, cudaMemcpyHostToDevice);
        ocrtMemcpy(dev_o, hin, bytes, OCRT_MEMCPY_HOST_TO_DEVICE);
        cudaStreamCreate(&sc);
        cudaEventCreate(&cs);
        cudaEventCreate(&ce);
        ocrtStreamCreate(&so, OCRT_STREAM_DEFAULT);
        ocrtEventCreate(&es, OCRT_EVENT_DEFAULT);
        ocrtEventCreate(&ee, OCRT_EVENT_DEFAULT);

        /* warm both paths (module/JIT + allocator effects out of window) */
        {
            const float a = 1.0f;
            void *args[4] = { &dev_c, &dev_c, (void *)&a, (void *)&n };
            cudaLaunchKernel((const void *)ref_add1_kernel,
                             dim3(grid_for(n, 256), 1, 1), dim3(256, 1, 1),
                             args, 0, sc);
            cudaStreamSynchronize(sc);
        }

        double wall_c = 0.0, wall_o = 0.0;
        t0 = now_ms();
        cudaEventRecord(cs, sc);
        {
            const float a = 1.0f;
            void *args[4] = { &dev_c, &dev_c, (void *)&a, (void *)&n };
            cudaLaunchKernel((const void *)ref_add1_kernel,
                             dim3(grid_for(n, 256), 1, 1), dim3(256, 1, 1),
                             args, 0, sc);
        }
        cudaEventRecord(ce, sc);
        cudaEventSynchronize(ce);
        wall_c = now_ms() - t0;
        cudaEventElapsedTime(&ms_c, cs, ce);

        t0 = now_ms();
        ocrtEventRecord(es, so);
        {
            const float a = 1.0f;
            void *args[4] = { &dev_o, &dev_o, (void *)&a, (void *)&n };
            ocrtLaunchKernel(f_add1, grid_for(n, 256), 1, 1, 256, 1, 1, 0,
                             so, args, NULL);
        }
        ocrtEventRecord(ee, so);
        ocrtEventSynchronize(ee);
        wall_o = now_ms() - t0;
        ocrtEventElapsedTime(&ms_o, es, ee);

        INFO("cuda elapsed=%.3f ms (wall %.3f) | ocrt elapsed=%.3f ms "
             "(wall %.3f)", ms_c, wall_c, ms_o, wall_o);
        if (ms_c <= 0.0f || ms_o <= 0.0f) {
            g_mismatches++;
            INFO("  → elapsed must be positive on both sides");
        } else {
            float ratio = (ms_o > ms_c) ? ms_o / ms_c : ms_c / ms_o;
            INFO("  → magnitude ratio = %.1fx — same order? %s", ratio,
                 ratio < 50.0f ? "yes" : "NO — investigate");
            if (ratio >= 50.0f) g_mismatches++;
        }

        cudaStreamDestroy(sc); cudaEventDestroy(cs); cudaEventDestroy(ce);
        ocrtStreamDestroy(so); ocrtEventDestroy(es); ocrtEventDestroy(ee);
        cudaFree(dev_c); ocrtFree(dev_o);
        free(hin);
    }

    /* -- 7. module image formats (cubin / PTX; both load paths) -----------
     * Recorded observation: file-load vs memory-load, cubin vs PTX, on
     * both the official driver entry and ocrt. */
    printf("[7] module image formats (recorded)\n");
    {
        void *drv_mod = NULL;
        ocrt_module m7 = NULL;
        int r_file_ocrt, r_file_drv, r_mem_ocrt = -1;

        /* cubin from file: ocrt vs official driver-direct */
        r_file_ocrt = ocrtModuleLoad(&m7, cubin_path);
        r_file_drv = dd.cuModuleLoad(&drv_mod, cubin_path);
        INFO("cubin file: ocrtModuleLoad=%d driver-direct cuModuleLoad=%d",
             r_file_ocrt, r_file_drv);
        if ((r_file_ocrt == 0) != (r_file_drv == 0)) g_mismatches++;
        if (r_file_ocrt == 0) { ocrtModuleUnload(m7); m7 = NULL; }

        /* cubin from memory: ocrtModuleLoadData (buffer NUL-padded — the
         * caller-owns-buffer contract from ocrt.h) */
        {
            FILE *f = fopen(cubin_path, "rb");
            long sz;
            unsigned char *buf;
            if (f != NULL) {
                fseek(f, 0, SEEK_END);
                sz = ftell(f);
                fseek(f, 0, SEEK_SET);
                buf = (unsigned char *)malloc((size_t)sz + 1);
                if (buf != NULL &&
                    fread(buf, 1, (size_t)sz, f) == (size_t)sz) {
                    buf[sz] = 0;
                    r_mem_ocrt = ocrtModuleLoadData(&m7, buf);
                    INFO("cubin in memory: ocrtModuleLoadData=%d", r_mem_ocrt);
                    if (r_mem_ocrt == 0) ocrtModuleUnload(m7);
                    m7 = NULL;
                }
                free(buf);
                fclose(f);
            }
        }

        if (ptx_path != NULL) {
            void *drv_ptx = NULL;
            ocrt_module o_ptx = NULL;
            int r_o = ocrtModuleLoad(&o_ptx, ptx_path);
            int r_d = dd.cuModuleLoad(&drv_ptx, ptx_path);
            INFO("ptx file: ocrtModuleLoad=%d driver-direct=%d "
                 "(driver JIT-compiles PTX for the current device)", r_o, r_d);
            if ((r_o == 0) != (r_d == 0)) g_mismatches++;
            if (r_o == 0) ocrtModuleUnload(o_ptx);
            if (r_d == 0) dd.cuModuleUnload(drv_ptx);
        } else {
            INFO("ptx file: SKIP (no path given)");
        }
        if (drv_mod != NULL) dd.cuModuleUnload(drv_mod);
    }

    /* -- cleanup ---------------------------------------------------------- */
    ocrtModuleUnload(mod);
    drv_direct_release(&dd);
    ocrtShutdown();
    printf("== DIFFPROBE DONE (mismatch axes recorded: %d) ==\n",
           g_mismatches);
    return 0;
}
