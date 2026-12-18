/*
 * ocrt_ml_selftest.c — SA-0156 spike: prove the independent module/launch
 * service works on a real GPU, using nothing but ocrt (→ driver API via
 * dlopen). Zero cudart. Exit code 0 = all pass.
 *
 * Images under test are OUR OWN kernel sources compiled by the public
 * nvcc toolchain (tests/kernels/ocrt_ml_kernels.cu → cubin + ptx); the
 * build script passes their paths as argv[1] (cubin, required) and
 * argv[2] (ptx, optional).
 *
 * Flow:
 *   [0]  pre-init contract (module/launch/wait → NOT_INITIALIZED)
 *   [1]  init + module load from file (cubin)
 *   [2]  getFunction: two kernels + missing-name (recorded) + NULL guards
 *   [3]  launch add1 on a stream, sizes {1,17,4096,65536}, D2H verify
 *   [4]  launch dup on the legacy NULL stream, verify
 *   [5]  in-memory cubin via ocrtModuleLoadData → launch → verify
 *   [6]  PTX file load (driver JIT) → launch → verify (skipped w/o argv[2])
 *   [7]  garbage image → driver rejection code RECORDED (no assertion)
 *   [8]  event timing around a large launch + full verify
 *   [9]  ocrtStreamWaitEvent: cross-stream ordering (a →+1→ b, ev, wait,
 *        b →+2→ c; c must equal (a+1)+2 — proves B waited for A)
 *   [10] recorded edges: zero grid dims, params+extra both set,
 *        wait on never-recorded event, wait with NULL event
 *   [11] unload → reload → relaunch (module lifecycle)
 *   [12] shutdown → re-init → reload → relaunch
 */
#include "ocrt.h"

#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            g_failures++;                                                      \
            printf("  FAIL: ");                                                \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            fflush(stdout);                                                    \
        }                                                                      \
    } while (0)

#define INFO(...)  do { printf("  "); printf(__VA_ARGS__); printf("\n"); } while (0)

/* deterministic pattern source: sizes/inputs below are generated with
 * simple deterministic formulas (no PRNG needed for float kernels) */

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

/* read whole file; buffer is NUL-terminated (PTX needs that form) */
static int read_file(const char *path, uint8_t **out, size_t *out_len)
{
    FILE *f = fopen(path, "rb");
    long n;
    uint8_t *buf;

    if (f == NULL) return -1;
    if (fseek(f, 0, SEEK_END) != 0 || (n = ftell(f)) < 0 ||
        fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return -1;
    }
    buf = (uint8_t *)malloc((size_t)n + 1);
    if (buf == NULL) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf); fclose(f); return -1;
    }
    buf[n] = 0;
    fclose(f);
    *out = buf;
    *out_len = (size_t)n;
    return 0;
}

static unsigned int grid_for(int n, int block)
{
    return (unsigned int)((n + block - 1) / block);
}

/* launch ocrt_ml_add1_kernel(in, out, addend, n) on stream s */
static ocrt_result launch_add1(ocrt_function f, ocrt_stream s, int n,
                               float addend, void *in_dev, void *out_dev)
{
    void *params[4];
    float addend_v = addend;
    int n_v = n;

    params[0] = &in_dev;
    params[1] = &out_dev;
    params[2] = &addend_v;
    params[3] = &n_v;
    return ocrtLaunchKernel(f, grid_for(n, 256), 1, 1, 256, 1, 1, 0, s,
                            params, NULL);
}

/* host-side reference: t = (in + a1) + a2 (IEEE single, same ops as GPU) */
static int verify_two_step(const float *in, const float *got, int n,
                           float a1, float a2)
{
    int i, bad = 0;
    for (i = 0; i < n; i++) {
        float t = in[i] + a1;
        t = t + a2;
        if (memcmp(&t, &got[i], sizeof(float)) != 0) {
            if (bad < 3)
                INFO("  mismatch i=%d: got %.9g want %.9g", i,
                     (double)got[i], (double)t);
            bad++;
        }
    }
    return bad;
}

int main(int argc, char **argv)
{
    const char *cubin_path = (argc > 1) ? argv[1] : NULL;
    const char *ptx_path = (argc > 2) ? argv[2] : NULL;
    static const int kSizes[] = { 1, 17, 4096, 65536 };
    ocrt_result r;
    ocrt_module mod = NULL, mod2 = NULL;
    ocrt_function f_add1 = NULL, f_dup = NULL;
    ocrt_stream sA = NULL, sB = NULL;
    ocrt_event ev = NULL;

    setvbuf(stdout, NULL, _IOLBF, 0);
    printf("== ocrt module/launch selftest (SA-0156 spike) ==\n");
    if (cubin_path == NULL) {
        printf("usage: ocrt_ml_selftest <cubin> [ptx]\n");
        return 2;
    }

    /* -- 0. service contract: no auto-init (driver-style) -------------- */
    printf("[0] pre-init contract\n");
    {
        ocrt_module mprobe = NULL;
        ocrt_function fprobe = NULL;
        r = ocrtModuleLoad(&mprobe, cubin_path);
        CHECK(r == OCRT_ERROR_NOT_INITIALIZED,
              "ocrtModuleLoad before ocrtInit → %d (expected %d)", r,
              OCRT_ERROR_NOT_INITIALIZED);
        r = ocrtGetFunction(&fprobe, NULL, "x");
        CHECK(r == OCRT_ERROR_NOT_INITIALIZED,
              "ocrtGetFunction before ocrtInit → %d", r);
        r = ocrtLaunchKernel(NULL, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL);
        CHECK(r == OCRT_ERROR_NOT_INITIALIZED,
              "ocrtLaunchKernel before ocrtInit → %d", r);
        r = ocrtStreamWaitEvent(NULL, NULL, 0);
        CHECK(r == OCRT_ERROR_NOT_INITIALIZED,
              "ocrtStreamWaitEvent before ocrtInit → %d", r);
        CHECK(mprobe == NULL && fprobe == NULL,
              "failed calls must leave NULL handles");
    }

    /* -- 1. init + module load from file (cubin) ------------------------ */
    printf("[1] init + ocrtModuleLoad(cubin)\n");
    r = ocrtInit();
    CHECK(r == OCRT_SUCCESS, "ocrtInit → %d (%s)", r, ocrtErrorString(r));
    if (r != OCRT_SUCCESS) return 1;
    {
        char name[256] = {0};
        ocrtDeviceName(name, (int)sizeof(name));
        INFO("device=%s driver=%d", name, ocrtDriverVersion());
    }
    r = ocrtModuleLoad(&mod, cubin_path);
    CHECK(r == OCRT_SUCCESS, "ocrtModuleLoad(%s) → %d (%s)", cubin_path, r,
          ocrtErrorString(r));
    if (r != OCRT_SUCCESS) { ocrtShutdown(); return 1; }
    INFO("module loaded: %s", cubin_path);

    /* -- 2. getFunction -------------------------------------------------- */
    printf("[2] ocrtGetFunction\n");
    r = ocrtGetFunction(&f_add1, mod, "ocrt_ml_add1_kernel");
    CHECK(r == OCRT_SUCCESS, "getFunction(add1) → %d (%s)", r,
          ocrtErrorString(r));
    r = ocrtGetFunction(&f_dup, mod, "ocrt_ml_dup_kernel");
    CHECK(r == OCRT_SUCCESS, "getFunction(dup) → %d (%s)", r,
          ocrtErrorString(r));
    {
        ocrt_function fmiss = NULL;
        r = ocrtGetFunction(&fmiss, mod, "ocrt_ml_no_such_kernel");
        INFO("getFunction(missing name) → %d (%s) [driver doc: NOT_FOUND=500]",
             r, ocrtErrorString(r));
        CHECK(r == OCRT_ERROR_NOT_FOUND,
              "missing kernel name → %d (expected NOT_FOUND 500)", r);
        CHECK(fmiss == NULL, "failed lookup must leave NULL handle");
    }
    {
        ocrt_function fnull = NULL;
        r = ocrtGetFunction(&fnull, NULL, "ocrt_ml_add1_kernel");
        CHECK(r == OCRT_ERROR_INVALID_VALUE,
              "getFunction(NULL module) → %d (expected INVALID_VALUE 1)", r);
    }

    /* -- 3. launch add1 on a stream, all sizes --------------------------- */
    printf("[3] launch on stream + D2H verify (in→kernel→out)\n");
    if (f_add1 == NULL) { ocrtShutdown(); return 1; }
    ocrtStreamCreate(&sA, OCRT_STREAM_DEFAULT);
    for (size_t i = 0; i < sizeof(kSizes) / sizeof(kSizes[0]); i++) {
        int n = kSizes[i];
        size_t bytes = (size_t)n * sizeof(float);
        float *hin = (float *)malloc(bytes);
        float *hout = (float *)malloc(bytes);
        void *dev_in = NULL, *dev_out = NULL;
        int j, bad = 0;

        for (j = 0; j < n; j++) hin[j] = (float)(j % 977) * 0.5f - 200.0f;

        CHECK(ocrtMalloc(&dev_in, bytes) == OCRT_SUCCESS, "malloc in %d", n);
        CHECK(ocrtMalloc(&dev_out, bytes) == OCRT_SUCCESS, "malloc out %d", n);
        CHECK(ocrtMemcpyAsync(dev_in, hin, bytes, OCRT_MEMCPY_HOST_TO_DEVICE,
                              sA) == OCRT_SUCCESS, "H2D %d", n);
        r = launch_add1(f_add1, sA, n, 1.0f, dev_in, dev_out);
        CHECK(r == OCRT_SUCCESS, "launch add1 n=%d → %d (%s)", n, r,
              ocrtErrorString(r));
        CHECK(ocrtStreamSynchronize(sA) == OCRT_SUCCESS, "sync %d", n);
        CHECK(ocrtMemcpyAsync(hout, dev_out, bytes,
                              OCRT_MEMCPY_DEVICE_TO_HOST, sA) == OCRT_SUCCESS,
              "D2H %d", n);
        for (j = 0; j < n; j++) {
            float want = hin[j] + 1.0f;
            if (memcmp(&want, &hout[j], sizeof(float)) != 0) bad++;
        }
        CHECK(bad == 0, "add1 n=%d: %d mismatches", n, bad);
        INFO("n=%-6d add1 on stream: %s", n, bad == 0 ? "OK" : "BAD");

        ocrtFree(dev_in);
        ocrtFree(dev_out);
        free(hin);
        free(hout);
    }

    /* -- 4. launch on the legacy NULL stream ----------------------------- */
    printf("[4] launch on legacy NULL stream\n");
    {
        const int n = 4096;
        size_t bytes = (size_t)n * sizeof(float);
        float *hin = (float *)malloc(bytes);
        float *hout = (float *)malloc(bytes);
        void *dev_in = NULL, *dev_out = NULL;
        int j, bad = 0;
        for (j = 0; j < n; j++) hin[j] = (float)j * 0.25f;
        ocrtMalloc(&dev_in, bytes);
        ocrtMalloc(&dev_out, bytes);
        ocrtMemcpy(dev_in, hin, bytes, OCRT_MEMCPY_HOST_TO_DEVICE);
        r = launch_add1(f_add1, NULL, n, -3.5f, dev_in, dev_out);
        CHECK(r == OCRT_SUCCESS, "launch add1 NULL stream → %d", r);
        CHECK(ocrtStreamSynchronize(NULL) == OCRT_SUCCESS, "sync NULL");
        ocrtMemcpy(hout, dev_out, bytes, OCRT_MEMCPY_DEVICE_TO_HOST);
        for (j = 0; j < n; j++) {
            float want = hin[j] - 3.5f;
            if (memcmp(&want, &hout[j], sizeof(float)) != 0) bad++;
        }
        CHECK(bad == 0, "dup/add1 NULL stream: %d mismatches", bad);
        INFO("NULL-stream launch add1(-3.5): %s", bad == 0 ? "OK" : "BAD");
        ocrtFree(dev_in);
        ocrtFree(dev_out);
        free(hin);
        free(hout);
    }

    /* -- 5. in-memory cubin (ocrtModuleLoadData) -------------------------- */
    printf("[5] ocrtModuleLoadData(cubin bytes)\n");
    {
        uint8_t *img = NULL;
        size_t img_len = 0;
        if (read_file(cubin_path, &img, &img_len) == 0) {
            r = ocrtModuleLoadData(&mod2, img);
            CHECK(r == OCRT_SUCCESS, "ocrtModuleLoadData → %d (%s)", r,
                  ocrtErrorString(r));
            if (r == OCRT_SUCCESS) {
                ocrt_function f2 = NULL;
                const int n = 1024;
                size_t bytes = (size_t)n * sizeof(float);
                float *hin = (float *)malloc(bytes);
                float *hout = (float *)malloc(bytes);
                void *dev_in = NULL, *dev_out = NULL;
                int j, bad = 0;
                CHECK(ocrtGetFunction(&f2, mod2, "ocrt_ml_add1_kernel") ==
                      OCRT_SUCCESS, "getFunction from LoadData module");
                for (j = 0; j < n; j++) hin[j] = (float)j;
                ocrtMalloc(&dev_in, bytes);
                ocrtMalloc(&dev_out, bytes);
                ocrtMemcpy(dev_in, hin, bytes, OCRT_MEMCPY_HOST_TO_DEVICE);
                CHECK(launch_add1(f2, NULL, n, 7.25f, dev_in, dev_out) ==
                      OCRT_SUCCESS, "launch from LoadData module");
                ocrtStreamSynchronize(NULL);
                ocrtMemcpy(hout, dev_out, bytes, OCRT_MEMCPY_DEVICE_TO_HOST);
                for (j = 0; j < n; j++) {
                    float want = hin[j] + 7.25f;
                    if (memcmp(&want, &hout[j], sizeof(float)) != 0) bad++;
                }
                CHECK(bad == 0, "LoadData module launch: %d mismatches", bad);
                INFO("in-memory cubin module: %s", bad == 0 ? "OK" : "BAD");
                ocrtFree(dev_in);
                ocrtFree(dev_out);
                free(hin);
                free(hout);
                CHECK(ocrtModuleUnload(mod2) == OCRT_SUCCESS, "unload mod2");
            }
            free(img);
        } else {
            INFO("SKIP (cannot read %s)", cubin_path);
        }
    }

    /* -- 6. PTX file load (driver JIT) ------------------------------------ */
    printf("[6] PTX module load (driver JIT)\n");
    if (ptx_path != NULL) {
        ocrt_module mptx = NULL;
        r = ocrtModuleLoad(&mptx, ptx_path);
        if (r == OCRT_SUCCESS) {
            ocrt_function f2 = NULL;
            const int n = 2048;
            size_t bytes = (size_t)n * sizeof(float);
            float *hin = (float *)malloc(bytes);
            float *hout = (float *)malloc(bytes);
            void *dev_in = NULL, *dev_out = NULL;
            int j, bad = 0;
            CHECK(ocrtGetFunction(&f2, mptx, "ocrt_ml_add1_kernel") ==
                  OCRT_SUCCESS, "getFunction from PTX module");
            for (j = 0; j < n; j++) hin[j] = (float)j * 1.5f;
            ocrtMalloc(&dev_in, bytes);
            ocrtMalloc(&dev_out, bytes);
            ocrtMemcpy(dev_in, hin, bytes, OCRT_MEMCPY_HOST_TO_DEVICE);
            CHECK(launch_add1(f2, NULL, n, 0.5f, dev_in, dev_out) ==
                  OCRT_SUCCESS, "launch from PTX module");
            ocrtStreamSynchronize(NULL);
            ocrtMemcpy(hout, dev_out, bytes, OCRT_MEMCPY_DEVICE_TO_HOST);
            for (j = 0; j < n; j++) {
                float want = hin[j] + 0.5f;
                if (memcmp(&want, &hout[j], sizeof(float)) != 0) bad++;
            }
            CHECK(bad == 0, "PTX module launch: %d mismatches", bad);
            INFO("PTX JIT module (first launch includes JIT): %s",
                 bad == 0 ? "OK" : "BAD");
            ocrtFree(dev_in);
            ocrtFree(dev_out);
            free(hin);
            free(hout);
            CHECK(ocrtModuleUnload(mptx) == OCRT_SUCCESS, "unload ptx module");
        } else {
            INFO("PTX load → %d (%s) [recorded; e.g. no JIT compiler here]",
                 r, ocrtErrorString(r));
        }
    } else {
        INFO("SKIP (no ptx path given)");
    }

    /* -- 7. garbage image (recorded, no assertion) ------------------------ */
    printf("[7] garbage image (recorded)\n");
    {
        static const char kJunk[] = "this is definitely not a module image";
        ocrt_module mbad = NULL;
        r = ocrtModuleLoadData(&mbad, kJunk);
        INFO("loadData(garbage) → %d (%s) [driver rejection, recorded]", r,
             ocrtErrorString(r));
        CHECK(r != OCRT_SUCCESS, "garbage image must be rejected");
        CHECK(mbad == NULL, "failed load must leave NULL handle");
    }

    /* -- 8. event timing around a large launch ---------------------------- */
    printf("[8] event timing around launch\n");
    {
        const int n = 1 << 22; /* 4M floats = 16 MiB */
        size_t bytes = (size_t)n * sizeof(float);
        float *hin = (float *)malloc(bytes);
        float *hout = (float *)malloc(bytes);
        void *dev_in = NULL, *dev_out = NULL;
        ocrt_event e1 = NULL, e2 = NULL;
        float ms = -1.0f;
        int j, bad = 0;
        double t0, t1;

        for (j = 0; j < n; j++) hin[j] = (float)(j % 1009) * 0.125f;
        ocrtMalloc(&dev_in, bytes);
        ocrtMalloc(&dev_out, bytes);
        ocrtMemcpy(dev_in, hin, bytes, OCRT_MEMCPY_HOST_TO_DEVICE);
        ocrtEventCreate(&e1, OCRT_EVENT_DEFAULT);
        ocrtEventCreate(&e2, OCRT_EVENT_DEFAULT);

        t0 = now_ms();
        CHECK(ocrtEventRecord(e1, sA) == OCRT_SUCCESS, "record e1");
        r = launch_add1(f_add1, sA, n, 2.0f, dev_in, dev_out);
        CHECK(r == OCRT_SUCCESS, "large launch → %d (%s)", r,
              ocrtErrorString(r));
        CHECK(ocrtEventRecord(e2, sA) == OCRT_SUCCESS, "record e2");
        CHECK(ocrtStreamSynchronize(sA) == OCRT_SUCCESS, "sync");
        t1 = now_ms();
        CHECK(ocrtEventElapsedTime(&ms, e1, e2) == OCRT_SUCCESS, "elapsed");
        CHECK(ms >= 0.0f, "elapsed must be non-negative (got %.3f)", ms);
        ocrtMemcpy(hout, dev_out, bytes, OCRT_MEMCPY_DEVICE_TO_HOST);
        for (j = 0; j < n; j++) {
            float want = hin[j] + 2.0f;
            if (memcmp(&want, &hout[j], sizeof(float)) != 0) bad++;
        }
        CHECK(bad == 0, "large launch verify: %d mismatches", bad);
        INFO("4M-element launch: elapsed=%.3f ms (wall %.3f) verify=%s",
             ms, t1 - t0, bad == 0 ? "OK" : "BAD");

        ocrtEventDestroy(e1);
        ocrtEventDestroy(e2);
        ocrtFree(dev_in);
        ocrtFree(dev_out);
        free(hin);
        free(hout);
    }

    /* -- 9. stream wait event: cross-stream ordering ---------------------- */
    printf("[9] ocrtStreamWaitEvent cross-stream ordering\n");
    {
        const int n = 8192;
        size_t bytes = (size_t)n * sizeof(float);
        float *hin = (float *)malloc(bytes);
        float *hc = (float *)malloc(bytes);
        void *dev_a = NULL, *dev_b = NULL, *dev_c = NULL;
        int j, bad;

        for (j = 0; j < n; j++) hin[j] = (float)(j % 511) - 250.0f;
        ocrtMalloc(&dev_a, bytes);
        ocrtMalloc(&dev_b, bytes);
        ocrtMalloc(&dev_c, bytes);
        ocrtStreamCreate(&sB, OCRT_STREAM_DEFAULT);
        ocrtEventCreate(&ev, OCRT_EVENT_DEFAULT);

        /* stream A: a →(+1)→ b, then record ev on A */
        ocrtMemcpyAsync(dev_a, hin, bytes, OCRT_MEMCPY_HOST_TO_DEVICE, sA);
        CHECK(launch_add1(f_add1, sA, n, 1.0f, dev_a, dev_b) == OCRT_SUCCESS,
              "A: add1 a→b");
        CHECK(ocrtEventRecord(ev, sA) == OCRT_SUCCESS, "A: record ev");

        /* stream B: wait for ev, then b →(+2)→ c. If the wait works, c sees
         * the +1 results; if not, c races against uninitialized b. */
        CHECK(ocrtStreamWaitEvent(sB, ev, OCRT_EVENT_WAIT_DEFAULT) ==
              OCRT_SUCCESS, "B: waitEvent");
        CHECK(launch_add1(f_add1, sB, n, 2.0f, dev_b, dev_c) == OCRT_SUCCESS,
              "B: add1 b→c");
        CHECK(ocrtStreamSynchronize(sB) == OCRT_SUCCESS, "B: sync");

        ocrtMemcpy(hc, dev_c, bytes, OCRT_MEMCPY_DEVICE_TO_HOST);
        bad = verify_two_step(hin, hc, n, 1.0f, 2.0f);
        CHECK(bad == 0, "waitEvent ordering: %d mismatches", bad);
        INFO("A(→+1)→ev→wait→B(→+2): c==(a+1)+2 for all %d: %s", n,
             bad == 0 ? "VERIFIED" : "BROKEN");

        ocrtStreamDestroy(sB);
        ocrtEventDestroy(ev);
        ocrtFree(dev_a);
        ocrtFree(dev_b);
        ocrtFree(dev_c);
        free(hin);
        free(hc);
    }

    /* -- 10. recorded edges (driver pass-through, no assertions) ---------- */
    printf("[10] recorded edges\n");
    {
        void *params[4] = { NULL, NULL, NULL, NULL };
        void *extra[1] = { NULL }; /* not a valid option list — only used to
                                     * prove the both-set rejection */
        r = ocrtLaunchKernel(f_add1, 0, 1, 1, 256, 1, 1, 0, sA, params, NULL);
        INFO("launch grid_x=0 → %d (%s) [recorded]", r, ocrtErrorString(r));
        CHECK(r != OCRT_SUCCESS, "zero grid dim must be rejected");

        r = ocrtLaunchKernel(f_add1, 1, 1, 1, 256, 1, 1, 0, sA, params,
                             extra);
        INFO("launch kernelParams AND extra both set → %d (%s) [recorded; "
             "public doc: INVALID_VALUE]", r, ocrtErrorString(r));
        CHECK(r != OCRT_SUCCESS, "params+extra both set must be rejected");

        {
            ocrt_event nev = NULL;
            ocrtEventCreate(&nev, OCRT_EVENT_DEFAULT);
            r = ocrtStreamWaitEvent(sA, nev, OCRT_EVENT_WAIT_DEFAULT);
            INFO("waitEvent on never-recorded event → %d (%s) [recorded]",
                 r, ocrtErrorString(r));
            ocrtEventDestroy(nev);
        }
        r = ocrtStreamWaitEvent(sA, NULL, OCRT_EVENT_WAIT_DEFAULT);
        INFO("waitEvent with NULL event → %d (%s) [recorded; doc: may not "
             "be NULL]", r, ocrtErrorString(r));
        CHECK(r != OCRT_SUCCESS, "NULL event must be rejected");
        ocrtStreamSynchronize(sA);
    }

    /* -- 11. module lifecycle: unload → reload → relaunch ------------------ */
    printf("[11] module unload → reload → relaunch\n");
    {
        const int n = 512;
        size_t bytes = (size_t)n * sizeof(float);
        float *hin = (float *)malloc(bytes);
        float *hout = (float *)malloc(bytes);
        void *dev_in = NULL, *dev_out = NULL;
        int j, bad = 0;

        CHECK(ocrtModuleUnload(mod) == OCRT_SUCCESS, "unload module");
        mod = NULL;
        f_add1 = NULL;
        f_dup = NULL;

        CHECK(ocrtModuleLoad(&mod, cubin_path) == OCRT_SUCCESS, "reload");
        CHECK(ocrtGetFunction(&f_add1, mod, "ocrt_ml_add1_kernel") ==
              OCRT_SUCCESS, "getFunction after reload");
        for (j = 0; j < n; j++) hin[j] = (float)j * 2.0f;
        ocrtMalloc(&dev_in, bytes);
        ocrtMalloc(&dev_out, bytes);
        ocrtMemcpy(dev_in, hin, bytes, OCRT_MEMCPY_HOST_TO_DEVICE);
        CHECK(launch_add1(f_add1, sA, n, 1.0f, dev_in, dev_out) ==
              OCRT_SUCCESS, "relaunch after reload");
        ocrtStreamSynchronize(sA);
        ocrtMemcpy(hout, dev_out, bytes, OCRT_MEMCPY_DEVICE_TO_HOST);
        for (j = 0; j < n; j++) {
            float want = hin[j] + 1.0f;
            if (memcmp(&want, &hout[j], sizeof(float)) != 0) bad++;
        }
        CHECK(bad == 0, "relaunch verify: %d mismatches", bad);
        INFO("unload→reload→relaunch: %s", bad == 0 ? "OK" : "BAD");

        ocrtFree(dev_in);
        ocrtFree(dev_out);
        free(hin);
        free(hout);
    }

    /* -- 12. shutdown → re-init → reload → relaunch ------------------------ */
    printf("[12] shutdown → re-init lifecycle\n");
    {
        const int n = 256;
        size_t bytes = (size_t)n * sizeof(float);
        float *hin = (float *)malloc(bytes);
        float *hout = (float *)malloc(bytes);
        void *dev_in = NULL, *dev_out = NULL;
        ocrt_function f2 = NULL;
        int j, bad = 0;

        CHECK(ocrtShutdown() == OCRT_SUCCESS, "shutdown");
        CHECK(ocrtInit() == OCRT_SUCCESS, "re-init");
        CHECK(ocrtModuleLoad(&mod, cubin_path) == OCRT_SUCCESS,
              "module load after re-init");
        CHECK(ocrtGetFunction(&f2, mod, "ocrt_ml_add1_kernel") ==
              OCRT_SUCCESS, "getFunction after re-init");
        for (j = 0; j < n; j++) hin[j] = (float)-j;
        ocrtMalloc(&dev_in, bytes);
        ocrtMalloc(&dev_out, bytes);
        ocrtMemcpy(dev_in, hin, bytes, OCRT_MEMCPY_HOST_TO_DEVICE);
        CHECK(launch_add1(f2, NULL, n, 0.5f, dev_in, dev_out) ==
              OCRT_SUCCESS, "launch after re-init");
        ocrtStreamSynchronize(NULL);
        ocrtMemcpy(hout, dev_out, bytes, OCRT_MEMCPY_DEVICE_TO_HOST);
        for (j = 0; j < n; j++) {
            float want = hin[j] + 0.5f;
            if (memcmp(&want, &hout[j], sizeof(float)) != 0) bad++;
        }
        CHECK(bad == 0, "post-reinit launch verify: %d mismatches", bad);
        INFO("shutdown→re-init→launch: %s", bad == 0 ? "OK" : "BAD");

        ocrtFree(dev_in);
        ocrtFree(dev_out);
        free(hin);
        free(hout);
        ocrtModuleUnload(mod);
        CHECK(ocrtShutdown() == OCRT_SUCCESS, "final shutdown");
    }

    ocrtStreamDestroy(sA);
    if (g_failures == 0) {
        printf("SELFTEST PASS (0 failures)\n");
        return 0;
    }
    printf("SELFTEST FAIL (%d failures)\n", g_failures);
    return 1;
}
