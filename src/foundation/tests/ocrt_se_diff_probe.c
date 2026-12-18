/*
 * ocrt_se_diff_probe.c — SA-0155 spike: behavioral differential probe for
 * the streams/events service — ocrt (independent, driver-API-only) vs the
 * official runtime API (cudaStream family, cudaEvent family, cudaMemcpyAsync).
 *
 * ⚠ TEST-ONLY OBSERVER — NOT part of the foundation.
 *   This probe deliberately links the official libcudart so it can *observe
 *   official public behavior* (AGENTS.md §6: differential testing = compare
 *   behavior with the official implementation's documented/observable
 *   behavior, never with its implementation). The foundation tree
 *   (src/foundation/ocrt/) contains zero cudart references — enforced by
 *   build_and_run.sh red-line checks (gcc -E grep + ldd).
 *
 * Clean-room: only public documented API surface is called on both sides.
 * Mismatches are *recorded*, not asserted away — the point is to observe
 * and document. Exit code 0 = probe completed.
 */
#include "ocrt.h"

#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 */

#include <cuda_runtime.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_mismatches = 0; /* axes where official and ocrt diverge (recorded) */

#define INFO(...)  do { printf("  "); printf(__VA_ARGS__); printf("\n"); fflush(stdout); } while (0)

static uint64_t g_xs = 0x853c49e6748fea9bULL; /* same PRNG as SA-0154 tests */
static uint64_t xs_next(void)
{
    g_xs ^= g_xs >> 12;
    g_xs ^= g_xs << 25;
    g_xs ^= g_xs >> 27;
    return g_xs * 0x2545F4914F6CDD1DULL;
}

static void fill_pattern(uint8_t *buf, size_t n)
{
    for (size_t i = 0; i < n; i++) buf[i] = (uint8_t)(xs_next() >> 33);
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

int main(void)
{
    int runtime_v = 0, driver_v = 0;
    char name[256] = {0};

    setvbuf(stdout, NULL, _IOLBF, 0);
    printf("== ocrt streams/events vs official runtime — differential probe (SA-0155) ==\n");
    printf("   (observer tool: links cudart ONLY to observe official behavior)\n");

    if (ocrtInit() != OCRT_SUCCESS) { printf("PROBE FAIL: ocrtInit\n"); return 1; }
    cudaFree(NULL); /* nudge cudart init */

    /* -- 0. environment -------------------------------------------------- */
    printf("[0] environment\n");
    cudaRuntimeGetVersion(&runtime_v);
    driver_v = ocrtDriverVersion();
    ocrtDeviceName(name, (int)sizeof(name));
    INFO("cudart version=%d  driver(ocrt) version=%d  device=%s", runtime_v, driver_v, name);

    /* -- 1. streamed async round-trip parity ------------------------------
     * Same pattern, same sizes: cudaMemcpyAsync on a cudaStream vs
     * ocrtMemcpyAsync on an ocrt_stream. Compare final data. */
    printf("[1] streamed async round-trip parity\n");
    {
        static const size_t kSizes[] = { 1, 17, 4096, 1u << 20 };
        for (size_t i = 0; i < sizeof(kSizes) / sizeof(kSizes[0]); i++) {
            size_t bytes = kSizes[i];
            uint8_t *src = (uint8_t *)malloc(bytes);
            uint8_t *bo = (uint8_t *)malloc(bytes), *bc = (uint8_t *)malloc(bytes);
            void *dev_o = NULL, *dev_c = NULL;
            ocrt_stream so = NULL;
            cudaStream_t sc = NULL;
            int ok_o, ok_c;
            fill_pattern(src, bytes);

            ocrtStreamCreate(&so, OCRT_STREAM_DEFAULT);
            cudaStreamCreate(&sc);
            ocrtMalloc(&dev_o, bytes);
            cudaMalloc(&dev_c, bytes);

            ocrtMemcpyAsync(dev_o, src, bytes, OCRT_MEMCPY_HOST_TO_DEVICE, so);
            ocrtStreamSynchronize(so);
            ocrtMemcpyAsync(bo, dev_o, bytes, OCRT_MEMCPY_DEVICE_TO_HOST, so);
            ocrtStreamSynchronize(so);

            cudaMemcpyAsync(dev_c, src, bytes, cudaMemcpyHostToDevice, sc);
            cudaStreamSynchronize(sc);
            cudaMemcpyAsync(bc, dev_c, bytes, cudaMemcpyDeviceToHost, sc);
            cudaStreamSynchronize(sc);

            ok_o = memcmp(src, bo, bytes) == 0;
            ok_c = memcmp(src, bc, bytes) == 0;
            INFO("size %-8zu ocrt=%s cuda=%s", bytes, ok_o ? "OK" : "BAD",
                 ok_c ? "OK" : "BAD");
            if (!ok_o || !ok_c) g_mismatches++;

            ocrtStreamDestroy(so);
            cudaStreamDestroy(sc);
            ocrtFree(dev_o);
            cudaFree(dev_c);
            free(src); free(bo); free(bc);
        }
    }

    /* -- 2. query semantics after queuing async work -----------------------
     * Query immediately after a large pageable async H2D. Pageable staging
     * means "ready or not-ready" is timing-dependent on BOTH sides — we
     * record the observed pair; a mismatch is only flagged if one side
     * reports an *error* or if both sides ran but codes disagree in shape
     * (success vs not-ready pattern recorded honestly, incl. the race). */
    printf("[2] stream query right after queuing (large pageable async H2D)\n");
    {
        const size_t N = 64u << 20;
        uint8_t *src = (uint8_t *)malloc(N);
        void *dev_o = NULL, *dev_c = NULL;
        ocrt_stream so = NULL;
        cudaStream_t sc = NULL;
        fill_pattern(src, N);
        ocrtMalloc(&dev_o, N);
        cudaMalloc(&dev_c, N);
        ocrtStreamCreate(&so, OCRT_STREAM_DEFAULT);
        cudaStreamCreate(&sc);

        ocrt_result ro = ocrtMemcpyAsync(dev_o, src, N, OCRT_MEMCPY_HOST_TO_DEVICE, so);
        cudaError_t rc = cudaMemcpyAsync(dev_c, src, N, cudaMemcpyHostToDevice, sc);
        ocrt_result qo = ocrtStreamQuery(so);
        cudaError_t qc = cudaStreamQuery(sc);
        INFO("queue: ocrt=%d cuda=%d | query: ocrt=%d (%s) cuda=%d (%s)",
             (int)ro, (int)rc, (int)qo, ocrtErrorString(qo), (int)qc,
             cudaGetErrorString(qc));
        if (qo == OCRT_ERROR_NOT_READY && qc == cudaSuccess) {
            INFO("  → ocrt NOT_READY / cuda ready: recorded (pageable staging race, not necessarily a semantic difference)");
        } else if (qo == OCRT_SUCCESS && qc == cudaErrorNotReady) {
            INFO("  → ocrt ready / cuda NOT_READY: recorded (race the other way)");
        } else if ((qo == OCRT_SUCCESS) != (qc == cudaSuccess)) {
            g_mismatches++;
            INFO("  → readiness diverged beyond expected race — investigate");
        } else {
            INFO("  → same readiness shape (%s)",
                 qo == OCRT_SUCCESS ? "both ready" : "both not-ready");
        }
        ocrtStreamSynchronize(so);
        cudaStreamSynchronize(sc);
        qo = ocrtStreamQuery(so);
        qc = cudaStreamQuery(sc);
        INFO("after sync: ocrt=%d cuda=%d", (int)qo, (int)qc);
        if (qo != OCRT_SUCCESS || qc != cudaSuccess) {
            g_mismatches++;
            INFO("  → query after sync must be success on both sides");
        }
        ocrtStreamDestroy(so);
        cudaStreamDestroy(sc);
        ocrtFree(dev_o);
        cudaFree(dev_c);
        free(src);
    }

    /* -- 3. event elapsed-time parity -------------------------------------- */
    printf("[3] event elapsed time (same work sandwiched)\n");
    {
        const size_t N = 4u << 20;
        uint8_t *src = (uint8_t *)malloc(N);
        void *dev_o = NULL, *dev_c = NULL;
        ocrt_stream so = NULL;
        cudaStream_t sc = NULL;
        ocrt_event es = NULL, ee = NULL;
        cudaEvent_t cs = NULL, ce = NULL;
        float ms_o = -1.0f, ms_c = -1.0f;
        fill_pattern(src, N);
        ocrtMalloc(&dev_o, N);
        cudaMalloc(&dev_c, N);
        ocrtStreamCreate(&so, OCRT_STREAM_DEFAULT);
        cudaStreamCreate(&sc);
        ocrtEventCreate(&es, OCRT_EVENT_DEFAULT);
        ocrtEventCreate(&ee, OCRT_EVENT_DEFAULT);
        cudaEventCreate(&cs);
        cudaEventCreate(&ce);

        /* warm both streams so the measured window is comparable */
        ocrtMemcpyAsync(dev_o, src, N, OCRT_MEMCPY_HOST_TO_DEVICE, so);
        ocrtStreamSynchronize(so);
        cudaMemcpyAsync(dev_c, src, N, cudaMemcpyHostToDevice, sc);
        cudaStreamSynchronize(sc);

        double t0 = now_ms();
        ocrtEventRecord(es, so);
        ocrtMemsetAsync(dev_o, 0x3C, N, so);
        ocrtMemcpyAsync(dev_o, src, N, OCRT_MEMCPY_HOST_TO_DEVICE, so);
        ocrtEventRecord(ee, so);
        ocrtEventSynchronize(ee);
        double t1 = now_ms();
        ocrtEventElapsedTime(&ms_o, es, ee);

        cudaEventRecord(cs, sc);
        cudaMemsetAsync(dev_c, 0x3C, N, sc);
        cudaMemcpyAsync(dev_c, src, N, cudaMemcpyHostToDevice, sc);
        cudaEventRecord(ce, sc);
        cudaEventSynchronize(ce);
        double t2 = now_ms();
        cudaEventElapsedTime(&ms_c, cs, ce);

        INFO("ocrt elapsed = %.3f ms (wall %.3f) | cuda elapsed = %.3f ms (wall %.3f)",
             ms_o, t1 - t0, ms_c, t2 - t1);
        if (ms_o < 0.0f || ms_c < 0.0f) {
            g_mismatches++;
            INFO("  → elapsed must be non-negative on both sides");
        } else {
            float ratio = (ms_o > ms_c) ? ms_o / ms_c : ms_c / ms_o;
            INFO("  → magnitude ratio (bigger/smaller) = %.1fx — same order? %s",
                 ratio, ratio < 50.0f ? "yes" : "NO — investigate");
            if (ratio >= 50.0f) g_mismatches++;
        }
        ocrtEventDestroy(es); ocrtEventDestroy(ee);
        cudaEventDestroy(cs); cudaEventDestroy(ce);
        ocrtStreamDestroy(so); cudaStreamDestroy(sc);
        ocrtFree(dev_o); cudaFree(dev_c);
        free(src);
    }

    /* -- 4. error-shape table (observed values, both sides) ---------------- */
    printf("[4] error-code shape (observed)\n");
    {
        /* invalid stream flags — runtime takes flags via ...WithFlags */
        ocrt_stream bad_s = NULL;
        cudaStream_t bad_sc = NULL;
        ocrt_result ro = ocrtStreamCreate(&bad_s, 0xFFFFFFFFu);
        cudaError_t rc = cudaStreamCreateWithFlags(&bad_sc, 0xFFFFFFFFu);
        INFO("stream create bad flags:  ocrt=%d (%s) cuda=%d (%s)", (int)ro,
             ocrtErrorString(ro), (int)rc, cudaGetErrorString(rc));
        if (ro == OCRT_SUCCESS) ocrtStreamDestroy(bad_s);
        if (rc == cudaSuccess) cudaStreamDestroy(bad_sc);
        if ((ro == OCRT_SUCCESS) != (rc == cudaSuccess)) {
            g_mismatches++;
            INFO("  → success/failure diverges");
        }

        /* 4b. event query before record */
        ocrt_event eq_o = NULL;
        cudaEvent_t eq_c = NULL;
        ocrtEventCreate(&eq_o, OCRT_EVENT_DEFAULT);
        cudaEventCreate(&eq_c);
        ocrt_result qo = ocrtEventQuery(eq_o);
        cudaError_t qc = cudaEventQuery(eq_c);
        INFO("event query never-recorded: ocrt=%d (%s) cuda=%d (%s)", (int)qo,
             ocrtErrorString(qo), (int)qc, cudaGetErrorString(qc));
        INFO("  (driver docs allow NOT_READY/INVALID_HANDLE; runtime docs say"
              " NOT_READY — observe, don't guess)");
        if ((qo == OCRT_SUCCESS) != (qc == cudaSuccess)) {
            g_mismatches++;
            INFO("  → readiness diverges on never-recorded event");
        }
        ocrtEventDestroy(eq_o);
        cudaEventDestroy(eq_c);

        /* 4c. elapsed on non-timing events */
        ocrt_event nt1 = NULL, nt2 = NULL;
        cudaEvent_t cnt1 = NULL, cnt2 = NULL;
        float ms = -1.0f;
        ocrtEventCreate(&nt1, OCRT_EVENT_DISABLE_TIMING);
        ocrtEventCreate(&nt2, OCRT_EVENT_DISABLE_TIMING);
        cudaEventCreateWithFlags(&cnt1, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&cnt2, cudaEventDisableTiming);
        ocrt_result reo = ocrtEventElapsedTime(&ms, nt1, nt2);
        cudaError_t rec = cudaEventElapsedTime(&ms, cnt1, cnt2);
        INFO("elapsed on non-timing pair: ocrt=%d (%s) cuda=%d (%s)", (int)reo,
             ocrtErrorString(reo), (int)rec, cudaGetErrorString(rec));
        if ((reo == OCRT_SUCCESS) != (rec == cudaSuccess)) {
            g_mismatches++;
            INFO("  → success/failure diverges");
        }
        ocrtEventDestroy(nt1); ocrtEventDestroy(nt2);
        cudaEventDestroy(cnt1); cudaEventDestroy(cnt2);

        /* 4d. numeric coincidence check on the shared code namespace */
        INFO("numeric: cudaSuccess=%d ocrt SUCCESS=%d | notReady=%d NOT_READY=%d"
             " | invalidValue=%d INVALID_VALUE=%d",
             (int)cudaSuccess, (int)OCRT_SUCCESS, (int)cudaErrorNotReady,
             (int)OCRT_ERROR_NOT_READY, (int)cudaErrorInvalidValue,
             (int)OCRT_ERROR_INVALID_VALUE);
    }

    /* -- 5. cross-API visibility (same primary context, completion too) ---
     * ocrt writes via its stream, official reads; official writes via its
     * stream, ocrt reads. Proves stream completion semantics are visible
     * across APIs — the compat-layer foundation. */
    printf("[5] cross-API stream completion visibility\n");
    {
        const size_t N = 1u << 20;
        uint8_t *src = (uint8_t *)malloc(N);
        uint8_t *back = (uint8_t *)malloc(N);
        void *dev = NULL;
        ocrt_stream so = NULL;
        cudaStream_t sc = NULL;
        int ok1, ok2;
        fill_pattern(src, N);
        ocrtMalloc(&dev, N);
        ocrtStreamCreate(&so, OCRT_STREAM_DEFAULT);
        cudaStreamCreate(&sc);

        /* ocrt async write → official sync+read */
        ocrtMemcpyAsync(dev, src, N, OCRT_MEMCPY_HOST_TO_DEVICE, so);
        ocrtStreamSynchronize(so);
        cudaMemcpy(back, dev, N, cudaMemcpyDeviceToHost); /* sync read */
        ok1 = memcmp(src, back, N) == 0;
        INFO("ocrt streamed H2D + cuda D2H read: %s", ok1 ? "VERIFIED" : "MISMATCH");

        /* official async write → ocrt sync+read */
        memset(back, 0, N);
        cudaMemcpyAsync(dev, src, N, cudaMemcpyHostToDevice, sc);
        cudaStreamSynchronize(sc);
        ocrtMemcpy(back, dev, N, OCRT_MEMCPY_DEVICE_TO_HOST);
        ok2 = memcmp(src, back, N) == 0;
        INFO("cuda streamed H2D + ocrt D2H read: %s", ok2 ? "VERIFIED" : "MISMATCH");

        if (!ok1 || !ok2) g_mismatches++;
        ocrtStreamDestroy(so);
        cudaStreamDestroy(sc);
        ocrtFree(dev);
        free(src); free(back);
    }

    /* -- 6. legacy NULL stream observations (recorded) --------------------- */
    printf("[6] legacy NULL stream (recorded)\n");
    {
        const size_t N = 1u << 20;
        uint8_t *src = (uint8_t *)malloc(N);
        uint8_t *bo = (uint8_t *)malloc(N), *bc = (uint8_t *)malloc(N);
        void *dev_o = NULL, *dev_c = NULL;
        int ok1, ok2;
        fill_pattern(src, N);
        ocrtMalloc(&dev_o, N);
        cudaMalloc(&dev_c, N);

        ocrtMemcpyAsync(dev_o, src, N, OCRT_MEMCPY_HOST_TO_DEVICE, NULL);
        ocrtStreamSynchronize(NULL);
        ocrtMemcpyAsync(bo, dev_o, N, OCRT_MEMCPY_DEVICE_TO_HOST, NULL);
        ocrtStreamSynchronize(NULL);
        ok1 = memcmp(src, bo, N) == 0;

        cudaMemcpyAsync(dev_c, src, N, cudaMemcpyHostToDevice, (cudaStream_t)0);
        cudaStreamSynchronize((cudaStream_t)0);
        cudaMemcpyAsync(bc, dev_c, N, cudaMemcpyDeviceToHost, (cudaStream_t)0);
        cudaStreamSynchronize((cudaStream_t)0);
        ok2 = memcmp(src, bc, N) == 0;

        INFO("NULL-stream async round trip: ocrt=%s cuda=%s",
             ok1 ? "OK" : "BAD", ok2 ? "OK" : "BAD");
        if (!ok1 || !ok2) g_mismatches++;
        ocrtFree(dev_o);
        cudaFree(dev_c);
        free(src); free(bo); free(bc);
    }

    ocrtShutdown();
    printf("== DIFFPROBE DONE (mismatch axes recorded: %d) ==\n", g_mismatches);
    return 0;
}
