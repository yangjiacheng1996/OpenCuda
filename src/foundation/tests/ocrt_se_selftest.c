/*
 * ocrt_se_selftest.c — SA-0155 spike: prove the independent streams/events
 * service works on a real GPU, using nothing but ocrt (→ driver API via
 * dlopen). Zero cudart. Exit code 0 = all pass.
 *
 * Flow per the taskbook:
 *   [2] stream lifecycle (create/default+non-blocking/destroy)
 *   [3] stream-ordered async H2D → query → sync → async D2H → verify
 *   [4] intra-stream ordering (memset → async copy → partial memset)
 *   [5] two streams in parallel + event record between them
 *   [6] events: record / query / sync / elapsed (+ non-timing behavior)
 *   [7] recorded edge behaviors (driver pass-through, no assertions)
 *   [8] cleanup + lifecycle re-init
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

/* deterministic pattern source (xorshift64*) — same PRNG as SA-0154 tests */
static uint64_t g_xs = 0x853c49e6748fea9bULL;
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

/* stream-ordered round trip: async H2D → sync → async D2H → sync → verify */
static void async_roundtrip(ocrt_stream s, size_t bytes)
{
    uint8_t *src = (uint8_t *)malloc(bytes);
    uint8_t *dst = (uint8_t *)malloc(bytes);
    void *dev = NULL;
    ocrt_result r;

    fill_pattern(src, bytes);
    r = ocrtMalloc(&dev, bytes);
    CHECK(r == OCRT_SUCCESS, "ocrtMalloc(%zu) → %d (%s)", bytes, r,
          ocrtErrorString(r));
    if (r != OCRT_SUCCESS) { free(src); free(dst); return; }

    r = ocrtMemcpyAsync(dev, src, bytes, OCRT_MEMCPY_HOST_TO_DEVICE, s);
    CHECK(r == OCRT_SUCCESS, "async H2D %zu → %d", bytes, r);
    r = ocrtStreamSynchronize(s);
    CHECK(r == OCRT_SUCCESS, "stream sync after H2D → %d", r);

    r = ocrtMemcpyAsync(dst, dev, bytes, OCRT_MEMCPY_DEVICE_TO_HOST, s);
    CHECK(r == OCRT_SUCCESS, "async D2H %zu → %d", bytes, r);
    r = ocrtStreamSynchronize(s);
    CHECK(r == OCRT_SUCCESS, "stream sync after D2H → %d", r);

    CHECK(memcmp(src, dst, bytes) == 0, "data mismatch, async size %zu", bytes);

    r = ocrtFree(dev);
    CHECK(r == OCRT_SUCCESS, "ocrtFree → %d", r);
    free(src);
    free(dst);
}

int main(void)
{
    static const size_t kSizes[] = { 1, 17, 4096, 65536 };
    ocrt_result r;
    ocrt_stream s1 = NULL, s2 = NULL;
    ocrt_event e1 = NULL, e2 = NULL, eNT = NULL;

    setvbuf(stdout, NULL, _IOLBF, 0);
    printf("== ocrt streams/events selftest (SA-0155 spike) ==\n");

    /* -- 0. service contract: no auto-init (driver-style) -------------- */
    printf("[0] pre-init contract\n");
    {
        ocrt_stream probe = NULL;
        ocrt_event  eprobe = NULL;
        r = ocrtStreamCreate(&probe, OCRT_STREAM_DEFAULT);
        CHECK(r == OCRT_ERROR_NOT_INITIALIZED,
              "ocrtStreamCreate before ocrtInit → %d (expected %d)", r,
              OCRT_ERROR_NOT_INITIALIZED);
        r = ocrtEventCreate(&eprobe, OCRT_EVENT_DEFAULT);
        CHECK(r == OCRT_ERROR_NOT_INITIALIZED,
              "ocrtEventCreate before ocrtInit → %d (expected %d)", r,
              OCRT_ERROR_NOT_INITIALIZED);
        CHECK(probe == NULL && eprobe == NULL, "failed create must leave NULL handle");
    }

    /* -- 1. init -------------------------------------------------------- */
    printf("[1] init\n");
    r = ocrtInit();
    CHECK(r == OCRT_SUCCESS, "ocrtInit → %d (%s)", r, ocrtErrorString(r));
    if (r != OCRT_SUCCESS) { printf("SELFTEST FAIL (init)\n"); return 1; }

    /* -- 2. stream lifecycle -------------------------------------------- */
    printf("[2] stream lifecycle (default + non-blocking + destroy)\n");
    r = ocrtStreamCreate(&s1, OCRT_STREAM_DEFAULT);
    CHECK(r == OCRT_SUCCESS, "ocrtStreamCreate(DEFAULT) → %d", r);
    r = ocrtStreamCreate(&s2, OCRT_STREAM_NON_BLOCKING);
    CHECK(r == OCRT_SUCCESS, "ocrtStreamCreate(NON_BLOCKING) → %d", r);
    CHECK(s1 != NULL && s2 != NULL && s1 != s2, "distinct handles");
    /* query/sync on an empty stream → success (nothing queued) */
    r = ocrtStreamQuery(s1);
    CHECK(r == OCRT_SUCCESS, "query(empty stream) → %d", r);
    r = ocrtStreamSynchronize(s1);
    CHECK(r == OCRT_SUCCESS, "sync(empty stream) → %d", r);
    /* legacy NULL stream: query/sync legal (driver semantics) */
    r = ocrtStreamQuery(NULL);
    INFO("query(NULL legacy stream) → %d (%s)", r, ocrtErrorString(r));
    r = ocrtStreamSynchronize(NULL);
    INFO("sync(NULL legacy stream)  → %d (%s)", r, ocrtErrorString(r));

    /* -- 3. stream-ordered async memory ---------------------------------- */
    printf("[3] stream-ordered async H2D/D2H round trips\n");
    for (size_t i = 0; i < sizeof(kSizes) / sizeof(kSizes[0]); i++) {
        async_roundtrip(s1, kSizes[i]);
        INFO("size %-8zu async round trip ok", kSizes[i]);
    }
    /* query immediately after queuing (pageable staging → may be ready or
     * not; observed, not asserted — the differential probe compares sides) */
    {
        void *dev = NULL;
        uint8_t *big = (uint8_t *)malloc(32u << 20);
        fill_pattern(big, 32u << 20);
        ocrtMalloc(&dev, 32u << 20);
        r = ocrtMemcpyAsync(dev, big, 32u << 20, OCRT_MEMCPY_HOST_TO_DEVICE, s1);
        CHECK(r == OCRT_SUCCESS, "async H2D 32MiB → %d", r);
        ocrt_result q = ocrtStreamQuery(s1);
        INFO("query right after queuing 32MiB async H2D → %d (%s)", q,
             ocrtErrorString(q));
        r = ocrtStreamSynchronize(s1);
        CHECK(r == OCRT_SUCCESS, "sync → %d", r);
        q = ocrtStreamQuery(s1);
        CHECK(q == OCRT_SUCCESS, "query after sync → %d (expected success)", q);
        ocrtFree(dev);
        free(big);
    }

    /* -- 4. intra-stream ordering ----------------------------------------
     * Queue on ONE stream: memset(0xA5 full) → async H2D(pattern) →
     * memset(0x5A middle 1KiB). Stream order must serialize: final content
     * = pattern everywhere except the middle 1KiB = 0x5A. If ordering were
     * violated (e.g. partial memset landing before the copy), bytes in the
     * middle would hold pattern values. */
    printf("[4] intra-stream ordering (memset → async copy → partial memset)\n");
    {
        const size_t N = 64u << 10;
        const size_t MID = 1024, MID_OFF = 8192;
        void *dev = NULL;
        uint8_t *pat = (uint8_t *)malloc(N);
        uint8_t *back = (uint8_t *)malloc(N);
        fill_pattern(pat, N);
        ocrtMalloc(&dev, N);
        r  = ocrtMemsetAsync(dev, 0xA5, N, s1);
        r |= ocrtMemcpyAsync(dev, pat, N, OCRT_MEMCPY_HOST_TO_DEVICE, s1);
        r |= ocrtMemsetAsync((void *)((uintptr_t)dev + MID_OFF), 0x5A, MID, s1);
        CHECK(r == OCRT_SUCCESS, "queue ordering ops → %d", r);
        r = ocrtStreamSynchronize(s1);
        CHECK(r == OCRT_SUCCESS, "sync → %d", r);
        r = ocrtMemcpy(back, dev, N, OCRT_MEMCPY_DEVICE_TO_HOST);
        CHECK(r == OCRT_SUCCESS, "D2H → %d", r);
        int ok = 1;
        for (size_t i = 0; i < N; i++) {
            uint8_t want = (i >= MID_OFF && i < MID_OFF + MID) ? 0x5A : pat[i];
            if (back[i] != want) { ok = 0; break; }
        }
        CHECK(ok, "stream-order violation (content != expected sequential result)");
        INFO("sequential stream ordering VERIFIED over %zu bytes", N);
        ocrtFree(dev);
        free(pat);
        free(back);
    }

    /* -- 5. two streams in parallel + event between ---------------------- */
    printf("[5] two streams in parallel + event record\n");
    {
        const size_t N = 1u << 20;
        void *d1 = NULL, *d2 = NULL;
        uint8_t *p1 = (uint8_t *)malloc(N), *p2 = (uint8_t *)malloc(N);
        uint8_t *b1 = (uint8_t *)malloc(N), *b2 = (uint8_t *)malloc(N);
        fill_pattern(p1, N);
        fill_pattern(p2, N);
        ocrtMalloc(&d1, N);
        ocrtMalloc(&d2, N);
        r  = ocrtMemcpyAsync(d1, p1, N, OCRT_MEMCPY_HOST_TO_DEVICE, s1);
        r |= ocrtMemcpyAsync(d2, p2, N, OCRT_MEMCPY_HOST_TO_DEVICE, s2);
        CHECK(r == OCRT_SUCCESS, "queue on two streams → %d", r);
        r = ocrtEventCreate(&e1, OCRT_EVENT_DEFAULT);
        CHECK(r == OCRT_SUCCESS, "event create → %d", r);
        r = ocrtEventRecord(e1, s1);
        CHECK(r == OCRT_SUCCESS, "event record on s1 → %d", r);
        r = ocrtStreamSynchronize(s1);
        r |= ocrtStreamSynchronize(s2);
        CHECK(r == OCRT_SUCCESS, "sync both streams → %d", r);
        r = ocrtMemcpyAsync(b1, d1, N, OCRT_MEMCPY_DEVICE_TO_HOST, s1);
        r |= ocrtMemcpyAsync(b2, d2, N, OCRT_MEMCPY_DEVICE_TO_HOST, s2);
        r |= ocrtStreamSynchronize(s1);
        r |= ocrtStreamSynchronize(s2);
        CHECK(r == OCRT_SUCCESS, "async D2H both streams → %d", r);
        CHECK(memcmp(p1, b1, N) == 0, "stream1 data mismatch");
        CHECK(memcmp(p2, b2, N) == 0, "stream2 data mismatch");
        INFO("parallel streams independent, data verified");
        r = ocrtEventQuery(e1);
        CHECK(r == OCRT_SUCCESS, "event query after sync → %d", r);
        ocrtFree(d1);
        ocrtFree(d2);
        free(p1); free(p2); free(b1); free(b2);
    }

    /* -- 6. events: record / query / sync / elapsed ---------------------- */
    printf("[6] events (record/query/sync/elapsed)\n");
    {
        const size_t N = 4u << 20;
        void *dev = NULL;
        uint8_t *buf = (uint8_t *)malloc(N);
        double wall0, wall1;
        float ms = -1.0f;
        fill_pattern(buf, N);
        ocrtMalloc(&dev, N);

        /* unrecorded event: query behavior recorded (driver contract) */
        r = ocrtEventCreate(&e2, OCRT_EVENT_DEFAULT);
        CHECK(r == OCRT_SUCCESS, "event create → %d", r);
        r = ocrtEventQuery(e2);
        INFO("query on freshly created (never recorded) event → %d (%s)", r,
             ocrtErrorString(r));

        /* sandwich a chunk of async work between two timing events */
        r  = ocrtEventRecord(e2, s1);           /* start */
        r |= ocrtMemsetAsync(dev, 0x3C, N, s1);
        r |= ocrtMemcpyAsync(dev, buf, N, OCRT_MEMCPY_HOST_TO_DEVICE, s1);
        r |= ocrtEventRecord(e1, s1);           /* end (reuse e1) */
        CHECK(r == OCRT_SUCCESS, "record → work → record → %d", r);

        wall0 = now_ms();
        r = ocrtEventSynchronize(e1);
        wall1 = now_ms();
        CHECK(r == OCRT_SUCCESS, "event synchronize → %d", r);
        r = ocrtEventQuery(e1);
        CHECK(r == OCRT_SUCCESS, "event query after sync → %d", r);
        r = ocrtEventElapsedTime(&ms, e2, e1);
        CHECK(r == OCRT_SUCCESS, "elapsed(start,end) → %d (%s)", r,
              ocrtErrorString(r));
        INFO("event elapsed = %.3f ms (wall around sync = %.3f ms)", ms,
             wall1 - wall0);
        CHECK(ms >= 0.0f, "elapsed must be non-negative");

        /* non-timing event: create, record, query/sync OK; elapsed must be
         * rejected by the driver (recorded — official API documents this) */
        r = ocrtEventCreate(&eNT, OCRT_EVENT_DISABLE_TIMING);
        CHECK(r == OCRT_SUCCESS, "event create(DISABLE_TIMING) → %d", r);
        r = ocrtEventRecord(eNT, s1);
        CHECK(r == OCRT_SUCCESS, "record non-timing event → %d", r);
        r = ocrtEventSynchronize(eNT);
        CHECK(r == OCRT_SUCCESS, "sync non-timing event → %d", r);
        r = ocrtEventQuery(eNT);
        CHECK(r == OCRT_SUCCESS, "query non-timing event → %d", r);
        float ms_nt = -1.0f;
        r = ocrtEventElapsedTime(&ms_nt, eNT, e1);
        INFO("elapsed on DISABLE_TIMING event → %d (%s)", r, ocrtErrorString(r));
        CHECK(r != OCRT_SUCCESS, "elapsed on non-timing event should fail");

        /* data written by the sandwiched work is visible */
        uint8_t *back = (uint8_t *)malloc(N);
        ocrtMemcpy(back, dev, N, OCRT_MEMCPY_DEVICE_TO_HOST);
        CHECK(back[0] == buf[0] && back[N - 1] == buf[N - 1],
              "async work result visible after event sync");
        ocrtFree(dev);
        free(buf);
        free(back);
    }

    /* -- 7. recorded edge behaviors (driver pass-through) ---------------- */
    printf("[7] edge cases (recorded)\n");
    {
        r = ocrtMemcpyAsync(NULL, NULL, 16, (ocrt_memcpy_kind)99, s1);
        INFO("ocrtMemcpyAsync(bad kind)      → %d (%s)", r, ocrtErrorString(r));
        CHECK(r == OCRT_ERROR_INVALID_VALUE, "bad kind → INVALID_VALUE (pre-checked)");

        r = ocrtStreamDestroy(NULL);
        INFO("ocrtStreamDestroy(NULL)        → %d (%s)", r, ocrtErrorString(r));
        CHECK(r != OCRT_SUCCESS, "destroy(NULL) must not silently succeed");
    }

    /* -- 8. cleanup + lifecycle ------------------------------------------ */
    printf("[8] cleanup + lifecycle\n");
    r  = ocrtEventDestroy(e1);
    r |= ocrtEventDestroy(e2);
    r |= ocrtEventDestroy(eNT);
    CHECK(r == OCRT_SUCCESS, "event destroy → %d", r);
    r  = ocrtStreamDestroy(s1);
    r |= ocrtStreamDestroy(s2);
    CHECK(r == OCRT_SUCCESS, "stream destroy → %d", r);
    s1 = NULL; s2 = NULL;
    e1 = NULL; e2 = NULL; eNT = NULL;

    r = ocrtShutdown();
    CHECK(r == OCRT_SUCCESS, "ocrtShutdown → %d", r);
    r = ocrtInit();
    CHECK(r == OCRT_SUCCESS, "re-init → %d", r);
    async_roundtrip(NULL, 4096); /* legacy NULL stream works post-reinit */
    INFO("post-reinit async round trip on NULL legacy stream ok");
    r = ocrtShutdown();
    CHECK(r == OCRT_SUCCESS, "final shutdown → %d", r);

    printf("== %s (%d failure%s) ==\n",
           g_failures == 0 ? "SELFTEST PASS" : "SELFTEST FAIL",
           g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
