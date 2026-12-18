/*
 * ocrt_selftest.c — SA-0154 spike: prove the independent memory service
 * works on a real GPU, using nothing but ocrt (→ driver API via dlopen).
 *
 * Flow per the taskbook: allocate → write pattern (H2D) → read back (D2H)
 * → verify → free. Plus memset, DtoD, edge cases (0-byte, oversized,
 * invalid free) and an init/shutdown lifecycle cycle.
 *
 * This binary links NO official userspace library. Exit code 0 = all pass.
 */
#include "ocrt.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

/* deterministic pattern source (xorshift64*) so runs are reproducible */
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
    for (size_t i = 0; i < n; i++) {
        buf[i] = (uint8_t)(xs_next() >> 33);
    }
}

/* one full round trip: alloc → H2D pattern → D2H → memcmp → free */
static void roundtrip(size_t bytes)
{
    uint8_t *src = NULL, *dst = NULL;
    void *dev = NULL;
    ocrt_result r;

    src = (uint8_t *)malloc(bytes ? bytes : 1);
    dst = (uint8_t *)malloc(bytes ? bytes : 1);
    if (src == NULL || dst == NULL) {
        CHECK(0, "host OOM for size %zu", bytes);
        free(src); free(dst);
        return;
    }
    fill_pattern(src, bytes);

    r = ocrtMalloc(&dev, bytes);
    CHECK(r == OCRT_SUCCESS, "ocrtMalloc(%zu) → %d (%s)", bytes, r,
          ocrtErrorString(r));
    if (r != OCRT_SUCCESS) { free(src); free(dst); return; }

    r = ocrtMemcpy(dev, src, bytes, OCRT_MEMCPY_HOST_TO_DEVICE);
    CHECK(r == OCRT_SUCCESS, "H2D %zu bytes → %d", bytes, r);

    r = ocrtMemcpy(dst, dev, bytes, OCRT_MEMCPY_DEVICE_TO_HOST);
    CHECK(r == OCRT_SUCCESS, "D2H %zu bytes → %d", bytes, r);

    CHECK(memcmp(src, dst, bytes) == 0, "data mismatch after round trip, size %zu",
          bytes);

    r = ocrtFree(dev);
    CHECK(r == OCRT_SUCCESS, "ocrtFree → %d", r);

    free(src);
    free(dst);
}

int main(void)
{
    static const size_t kSizes[] = { 1, 17, 256, 4096, 1u << 20, 1u << 24 };
    ocrt_result r;
    char name[256] = {0};
    size_t free_b = 0, total_b = 0;

    setvbuf(stdout, NULL, _IOLBF, 0);
    printf("== ocrt selftest (SA-0154 spike) ==\n");

    /* -- 0. service contract: no auto-init (driver-style) -------------- */
    printf("[0] pre-init contract\n");
    {
        void *probe = NULL;
        r = ocrtMalloc(&probe, 16);
        CHECK(r == OCRT_ERROR_NOT_INITIALIZED,
              "ocrtMalloc before ocrtInit → %d (expected %d)", r,
              OCRT_ERROR_NOT_INITIALIZED);
    }

    /* -- 1. init + device info ----------------------------------------- */
    printf("[1] init + device info\n");
    r = ocrtInit();
    CHECK(r == OCRT_SUCCESS, "ocrtInit → %d (%s)", r, ocrtErrorString(r));
    if (r != OCRT_SUCCESS) {
        printf("SELFTEST FAIL (init)\n");
        return 1;
    }
    /* idempotent init */
    r = ocrtInit();
    CHECK(r == OCRT_SUCCESS, "ocrtInit (2nd, idempotent) → %d", r);

    r = ocrtDeviceName(name, (int)sizeof(name));
    CHECK(r == OCRT_SUCCESS, "ocrtDeviceName → %d", r);
    INFO("driver version : %d", ocrtDriverVersion());
    INFO("device 0       : %s", name);
    r = ocrtMemGetInfo(&free_b, &total_b);
    CHECK(r == OCRT_SUCCESS, "ocrtMemGetInfo → %d", r);
    CHECK(free_b <= total_b, "free(%zu) <= total(%zu)", free_b, total_b);
    INFO("memory         : free=%zu MiB / total=%zu MiB", free_b >> 20,
         total_b >> 20);

    /* -- 2. round trips across sizes ------------------------------------ */
    printf("[2] alloc → H2D pattern → D2H → verify → free\n");
    for (size_t i = 0; i < sizeof(kSizes) / sizeof(kSizes[0]); i++) {
        roundtrip(kSizes[i]);
        INFO("size %-9zu ok", kSizes[i]);
    }

    /* -- 3. memset ------------------------------------------------------- */
    printf("[3] memset (byte semantics)\n");
    {
        void *dev = NULL;
        uint8_t *buf = (uint8_t *)malloc(4096);
        r = ocrtMalloc(&dev, 4096);
        CHECK(r == OCRT_SUCCESS, "ocrtMalloc(4096) → %d", r);
        if (r == OCRT_SUCCESS) {
            r = ocrtMemset(dev, 0xA5, 4096);
            CHECK(r == OCRT_SUCCESS, "ocrtMemset(0xA5, 4096) → %d", r);
            r = ocrtMemcpy(buf, dev, 4096, OCRT_MEMCPY_DEVICE_TO_HOST);
            CHECK(r == OCRT_SUCCESS, "D2H → %d", r);
            for (int i = 0; i < 4096; i++) {
                if (buf[i] != 0xA5) {
                    CHECK(0, "memset byte %d = %02X (expected A5)", i, buf[i]);
                    break;
                }
            }
            /* partial overwrite: middle 128 bytes → 0x5A, rest unchanged */
            r = ocrtMemset((void *)((uintptr_t)dev + 1024), 0x5A, 128);
            CHECK(r == OCRT_SUCCESS, "ocrtMemset partial → %d", r);
            r = ocrtMemcpy(buf, dev, 4096, OCRT_MEMCPY_DEVICE_TO_HOST);
            CHECK(r == OCRT_SUCCESS, "D2H → %d", r);
            for (int i = 0; i < 4096; i++) {
                uint8_t want = (i >= 1024 && i < 1024 + 128) ? 0x5A : 0xA5;
                if (buf[i] != want) {
                    CHECK(0, "partial memset byte %d = %02X (expected %02X)", i,
                          buf[i], want);
                    break;
                }
            }
            r = ocrtFree(dev);
            CHECK(r == OCRT_SUCCESS, "ocrtFree → %d", r);
        }
        free(buf);
        INFO("memset full + partial overwrite ok");
    }

    /* -- 4. device-to-device --------------------------------------------- */
    printf("[4] DtoD copy\n");
    {
        void *a = NULL, *b = NULL;
        uint8_t *src = (uint8_t *)malloc(65536);
        uint8_t *back = (uint8_t *)malloc(65536);
        fill_pattern(src, 65536);
        r = ocrtMalloc(&a, 65536);
        r |= ocrtMalloc(&b, 65536);
        CHECK(r == OCRT_SUCCESS, "ocrtMalloc a+b → %d", r);
        if (r == OCRT_SUCCESS) {
            r = ocrtMemcpy(a, src, 65536, OCRT_MEMCPY_HOST_TO_DEVICE);
            CHECK(r == OCRT_SUCCESS, "H2D → %d", r);
            r = ocrtMemcpy(b, a, 65536, OCRT_MEMCPY_DEVICE_TO_DEVICE);
            CHECK(r == OCRT_SUCCESS, "DtoD → %d", r);
            r = ocrtMemcpy(back, b, 65536, OCRT_MEMCPY_DEVICE_TO_HOST);
            CHECK(r == OCRT_SUCCESS, "D2H → %d", r);
            CHECK(memcmp(src, back, 65536) == 0, "DtoD data mismatch");
            r = ocrtFree(a);
            r |= ocrtFree(b);
            CHECK(r == OCRT_SUCCESS, "free a+b → %d", r);
        }
        free(src);
        free(back);
        INFO("DtoD 64KiB ok");
    }

    /* -- 5. edge cases (record behavior, driver pass-through) ------------ */
    printf("[5] edge cases (recorded, driver semantics)\n");
    {
        void *p = NULL;
        r = ocrtMalloc(&p, 0);
        INFO("ocrtMalloc(0 bytes)      → %d (%s)", r, ocrtErrorString(r));
        CHECK(r != OCRT_SUCCESS, "0-byte alloc should fail, got success");

        r = ocrtMalloc(&p, total_b + (1ull << 30)); /* beyond physical VRAM */
        INFO("ocrtMalloc(total+1GiB)   → %d (%s)", r, ocrtErrorString(r));
        if (r == OCRT_SUCCESS) {
            printf("  WARN: oversized alloc SUCCEEDED (driver overcommit?) — "
                   "freeing, recording as data\n");
            ocrtFree(p);
        } else {
            CHECK(r == OCRT_ERROR_OUT_OF_MEMORY,
                  "oversized alloc → %d (expected %d/OOM)", r,
                  OCRT_ERROR_OUT_OF_MEMORY);
        }

        r = ocrtFree((void *)(uintptr_t)0x10); /* clearly not a device pointer */
        INFO("ocrtFree(0x10)           → %d (%s)", r, ocrtErrorString(r));
        CHECK(r != OCRT_SUCCESS, "free of bogus pointer should fail");

        r = ocrtFree(NULL);
        INFO("ocrtFree(NULL)           → %d (%s)", r, ocrtErrorString(r));
        /* no assertion: behavior recorded for the differential table */
    }

    /* -- 6. lifecycle: shutdown → re-init → work → shutdown -------------- */
    printf("[6] lifecycle cycle\n");
    r = ocrtShutdown();
    CHECK(r == OCRT_SUCCESS, "ocrtShutdown → %d", r);
    r = ocrtShutdown(); /* refcounted: 2nd init above needs 2nd shutdown */
    CHECK(r == OCRT_SUCCESS, "ocrtShutdown (matched 2nd init) → %d", r);
    r = ocrtInit();
    CHECK(r == OCRT_SUCCESS, "ocrtInit (re-init) → %d", r);
    roundtrip(4096);
    INFO("post-reinit round trip 4096 ok");
    r = ocrtShutdown();
    CHECK(r == OCRT_SUCCESS, "ocrtShutdown (final) → %d", r);

    printf("== %s (%d failure%s) ==\n", g_failures == 0 ? "SELFTEST PASS" : "SELFTEST FAIL",
           g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
