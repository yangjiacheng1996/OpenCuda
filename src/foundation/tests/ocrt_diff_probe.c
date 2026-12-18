/*
 * ocrt_diff_probe.c — SA-0154 spike: behavioral differential probe,
 * ocrt (independent, driver-API-only) vs the official runtime API.
 *
 * ⚠ TEST-ONLY OBSERVER — NOT part of the foundation.
 *   This probe deliberately links the official libcudart so it can *observe
 *   official public behavior* (AGENTS.md §6: differential testing = compare
 *   behavior with the official implementation's documented/observable
 *   behavior, never with its implementation). The foundation tree
 *   (src/foundation/ocrt/) contains zero references to cudart — verified by
 *   grep in the delivery notes.
 *
 * Clean-room: only public documented API surface is called on both sides.
 * Exit code 0 = probe completed (mismatches are *recorded*, not necessarily
 * failures — the point is to observe and document).
 */
#include "ocrt.h"

#include <cuda_runtime.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_mismatches = 0; /* axes where official and ocrt diverge (recorded) */

#define INFO(...)  do { printf("  "); printf(__VA_ARGS__); printf("\n"); fflush(stdout); } while (0)

static uint64_t g_xs = 0x853c49e6748fea9bULL; /* same PRNG as selftest */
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

/* Round trip through one API; returns 1 on data integrity OK. */
static int roundtrip_via_ocrt(size_t bytes, uint8_t *src)
{
    void *dev = NULL;
    uint8_t *back = (uint8_t *)malloc(bytes);
    int ok = 1;
    if (ocrtMalloc(&dev, bytes) != OCRT_SUCCESS) { INFO("ocrtMalloc(%zu) FAILED", bytes); return 0; }
    if (ocrtMemcpy(dev, src, bytes, OCRT_MEMCPY_HOST_TO_DEVICE) != OCRT_SUCCESS) ok = 0;
    if (ocrtMemcpy(back, dev, bytes, OCRT_MEMCPY_DEVICE_TO_HOST) != OCRT_SUCCESS) ok = 0;
    if (ok && memcmp(src, back, bytes) != 0) { ok = 0; INFO("ocrt data mismatch @%zu", bytes); }
    if (ocrtFree(dev) != OCRT_SUCCESS) ok = 0;
    free(back);
    return ok;
}

static int roundtrip_via_cuda(size_t bytes, uint8_t *src)
{
    void *dev = NULL;
    uint8_t *back = (uint8_t *)malloc(bytes);
    int ok = 1;
    if (cudaMalloc(&dev, bytes) != cudaSuccess) { INFO("cudaMalloc(%zu) FAILED", bytes); return 0; }
    if (cudaMemcpy(dev, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) ok = 0;
    if (cudaMemcpy(back, dev, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) ok = 0;
    if (ok && memcmp(src, back, bytes) != 0) { ok = 0; INFO("cuda data mismatch @%zu", bytes); }
    if (cudaFree(dev) != cudaSuccess) ok = 0;
    free(back);
    return ok;
}

int main(void)
{
    static const size_t kSizes[] = { 1, 17, 4096, 1u << 20 };
    int runtime_v = 0, driver_v = 0;
    char name[256] = {0};

    setvbuf(stdout, NULL, _IOLBF, 0);
    printf("== ocrt vs official runtime — differential probe (SA-0154) ==\n");
    printf("   (observer tool: links cudart ONLY to observe official behavior)\n");

    if (ocrtInit() != OCRT_SUCCESS) { printf("PROBE FAIL: ocrtInit\n"); return 1; }
    cudaFree(NULL); /* nudge cudart init; we observe auto-init semantics separately */

    /* -- 0. environment -------------------------------------------------- */
    printf("[0] environment\n");
    cudaRuntimeGetVersion(&runtime_v);
    driver_v = ocrtDriverVersion();
    ocrtDeviceName(name, (int)sizeof(name));
    INFO("cudart version=%d  driver(ocrt) version=%d  device=%s", runtime_v, driver_v, name);

    /* -- 1. functional parity: same sizes, same patterns ------------------ */
    printf("[1] round-trip parity (alloc→H2D→D2H→verify→free)\n");
    for (size_t i = 0; i < sizeof(kSizes) / sizeof(kSizes[0]); i++) {
        size_t bytes = kSizes[i];
        uint8_t *src = (uint8_t *)malloc(bytes);
        fill_pattern(src, bytes);
        int ok_o = roundtrip_via_ocrt(bytes, src);
        int ok_c = roundtrip_via_cuda(bytes, src);
        INFO("size %-8zu ocrt=%s cuda=%s", bytes, ok_o ? "OK" : "BAD",
             ok_c ? "OK" : "BAD");
        if (!ok_o || !ok_c) g_mismatches++;
        free(src);
    }

    /* -- 2. zero-size allocation ------------------------------------------ */
    printf("[2] zero-size alloc behavior\n");
    {
        void *pc = NULL, *p = NULL;
        cudaError_t ce = cudaMalloc(&pc, 0);
        ocrt_result re = ocrtMalloc(&p, 0);
        INFO("cudaMalloc(0) → %d (%s) ptr=%p | ocrtMalloc(0) → %d ptr=%p",
             (int)ce, cudaGetErrorString(ce), pc, (int)re, p);
        INFO("  (public cudaMalloc docs are silent on size 0; cuMemAlloc docs"
             " say INVALID_VALUE — observe, don't guess)");
        if (ce == cudaSuccess) {
            cudaError_t fe = cudaFree(pc);
            INFO("  cleanup: cudaFree(ptr returned by cudaMalloc(0)) → %d", (int)fe);
        }
        if ((int)ce != (int)re) {
            g_mismatches++;
            INFO("  → codes DIFFER (record for compat-layer error mapping)");
        }
    }

    /* -- 3. out-of-memory behavior ----------------------------------------
     * NOTE: on WSL/WDDM, allocations beyond the VRAM budget may SUCCEED via
     * system-memory fallback (observed in spike run 1). Record the outcome
     * combination honestly; only flag a mismatch if the two APIs diverge. */
    printf("[3] oversized alloc (free+1GiB) behavior\n");
    {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        size_t huge = free_b + (1ull << 30);
        void *p = NULL;
        cudaError_t ce = cudaMalloc(&p, huge);
        int c_ok = (ce == cudaSuccess);
        if (c_ok) cudaFree(p);
        ocrt_result re = ocrtMalloc(&p, huge);
        int o_ok = (re == OCRT_SUCCESS);
        if (o_ok) ocrtFree(p);
        INFO("cudaMalloc → %d (%s)%s | ocrtMalloc → %d (%s)%s  [requested %zu MiB, free was %zu MiB]",
             (int)ce, cudaGetErrorString(ce), c_ok ? " SUCCEEDED" : "",
             (int)re, ocrtErrorString(re), o_ok ? " SUCCEEDED" : "",
             huge >> 20, free_b >> 20);
        if (c_ok && o_ok) {
            INFO("  → both overcommit-succeed (WDDM sysmem fallback on WSL) — consistent");
        } else if (!c_ok && !o_ok) {
            if ((int)ce != (int)re) {
                g_mismatches++;
                INFO("  → both failed but codes DIFFER (record for error mapping)");
            } else {
                INFO("  → both failed with identical code %d", (int)ce);
            }
        } else {
            g_mismatches++;
            INFO("  → DIVERGENT behavior (one succeeded, one failed) — investigate");
        }
    }

    /* -- 4. allocation alignment (observed, not asserted) ------------------ */
    printf("[4] returned pointer alignment (observation)\n");
    {
        void *po = NULL, *pc = NULL;
        ocrtMalloc(&po, 4096);
        cudaMalloc(&pc, 4096);
        INFO("ocrt ptr=%p  %%256=%llu %%512=%llu", po,
             (unsigned long long)((uintptr_t)po & 255),
             (unsigned long long)((uintptr_t)po & 511));
        INFO("cuda ptr=%p  %%256=%llu %%512=%llu", pc,
             (unsigned long long)((uintptr_t)pc & 255),
             (unsigned long long)((uintptr_t)pc & 511));
        ocrtFree(po);
        cudaFree(pc);
    }

    /* -- 5. memset semantics (incl. int-value truncation) ------------------ */
    printf("[5] memset semantics\n");
    {
        void *po = NULL, *pc = NULL;
        uint8_t *bo = (uint8_t *)malloc(256), *bc = (uint8_t *)malloc(256);
        ocrtMalloc(&po, 256);
        cudaMalloc(&pc, 256);
        /* official cudaMemset takes int; observe what value 0x1A5 writes */
        cudaMemset(pc, 0x1A5, 256);
        cudaMemcpy(bc, pc, 256, cudaMemcpyDeviceToHost);
        INFO("cudaMemset(p,0x1A5,256): byte0=%02X byte255=%02X (truncation to low byte?)",
             bc[0], bc[255]);
        /* ocrt takes unsigned char by design */
        ocrtMemset(po, 0xA5, 256);
        ocrtMemcpy(bo, po, 256, OCRT_MEMCPY_DEVICE_TO_HOST);
        int same = memcmp(bo, bc, 256) == 0;
        INFO("ocrtMemset(0xA5) content == cudaMemset(0x1A5) content : %s",
             same ? "YES" : "NO");
        if (!same) g_mismatches++;
        ocrtFree(po);
        cudaFree(pc);
        free(bo); free(bc);
    }

    /* -- 6. cross-compatibility: one address space (primary context) ------- */
    printf("[6] cross-API compatibility (same primary context)\n");
    {
        void *a = NULL, *b = NULL; /* a: ocrtMalloc'd, b: cudaMalloc'd */
        uint8_t *src = (uint8_t *)malloc(1u << 20);
        uint8_t *back = (uint8_t *)malloc(1u << 20);
        fill_pattern(src, 1u << 20);
        ocrtMalloc(&a, 1u << 20);
        cudaMalloc(&b, 1u << 20);

        ocrtMemcpy(a, src, 1u << 20, OCRT_MEMCPY_HOST_TO_DEVICE);          /* ocrt writes a */
        ocrtMemcpy(b, a, 1u << 20, OCRT_MEMCPY_DEVICE_TO_DEVICE);          /* ocrt D2D a→b */
        cudaMemcpy(back, b, 1u << 20, cudaMemcpyDeviceToHost);             /* cudart reads b */
        INFO("ocrt H2D(a) + ocrt D2D(a→b) + cuda D2H(b): %s",
             memcmp(src, back, 1u << 20) == 0 ? "VERIFIED" : "MISMATCH");

        cudaMemset(a, 0x3C, 1u << 20);                                     /* cudart writes a */
        ocrtMemcpy(back, a, 16, OCRT_MEMCPY_DEVICE_TO_HOST);               /* ocrt reads a */
        int all3c = 1;
        for (int i = 0; i < 16; i++) if (back[i] != 0x3C) all3c = 0;
        INFO("cudaMemset(a,0x3C) + ocrt D2H(a): %s", all3c ? "VERIFIED" : "MISMATCH");

        ocrtFree(a);
        cudaFree(b);
        free(src); free(back);
    }

    /* -- 7. error-code shape table (summary) -------------------------------- */
    printf("[7] error-code shape (observed values)\n");
    {
        void *p = NULL;
        INFO("success:            cuda=%d  ocrt=%d", (int)cudaSuccess, (int)OCRT_SUCCESS);
        INFO("zero-size alloc:    cuda=%d  ocrt=%d", (int)cudaMalloc(&p, 0), (int)ocrtMalloc(&p, 0));
        INFO("free(bogus 0x10):   cuda=%d  ocrt=%d",
             (int)cudaFree((void *)(uintptr_t)0x10), (int)ocrtFree((void *)(uintptr_t)0x10));
        INFO("free(NULL):         cuda=%d  ocrt=%d   (cudaFree(NULL) is documented no-op)",
             (int)cudaFree(NULL), (int)ocrtFree(NULL));
    }

    /* -- 8. EXPERIMENTAL cross-free (last; output already flushed) ----------
     * Do the runtimes accept pointers allocated by the *other* API? Both go
     * through the same primary context, so public behavior suggests yes —
     * but this is exactly the kind of assumption the compat layer must not
     * make blindly. If the process crashes here, everything above is safe:
     * stdout is line-buffered and flushed.
     */
    printf("[8] EXPERIMENTAL: cross-API free\n");
    {
        void *a = NULL, *b = NULL;
        ocrtMalloc(&a, 4096);   /* driver-allocated pointer */
        cudaMalloc(&b, 4096);   /* runtime-allocated pointer */
        fflush(stdout);
        printf("  cudaFree(ocrt ptr %p) ... ", a); fflush(stdout);
        cudaError_t r1 = cudaFree(a);
        printf("→ %d (%s)\n", (int)r1, cudaGetErrorString(r1)); fflush(stdout);
        printf("  ocrtFree(cuda ptr %p) ... ", b); fflush(stdout);
        ocrt_result r2 = ocrtFree(b);
        printf("→ %d (%s)\n", (int)r2, ocrtErrorString(r2)); fflush(stdout);
    }

    ocrtShutdown();
    printf("== DIFFPROBE DONE (mismatch axes recorded: %d) ==\n", g_mismatches);
    return 0;
}
