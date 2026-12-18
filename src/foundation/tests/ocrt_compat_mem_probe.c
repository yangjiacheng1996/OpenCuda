/*
 * ocrt_compat_mem_probe.c — SA-0157 C-level differential probe:
 * the compat libcudart (src/foundation/compat/, official memory symbol
 * names on ocrt) vs the OFFICIAL runtime (linked cudart, reference side).
 *
 * ⚠ TEST-ONLY OBSERVER — NOT part of the foundation.
 *   The compat side is reached the way a framework would: dlopen the
 *   compat .so + dlsym the official symbol names (cudaMalloc & co.).
 *   The reference side links the official libcudart directly (public
 *   headers) — observation of official behavior (AGENTS.md §6).
 *
 * Symbol-binding note (pitfall ⑥): the official libcudart.so.13 exports
 * these names WITH an ELF symbol version (`cudaMalloc@@libcudart.so.13`,
 * verified via nm -D / readelf, 2026-12-18). dlsym binds by plain name
 * and resolves the default version — so the names dlsym'd below are
 * exactly the official ones, no version suffix needed on the dlsym side.
 *
 * Axes (each run on BOTH sides, codes/data compared — see
 * docs/understanding/compat/mem.md §3):
 *   P1  round-trip integrity {1,17,4096,1MiB}
 *   P2  cudaMalloc(0) → success+NULL; cudaFree(NULL) → success
 *   P3  cudaMalloc(NULL, 64) → code parity (no dereference)
 *   P4  allocation alignment (%512)
 *   P5  cudaFree(bogus) → code parity
 *   P6  sticky last-error sequence parity (record/get/peek/survival)
 *   P7  per-thread sticky isolation parity
 *   P8  cudaMemset low-byte truncation (0x1A5 → 0xA5)
 *   P9  memcpy kinds: HtoD/DtoH/DtoD/HtoH/Default data + bogus kind code
 *   P10 async: NULL-stream + OFFICIAL-stream (compat consumes a foreign
 *       cudaStream_t handle — the OQ-9 borrow bridge) + async memset
 *   P11 cudaMemGetInfo sanity + cross-side total equality
 *   P12 cross-API free (compat alloc ↔ official free and vice versa)
 *   P13 cross-side data visibility (compat writes ↔ official reads)
 *
 * Exit code 0 = all compared axes agree; nonzero = mismatches found.
 */
#include <cuda_runtime.h>

#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- compat side: dlsym'd function pointers (local typedefs — we do
 * NOT include ocrt_compat.h here because cuda_runtime.h is already
 * included for the reference side; ABI types match: cudaError_t is an
 * int-backed enum, cudaStream_t is a pointer) ---- */
typedef int cmp_error;
typedef cmp_error (*fn_cudaMalloc)(void **, size_t);
typedef cmp_error (*fn_cudaFree)(void *);
typedef cmp_error (*fn_cudaMemcpy)(void *, const void *, size_t, int);
typedef cmp_error (*fn_cudaMemcpyAsync)(void *, const void *, size_t, int, void *);
typedef cmp_error (*fn_cudaMemset)(void *, int, size_t);
typedef cmp_error (*fn_cudaMemsetAsync)(void *, int, size_t, void *);
typedef cmp_error (*fn_cudaMemGetInfo)(size_t *, size_t *);
typedef cmp_error (*fn_cudaGetLastError)(void);
typedef cmp_error (*fn_cudaPeekAtLastError)(void);

static struct {
    void *h;
    fn_cudaMalloc malloc_;
    fn_cudaFree free_;
    fn_cudaMemcpy memcpy_;
    fn_cudaMemcpyAsync memcpy_async;
    fn_cudaMemset memset_;
    fn_cudaMemsetAsync memset_async;
    fn_cudaMemGetInfo mem_get_info;
    fn_cudaGetLastError get_last_error;
    fn_cudaPeekAtLastError peek_at_last_error;
} C;

static int compat_load(const char *path)
{
    static const char *names[] = {
        "cudaMalloc", "cudaFree", "cudaMemcpy", "cudaMemcpyAsync",
        "cudaMemset", "cudaMemsetAsync", "cudaMemGetInfo",
        "cudaGetLastError", "cudaPeekAtLastError",
    };
    void **slots[] = {
        (void **)&C.malloc_, (void **)&C.free_, (void **)&C.memcpy_,
        (void **)&C.memcpy_async, (void **)&C.memset_, (void **)&C.memset_async,
        (void **)&C.mem_get_info, (void **)&C.get_last_error,
        (void **)&C.peek_at_last_error,
    };

    C.h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (C.h == NULL) {
        fprintf(stderr, "compat probe: dlopen(%s): %s\n", path, dlerror());
        return -1;
    }
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        *slots[i] = dlsym(C.h, names[i]);
        if (*slots[i] == NULL) {
            fprintf(stderr, "compat probe: dlsym(%s) failed\n", names[i]);
            return -1;
        }
    }
    return 0;
}

/* ---- bookkeeping ---- */
static int g_pass = 0, g_fail = 0;
#define INFO(...)  do { printf("  "); printf(__VA_ARGS__); printf("\n"); fflush(stdout); } while (0)

#define CHECK(cond, ...)                                                \
    do {                                                                \
        if (cond) { g_pass++; INFO("PASS  " __VA_ARGS__); }            \
        else      { g_fail++; INFO("**FAIL**  " __VA_ARGS__); }        \
    } while (0)

/* NOTE: evaluate a and b EXACTLY ONCE — several call sites pass
 * side-effecting expressions (cudaFree etc.); re-evaluating them in the
 * comparison AND the format args would triple-execute the operation and
 * corrupt the printed values (SA-0157 pitfall, first run of this probe). */
#define CHECK_EQ(label, a, b)                                           \
    do {                                                                \
        int _a = (int)(a), _b = (int)(b);                               \
        CHECK(_a == _b, "%s: official=%d compat=%d", label, _a, _b);   \
    } while (0)

static uint64_t g_xs = 0x853c49e6748fea9bULL; /* same PRNG as SA-0154 probe */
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

/* Drain one side's sticky error (bounded). */
static void drain_official(void) { for (int i = 0; i < 8 && cudaGetLastError() != cudaSuccess; i++) {} }
static void drain_compat(void)   { for (int i = 0; i < 8 && C.get_last_error() != 0; i++) {} }

/* ==================================================================== */
/* P1: round-trip integrity                                              */
/* ==================================================================== */
static int rt_official(size_t bytes, const uint8_t *src)
{
    void *dev = NULL;
    uint8_t *back = (uint8_t *)malloc(bytes);
    int ok = 1;
    if (cudaMalloc(&dev, bytes) != cudaSuccess) { ok = 0; goto out; }
    if (cudaMemcpy(dev, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) ok = 0;
    if (cudaMemcpy(back, dev, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) ok = 0;
    if (ok && memcmp(src, back, bytes) != 0) { ok = 0; INFO("P1 official data mismatch @%zu", bytes); }
    if (cudaFree(dev) != cudaSuccess) ok = 0;
out:
    free(back);
    return ok;
}
static int rt_compat(size_t bytes, const uint8_t *src)
{
    void *dev = NULL;
    uint8_t *back = (uint8_t *)malloc(bytes);
    int ok = 1;
    if (C.malloc_(&dev, bytes) != 0) { ok = 0; goto out; }
    if (C.memcpy_(dev, src, bytes, 1) != 0) ok = 0;          /* HtoD */
    if (C.memcpy_(back, dev, bytes, 2) != 0) ok = 0;         /* DtoH */
    if (ok && memcmp(src, back, bytes) != 0) { ok = 0; INFO("P1 compat data mismatch @%zu", bytes); }
    if (C.free_(dev) != 0) ok = 0;
out:
    free(back);
    return ok;
}

/* ==================================================================== */
/* P7: per-thread sticky isolation (worker threads, both sides)          */
/* ==================================================================== */
struct thread_arg { int use_compat; int peek_result; };

static void *sticky_thread(void *arg)
{
    struct thread_arg *a = (struct thread_arg *)arg;
    if (a->use_compat) {
        (void)C.free_((void *)(uintptr_t)0x10);           /* error */
        a->peek_result = (int)C.peek_at_last_error();
        (void)C.get_last_error();                          /* clean up */
    } else {
        (void)cudaFree((void *)(uintptr_t)0x10);
        a->peek_result = (int)cudaPeekAtLastError();
        (void)cudaGetLastError();
    }
    return NULL;
}

int main(int argc, char **argv)
{
    static const size_t kSizes[] = { 1, 17, 4096, 1u << 20 };
    int runtime_v = 0;

    if (argc < 2) {
        fprintf(stderr, "usage: %s <path-to-libocrt_compat.so>\n", argv[0]);
        return 2;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    printf("== SA-0157 compat-mem differential probe (compat .so vs official cudart) ==\n");
    printf("   compat side : %s\n", argv[1]);
    printf("   (TEST-ONLY observer: official cudart linked for reference behavior)\n");

    if (compat_load(argv[1]) != 0) return 2;
    cudaRuntimeGetVersion(&runtime_v);
    INFO("cudart version=%d (reference side)", runtime_v);

    /* The compat side has NO init entry point — its first call below
     * exercises the lazy auto-init (OQ-2 semantics) implicitly. */

    /* ---- P1 round-trip ---- */
    printf("\n[P1] round-trip integrity (alloc→H2D→D2H→verify→free)\n");
    for (size_t i = 0; i < sizeof(kSizes) / sizeof(kSizes[0]); i++) {
        size_t bytes = kSizes[i];
        uint8_t *src = (uint8_t *)malloc(bytes);
        fill_pattern(src, bytes);
        int ok_o = rt_official(bytes, src);
        int ok_c = rt_compat(bytes, src);
        CHECK(ok_o && ok_c, "P1 roundtrip @%zu: official=%s compat=%s",
              bytes, ok_o ? "ok" : "BAD", ok_c ? "ok" : "BAD");
        free(src);
    }

    /* ---- P2 zero-size ---- */
    printf("\n[P2] cudaMalloc(0) + cudaFree(NULL)\n");
    {
        void *po = (void *)0x1, *pc = (void *)0x1;
        cudaError_t eo = cudaMalloc(&po, 0);
        cmp_error ec = C.malloc_(&pc, 0);
        CHECK_EQ("P2 cudaMalloc(0) code", eo, ec);
        CHECK(po == NULL, "P2 official ptr is NULL (%s)", po ? "NO" : "yes");
        CHECK(pc == NULL, "P2 compat ptr is NULL (%s)", pc ? "NO" : "yes");
        CHECK_EQ("P2 cudaFree(NULL) code", cudaFree(NULL), C.free_(NULL));
    }

    /* ---- P3 NULL out-param ---- */
    printf("\n[P3] cudaMalloc(NULL, 64) — code parity, no dereference\n");
    {
        cudaError_t eo = cudaMalloc(NULL, 64);
        cmp_error ec = C.malloc_(NULL, 64);
        CHECK_EQ("P3 cudaMalloc(NULL,64)", eo, ec);
        drain_official(); drain_compat();
    }

    /* ---- P4 alignment ---- */
    printf("\n[P4] allocation alignment\n");
    {
        void *po = NULL, *pc = NULL;
        cudaMalloc(&po, 4096);
        C.malloc_(&pc, 4096);
        CHECK(((uintptr_t)po % 512) == 0, "P4 official ptr %%512==0 (0x%llx)",
              (unsigned long long)(uintptr_t)po);
        CHECK(((uintptr_t)pc % 512) == 0, "P4 compat ptr %%512==0 (0x%llx)",
              (unsigned long long)(uintptr_t)pc);
        cudaFree(po);
        C.free_(pc);
    }

    /* ---- P5 bogus free ---- */
    printf("\n[P5] cudaFree(0x10) — code parity\n");
    {
        CHECK_EQ("P5 cudaFree(0x10)", cudaFree((void *)(uintptr_t)0x10),
                 C.free_((void *)(uintptr_t)0x10));
        drain_official(); drain_compat();
    }

    /* ---- P6 sticky sequence ---- */
    printf("\n[P6] sticky last-error sequence (identical sequence, both sides)\n");
    {
        /* sequence: bogus free → get → peek → peek → malloc ok → peek →
         *           get → peek                                          */
        int seq_o[8], seq_c[8];
        void *p = NULL;

        drain_official(); drain_compat();

        seq_o[0] = (int)cudaFree((void *)(uintptr_t)0x10);
        seq_o[1] = (int)cudaGetLastError();
        seq_o[2] = (int)cudaPeekAtLastError();
        seq_o[3] = (int)cudaPeekAtLastError();
        seq_o[4] = (int)cudaMalloc(&p, 64);
        if (seq_o[4] == 0) cudaFree(p);
        seq_o[5] = (int)cudaPeekAtLastError();
        seq_o[6] = (int)cudaGetLastError();
        seq_o[7] = (int)cudaPeekAtLastError();

        seq_c[0] = (int)C.free_((void *)(uintptr_t)0x10);
        seq_c[1] = (int)C.get_last_error();
        seq_c[2] = (int)C.peek_at_last_error();
        seq_c[3] = (int)C.peek_at_last_error();
        seq_c[4] = (int)C.malloc_(&p, 64);
        if (seq_c[4] == 0) C.free_(p);
        seq_c[5] = (int)C.peek_at_last_error();
        seq_c[6] = (int)C.get_last_error();
        seq_c[7] = (int)C.peek_at_last_error();

        for (int i = 0; i < 8; i++) {
            char label[48];
            snprintf(label, sizeof(label), "P6 sticky step[%d]", i);
            CHECK_EQ(label, seq_o[i], seq_c[i]);
        }
        drain_official(); drain_compat();
    }

    /* ---- P7 per-thread sticky isolation ---- */
    printf("\n[P7] sticky per-thread isolation\n");
    {
        struct thread_arg at_o = { 0, 0 }, at_c = { 1, 0 };
        pthread_t t;

        drain_official(); drain_compat();

        pthread_create(&t, NULL, sticky_thread, &at_o);
        pthread_join(t, NULL);
        int main_peek_o = (int)cudaPeekAtLastError();
        CHECK(at_o.peek_result != 0, "P7 official: worker's own Peek sees error (%d)", at_o.peek_result);
        CHECK(main_peek_o == 0, "P7 official: main Peek clean (%d)", main_peek_o);
        (void)cudaGetLastError();

        pthread_create(&t, NULL, sticky_thread, &at_c);
        pthread_join(t, NULL);
        int main_peek_c = (int)C.peek_at_last_error();
        CHECK(at_c.peek_result != 0, "P7 compat: worker's own Peek sees error (%d)", at_c.peek_result);
        CHECK(main_peek_c == 0, "P7 compat: main Peek clean (%d)", main_peek_c);
        (void)C.get_last_error();
    }

    /* ---- P8 memset truncation ---- */
    printf("\n[P8] cudaMemset low-byte truncation (0x1A5 → 0xA5)\n");
    {
        void *po = NULL, *pc = NULL;
        uint8_t back_o[64], back_c[64];
        cudaMalloc(&po, 64);
        C.malloc_(&pc, 64);
        CHECK_EQ("P8 cudaMemset code", cudaMemset(po, 0x1A5, 64), C.memset_(pc, 0x1A5, 64));
        cudaMemcpy(back_o, po, 64, cudaMemcpyDeviceToHost);
        C.memcpy_(back_c, pc, 64, 2);
        int ok_o = 1, ok_c = 1;
        for (int i = 0; i < 64; i++) {
            if (back_o[i] != 0xA5) ok_o = 0;
            if (back_c[i] != 0xA5) ok_c = 0;
        }
        CHECK(ok_o, "P8 official wrote 0xA5 to all 64 bytes");
        CHECK(ok_c, "P8 compat wrote 0xA5 to all 64 bytes");
        cudaFree(po);
        C.free_(pc);
    }

    /* ---- P9 memcpy kinds ---- */
    printf("\n[P9] memcpy kinds (HtoD/DtoH/DtoD/HtoH/Default + bogus kind)\n");
    {
        void *po = NULL, *pc = NULL;
        uint8_t src[256], src2[256], dst_o[256], dst_c[256];
        cudaMalloc(&po, 256);
        C.malloc_(&pc, 256);
        fill_pattern(src, 256);
        fill_pattern(src2, 256);

        /* HtoD + DtoH data parity */
        CHECK_EQ("P9 HtoD code", cudaMemcpy(po, src, 256, cudaMemcpyHostToDevice),
                 C.memcpy_(pc, src, 256, 1));
        CHECK_EQ("P9 DtoH code", cudaMemcpy(dst_o, po, 256, cudaMemcpyDeviceToHost),
                 C.memcpy_(dst_c, pc, 256, 2));
        CHECK(memcmp(src, dst_o, 256) == 0, "P9 official HtoD→DtoH data");
        CHECK(memcmp(src, dst_c, 256) == 0, "P9 compat HtoD→DtoH data");

        /* DtoD: fill po/pc with src2, then DtoD into fresh device
         * buffers (qo/qc), read back, compare against src2. */
        {
            void *qo = NULL, *qc = NULL;
            cudaMalloc(&qo, 256);
            C.malloc_(&qc, 256);
            cudaMemcpy(po, src2, 256, cudaMemcpyHostToDevice);   /* po = src2 */
            C.memcpy_(pc, src2, 256, 1);                          /* pc = src2 */
            CHECK_EQ("P9 DtoD code", cudaMemcpy(qo, po, 256, cudaMemcpyDeviceToDevice),
                     C.memcpy_(qc, pc, 256, 3));
            cudaMemcpy(dst_o, qo, 256, cudaMemcpyDeviceToHost);
            C.memcpy_(dst_c, qc, 256, 2);
            CHECK(memcmp(src2, dst_o, 256) == 0, "P9 official DtoD data");
            CHECK(memcmp(src2, dst_c, 256) == 0, "P9 compat DtoD data");
            cudaFree(qo);
            C.free_(qc);
        }

        /* HtoH: host→host copy (both sides) */
        {
            uint8_t h_o[64], h_c[64];
            memset(h_o, 0, 64);
            memset(h_c, 0, 64);
            CHECK_EQ("P9 HtoH code", cudaMemcpy(h_o, src, 64, cudaMemcpyHostToHost),
                     C.memcpy_(h_c, src, 64, 0));
            CHECK(memcmp(src, h_o, 64) == 0, "P9 official HtoH data");
            CHECK(memcmp(src, h_c, 64) == 0, "P9 compat HtoH data");
        }

        /* Default: direction inferred (H2D then D2H via kind=4) */
        CHECK_EQ("P9 Default H2D code", cudaMemcpy(po, src, 256, cudaMemcpyDefault),
                 C.memcpy_(pc, src, 256, 4));
        CHECK_EQ("P9 Default D2H code", cudaMemcpy(dst_o, po, 256, cudaMemcpyDefault),
                 C.memcpy_(dst_c, pc, 256, 4));
        CHECK(memcmp(src, dst_o, 256) == 0, "P9 official Default data");
        CHECK(memcmp(src, dst_c, 256) == 0, "P9 compat Default data");

        /* bogus kind: code parity (recorded; public doc return list has
         * InvalidMemcpyDirection=21) */
        CHECK_EQ("P9 bogus kind=99", cudaMemcpy(po, src, 16, (enum cudaMemcpyKind)99),
                 C.memcpy_(pc, src, 16, 99));
        drain_official(); drain_compat();

        cudaFree(po);
        C.free_(pc);
    }

    /* ---- P10 async (NULL stream + official stream via compat borrow) ---- */
    printf("\n[P10] async copies (NULL stream; official stream through compat)\n");
    {
        void *po = NULL, *pc = NULL;
        uint8_t src[4096], back[4096];
        fill_pattern(src, 4096);
        cudaMalloc(&po, 4096);
        C.malloc_(&pc, 4096);

        /* (a) NULL stream: compat async H2D → official legacy-stream sync
         *     (cross-API completion, SA-0155 S5/S6 foundation) → compat
         *     sync D2H → data. */
        CHECK_EQ("P10a compat async H2D (NULL stream)",
                 C.memcpy_async(pc, src, 4096, 1, NULL), 0);
        CHECK_EQ("P10a official sync legacy stream", cudaStreamSynchronize(NULL), 0);
        CHECK_EQ("P10a compat sync D2H", C.memcpy_(back, pc, 4096, 2), 0);
        CHECK(memcmp(src, back, 4096) == 0, "P10a data (compat async → official sync)");

        /* (b) OFFICIAL stream: compat async H2D onto a runtime-created
         *     stream handle → official sync on that stream → compat D2H.
         *     This exercises the OQ-9 borrow bridge end to end. */
        {
            cudaStream_t s = NULL;
            cudaStreamCreate(&s);
            CHECK_EQ("P10b compat async H2D (official stream)",
                     C.memcpy_async(pc, src, 4096, 1, (void *)s), 0);
            CHECK_EQ("P10b official sync (official stream)", cudaStreamSynchronize(s), 0);
            CHECK_EQ("P10b compat sync D2H", C.memcpy_(back, pc, 4096, 2), 0);
            CHECK(memcmp(src, back, 4096) == 0, "P10b data (compat async on official stream)");
            cudaStreamDestroy(s);
        }

        /* (c) async DtoD on NULL stream: fill po via compat sync H2D,
         *     then async DtoD po→pc, official sync, compat D2H verify. */
        CHECK_EQ("P10c compat sync H2D fill po", C.memcpy_(po, src, 4096, 1), 0);
        CHECK_EQ("P10c compat async DtoD", C.memcpy_async(pc, po, 4096, 3, NULL), 0);
        CHECK_EQ("P10c official sync", cudaStreamSynchronize(NULL), 0);
        CHECK_EQ("P10c compat D2H", C.memcpy_(back, pc, 4096, 2), 0);
        CHECK(memcmp(src, back, 4096) == 0, "P10c data (async DtoD)");

        /* (d) async memset on NULL stream + official stream */
        CHECK_EQ("P10d compat async memset (NULL)", C.memset_async(pc, 0x5A, 4096, NULL), 0);
        CHECK_EQ("P10d official sync", cudaStreamSynchronize(NULL), 0);
        CHECK_EQ("P10d compat D2H", C.memcpy_(back, pc, 64, 2), 0);
        int ok_d = 1;
        for (int i = 0; i < 64; i++) if (back[i] != 0x5A) ok_d = 0;
        CHECK(ok_d, "P10d data (async memset NULL stream)");
        {
            cudaStream_t s = NULL;
            cudaStreamCreate(&s);
            CHECK_EQ("P10d compat async memset (official stream)",
                     C.memset_async(pc, 0x3C, 4096, (void *)s), 0);
            CHECK_EQ("P10d official sync (official stream)", cudaStreamSynchronize(s), 0);
            CHECK_EQ("P10d compat D2H (2)", C.memcpy_(back, pc, 64, 2), 0);
            int ok_e = 1;
            for (int i = 0; i < 64; i++) if (back[i] != 0x3C) ok_e = 0;
            CHECK(ok_e, "P10d data (async memset official stream)");
            cudaStreamDestroy(s);
        }

        /* (e) async Default both directions — TRUE paired comparison:
         *     official sequence vs compat sequence, codes + data. */
        {
            void *pd = NULL;
            int eo[4], ec[4], ok_o, ok_c;

            cudaMalloc(&pd, 4096);

            eo[0] = (int)cudaMemcpyAsync(pd, src, 4096, cudaMemcpyDefault, NULL);
            eo[1] = (int)cudaStreamSynchronize(NULL);
            eo[2] = (int)cudaMemcpyAsync(back, pd, 4096, cudaMemcpyDefault, NULL);
            eo[3] = (int)cudaStreamSynchronize(NULL);
            ok_o = (eo[0] == 0 && eo[1] == 0 && eo[2] == 0 && eo[3] == 0) &&
                   memcmp(src, back, 4096) == 0;

            ec[0] = (int)C.memcpy_async(pd, src, 4096, 4, NULL);
            ec[1] = (int)cudaStreamSynchronize(NULL); /* sync via official legacy */
            ec[2] = (int)C.memcpy_async(back, pd, 4096, 4, NULL);
            ec[3] = (int)cudaStreamSynchronize(NULL);
            ok_c = (ec[0] == 0 && ec[1] == 0 && ec[2] == 0 && ec[3] == 0) &&
                   memcmp(src, back, 4096) == 0;

            CHECK_EQ("P10e async Default H2D code", eo[0], ec[0]);
            CHECK_EQ("P10e async Default D2H code", eo[2], ec[2]);
            CHECK(ok_o, "P10e official async Default data");
            CHECK(ok_c, "P10e compat async Default data");
            cudaFree(pd);
        }

        cudaFree(po);
        C.free_(pc);
    }

    /* ---- P11 memGetInfo ---- */
    printf("\n[P11] cudaMemGetInfo sanity + cross-side totals\n");
    {
        size_t fo = 0, to = 0, fc = 0, tc = 0;
        CHECK_EQ("P11 official code", cudaMemGetInfo(&fo, &to), 0);
        CHECK_EQ("P11 compat code", C.mem_get_info(&fc, &tc), 0);
        CHECK(to > 0 && fo <= to, "P11 official total=%zu free=%zu sane", to, fo);
        CHECK(tc > 0 && fc <= tc, "P11 compat total=%zu free=%zu sane", tc, fc);
        CHECK(to == tc, "P11 totals equal across sides (%zu vs %zu)", to, tc);
        INFO("P11 free delta (call-order skew): %lld bytes", (long long)fo - (long long)fc);
    }

    /* ---- P12 cross-API free ---- */
    printf("\n[P12] cross-API free (primary-context address space)\n");
    {
        void *p = NULL;
        C.malloc_(&p, 1024);
        CHECK_EQ("P12 official cudaFree(compat ptr)", cudaFree(p), 0);

        void *q = NULL;
        cudaMalloc(&q, 1024);
        CHECK_EQ("P12 compat cudaFree(official ptr)", C.free_(q), 0);
    }

    /* ---- P13 cross-side data visibility ---- */
    printf("\n[P13] cross-side data visibility\n");
    {
        void *p = NULL;
        uint8_t src[128], back[128];
        fill_pattern(src, 128);
        C.malloc_(&p, 128);
        C.memcpy_(p, src, 128, 1);                                    /* compat H2D */
        cudaError_t eo = cudaMemcpy(back, p, 128, cudaMemcpyDeviceToHost); /* official D2H */
        CHECK(eo == cudaSuccess, "P13 official D2H of compat-written buffer: code=%d", (int)eo);
        CHECK(memcmp(src, back, 128) == 0, "P13 data matches (compat write → official read)");

        cudaMalloc(&p, 128);
        cudaMemcpy(p, src, 128, cudaMemcpyHostToDevice);              /* official H2D */
        C.memcpy_(back, p, 128, 2);                                   /* compat D2H */
        CHECK(memcmp(src, back, 128) == 0, "P13 data matches (official write → compat read)");
        cudaFree(p);
    }

    /* ---- P14 memGetInfo NULL-combination parity (OQ-14 target) ---- */
    printf("\n[P14] cudaMemGetInfo NULL combinations (official lenient behavior)\n");
    {
        size_t fo, to, fc, tc;
        int eo, ec;

        /* (NULL, NULL): both sides → success */
        eo = (int)cudaMemGetInfo(NULL, NULL);
        ec = (int)C.mem_get_info(NULL, NULL);
        CHECK_EQ("P14 (NULL,NULL)", eo, ec);

        /* (&f, NULL): official writes f, success; compat must match */
        fo = 12345; fc = 54321;
        eo = (int)cudaMemGetInfo(&fo, NULL);
        ec = (int)C.mem_get_info(&fc, NULL);
        CHECK_EQ("P14 (&f,NULL) code", eo, ec);
        CHECK(fo != 12345, "P14 official wrote f (%zu)", fo);
        CHECK(fc != 54321, "P14 compat wrote f (%zu)", fc);
        CHECK(fo == fc, "P14 f values equal across sides (%zu vs %zu)", fo, fc);

        /* (NULL, &t): mirror */
        to = 12345; tc = 54321;
        eo = (int)cudaMemGetInfo(NULL, &to);
        ec = (int)C.mem_get_info(NULL, &tc);
        CHECK_EQ("P14 (NULL,&t) code", eo, ec);
        CHECK(to != 12345, "P14 official wrote t (%zu)", to);
        CHECK(tc != 54321, "P14 compat wrote t (%zu)", tc);
        CHECK(to == tc, "P14 t values equal across sides (%zu vs %zu)", to, tc);
    }

    /* ---- summary ---- */
    printf("\n== summary ==\n");
    INFO("PASS=%d  FAIL=%d", g_pass, g_fail);
    printf(g_fail == 0 ? "COMPAT-MEM PROBE: ALL AXES AGREE\n"
                       : "COMPAT-MEM PROBE: MISMATCHES FOUND\n");
    return g_fail == 0 ? 0 : 1;
}
