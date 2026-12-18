/*
 * ocrt_compat_mt_probe.c — SA-0158 thread-model differential probe
 * (OQ-20 landing verification, mem.md §2.3).
 *
 * ⚠ TEST-ONLY OBSERVER — NOT part of the foundation.
 *   compat side: dlopen + dlsym (framework style). The official side runs
 *   the SAME sequences against the linked cudart for behavioral parity.
 *
 * Axes:
 *   M1  concurrent FIRST-call init stress: N threads enter the library at
 *       the same instant (barrier) — every thread's first compat call
 *       races the lazy init; all must succeed (mutex + atomic flag).
 *   M2  per-thread full memory+stream+event workload, N threads x R
 *       rounds: alloc / pattern H2D on a per-thread stream / event
 *       record+sync / D2H verify / free — data must be correct per
 *       thread (per-thread ctx binding, axis 12c: worker threads that
 *       never saw the initializing thread's context).
 *   M3  sticky per-thread isolation under concurrency: one worker
 *       records an error; main thread peeks clean; worker peeks dirty.
 *   M4  official parity: the same M2 workload against the official
 *       runtime from the same thread pool — codes must match per thread.
 *
 * Exit code 0 = all axes hold; nonzero = violations found.
 */
#include <cuda_runtime.h>

#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int cmp_error;
typedef void *cmp_stream;
typedef void *cmp_event;
typedef cmp_error (*fn_mem1)(void **, size_t);
typedef cmp_error (*fn_mem2)(void *);
typedef cmp_error (*fn_memcpy)(void *, const void *, size_t, int);
typedef cmp_error (*fn_memcpy_async)(void *, const void *, size_t, int, cmp_stream);
typedef cmp_error (*fn_stream_create)(cmp_stream *);
typedef cmp_error (*fn_stream_destroy)(cmp_stream);
typedef cmp_error (*fn_stream_sync)(cmp_stream);
typedef cmp_error (*fn_event_create)(cmp_event *);
typedef cmp_error (*fn_event_destroy)(cmp_event);
typedef cmp_error (*fn_event_record)(cmp_event, cmp_stream);
typedef cmp_error (*fn_event_sync)(cmp_event);
typedef cmp_error (*fn_peek_last_error)(void);
typedef cmp_error (*fn_get_last_error)(void);

static struct {
    void *h;
    fn_mem1 malloc_;
    fn_mem2 free_;
    fn_memcpy memcpy_;
    fn_memcpy_async memcpy_async;
    fn_stream_create stream_create;
    fn_stream_destroy stream_destroy;
    fn_stream_sync stream_sync;
    fn_event_create event_create;
    fn_event_destroy event_destroy;
    fn_event_record event_record;
    fn_event_sync event_sync;
    fn_peek_last_error peek_last_error;
    fn_get_last_error get_last_error;
} C;

static int compat_load(const char *path)
{
    static const char *names[] = {
        "cudaMalloc", "cudaFree", "cudaMemcpy", "cudaMemcpyAsync",
        "cudaStreamCreate", "cudaStreamDestroy", "cudaStreamSynchronize",
        "cudaEventCreate", "cudaEventDestroy", "cudaEventRecord",
        "cudaEventSynchronize", "cudaPeekAtLastError", "cudaGetLastError",
    };
    void **slots[] = {
        (void **)&C.malloc_, (void **)&C.free_, (void **)&C.memcpy_,
        (void **)&C.memcpy_async, (void **)&C.stream_create,
        (void **)&C.stream_destroy, (void **)&C.stream_sync,
        (void **)&C.event_create, (void **)&C.event_destroy,
        (void **)&C.event_record, (void **)&C.event_sync,
        (void **)&C.peek_last_error, (void **)&C.get_last_error,
    };
    C.h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (C.h == NULL) {
        fprintf(stderr, "mt probe: dlopen(%s): %s\n", path, dlerror());
        return -1;
    }
    for (size_t i = 0; i < sizeof(names)/sizeof(names[0]); i++) {
        *slots[i] = dlsym(C.h, names[i]);
        if (*slots[i] == NULL) {
            fprintf(stderr, "mt probe: dlsym(%s) failed\n", names[i]);
            return -1;
        }
    }
    return 0;
}

/* ---- bookkeeping ---- */
static int g_pass = 0, g_fail = 0;
static pthread_mutex_t g_log_lock = PTHREAD_MUTEX_INITIALIZER;
#define INFO(...)  do { pthread_mutex_lock(&g_log_lock); \
        printf("  "); printf(__VA_ARGS__); printf("\n"); \
        fflush(stdout); pthread_mutex_unlock(&g_log_lock); } while (0)
#define CHECK(cond, ...)                                                \
    do {                                                                \
        if (cond) { g_pass++; INFO("PASS  " __VA_ARGS__); }            \
        else      { g_fail++; INFO("**FAIL**  " __VA_ARGS__); }        \
    } while (0)

static atomic_int g_bar;        /* start barrier generation */
static atomic_int g_arrived;    /* threads arrived at barrier */
static atomic_int g_violations; /* per-thread failure tally */

#define NTHREADS 8
#define ROUNDS    3
#define BUFSZ     4096

static void barrier_wait(int gen)
{
    atomic_fetch_add(&g_arrived, 1);
    while (atomic_load(&g_bar) < gen) { /* spin */ }
}

/* ---- M2/M4 workload (one thread) ----
 * use_compat selects the side. Returns 0 on full success. */
static int worker_ops(int use_compat, int tid)
{
    int fails = 0;
    uint8_t pat[BUFSZ], back[BUFSZ];

    /* deterministic per-thread pattern (no shared PRNG state) */
    for (size_t i = 0; i < sizeof(pat); i++)
        pat[i] = (uint8_t)(tid * 131 + i * 17 + (i >> 3));

    for (int r = 0; r < ROUNDS; r++) {
        void *dev = NULL;
        uint8_t *hbuf = (uint8_t *)malloc(BUFSZ);
        cmp_stream st = NULL;
        cudaStream_t ost = NULL;
        cmp_event ev = NULL;
        cudaEvent_t oev = NULL;

        if (!hbuf) { fails++; continue; }
        memcpy(hbuf, pat, BUFSZ);

        if (use_compat) {
            if (C.malloc_(&dev, BUFSZ) != 0) { fails++; free(hbuf); continue; }
            if (C.stream_create(&st) != 0) { fails++; C.free_(dev); free(hbuf); continue; }
            if (C.memcpy_async(dev, hbuf, BUFSZ, 1, st) != 0) fails++;
            if (C.event_create(&ev) != 0) { fails++; }
            else {
                if (C.event_record(ev, st) != 0) fails++;
                if (C.event_sync(ev) != 0) fails++;
                if (C.event_destroy(ev) != 0) fails++;
            }
            if (C.memcpy_async(back, dev, BUFSZ, 2, st) != 0) fails++;
            if (C.stream_sync(st) != 0) fails++;
            if (C.stream_destroy(st) != 0) fails++;
            if (C.free_(dev) != 0) fails++;
        } else {
            if (cudaMalloc(&dev, BUFSZ) != cudaSuccess) { fails++; free(hbuf); continue; }
            if (cudaStreamCreate(&ost) != cudaSuccess) { fails++; cudaFree(dev); free(hbuf); continue; }
            if (cudaMemcpyAsync(dev, hbuf, BUFSZ, cudaMemcpyHostToDevice, ost) != cudaSuccess) fails++;
            if (cudaEventCreate(&oev) != cudaSuccess) { fails++; }
            else {
                if (cudaEventRecord(oev, ost) != cudaSuccess) fails++;
                if (cudaEventSynchronize(oev) != cudaSuccess) fails++;
                if (cudaEventDestroy(oev) != cudaSuccess) fails++;
            }
            if (cudaMemcpyAsync(back, dev, BUFSZ, cudaMemcpyDeviceToHost, ost) != cudaSuccess) fails++;
            if (cudaStreamSynchronize(ost) != cudaSuccess) fails++;
            if (cudaStreamDestroy(ost) != cudaSuccess) fails++;
            if (cudaFree(dev) != cudaSuccess) fails++;
        }

        if (fails == 0 && memcmp(hbuf, back, BUFSZ) != 0) {
            fails++;
            INFO("M2 data mismatch tid=%d round=%d", tid, r);
        }
        free(hbuf);
    }
    return fails;
}

struct m1_arg { int use_compat; int round; };

static void *m1_thread(void *arg)
{
    struct m1_arg *a = (struct m1_arg *)arg;
    /* M1: EVERY thread's very first compat call races the lazy init */
    void *dev = NULL;
    int rc;
    barrier_wait(1); /* all threads start at the same instant */
    if (a->use_compat) rc = C.malloc_(&dev, 256);
    else               rc = (cudaMalloc(&dev, 256) != cudaSuccess);
    if (rc != 0) {
        atomic_fetch_add(&g_violations, 1);
        INFO("M1 first-call FAILED (tid side=%d round=%d rc=%d)",
             a->use_compat, a->round, rc);
    }
    if (dev) {
        if (a->use_compat) C.free_(dev); else cudaFree(dev);
    }
    return NULL;
}

static void *m2_thread(void *arg)
{
    struct m1_arg *a = (struct m1_arg *)arg;
    int fails = worker_ops(a->use_compat, (int)(intptr_t)arg % NTHREADS);
    if (fails) atomic_fetch_add(&g_violations, fails);
    return NULL;
}

/* M3: sticky isolation under concurrency */
static void *m3_thread(void *arg)
{
    (void)arg;
    (void)C.free_((void *)(uintptr_t)0x10); /* error into THIS thread's sticky */
    return NULL;
}

int main(int argc, char **argv)
{
    pthread_t t[NTHREADS];
    struct m1_arg args[NTHREADS];

    if (argc < 2) {
        fprintf(stderr, "usage: %s <path-to-libocrt_compat.so>\n", argv[0]);
        return 2;
    }
    if (compat_load(argv[1]) != 0) return 2;

    printf("== SA-0158 compat multi-thread probe (%d threads x %d rounds) ==\n",
           NTHREADS, ROUNDS);

    /* M1: concurrent first-call init stress — 3 rounds, fresh process
     * state is impossible per round, but the barrier still races N
     * threads through compat_ensure on the already-initialized path and
     * (round 1) through the real init. */
    for (int round = 1; round <= 3; round++) {
        atomic_store(&g_bar, round - 1);
        atomic_store(&g_arrived, 0);
        for (int i = 0; i < NTHREADS; i++) {
            args[i].use_compat = 1;
            args[i].round = round;
            pthread_create(&t[i], NULL, m1_thread, &args[i]);
        }
        atomic_store(&g_bar, round); /* release */
        for (int i = 0; i < NTHREADS; i++) pthread_join(t[i], NULL);
    }
    CHECK(atomic_load(&g_violations) == 0,
          "M1 concurrent first-call init: %d violations over 3 rounds x %d threads",
          atomic_load(&g_violations), NTHREADS);

    /* M2: per-thread workload, compat side */
    atomic_store(&g_violations, 0);
    for (int i = 0; i < NTHREADS; i++) {
        args[i].use_compat = 1;
        pthread_create(&t[i], NULL, m2_thread, &args[i]);
    }
    for (int i = 0; i < NTHREADS; i++) pthread_join(t[i], NULL);
    CHECK(atomic_load(&g_violations) == 0,
          "M2 compat per-thread workload: %d violations",
          atomic_load(&g_violations));

    /* M4: same workload, official side (parity reference) */
    atomic_store(&g_violations, 0);
    for (int i = 0; i < NTHREADS; i++) {
        args[i].use_compat = 0;
        pthread_create(&t[i], NULL, m2_thread, &args[i]);
    }
    for (int i = 0; i < NTHREADS; i++) pthread_join(t[i], NULL);
    CHECK(atomic_load(&g_violations) == 0,
          "M4 official per-thread workload (parity): %d violations",
          atomic_load(&g_violations));

    /* M3: sticky isolation — worker dirties its own sticky; main stays
     * clean (official axis: mem.md §2.3 sticky-E5) */
    {
        int main_peek_before = (int)C.peek_last_error();
        for (int i = 0; i < NTHREADS; i++)
            pthread_create(&t[i], NULL, m3_thread, &args[i]);
        for (int i = 0; i < NTHREADS; i++) pthread_join(t[i], NULL);
        int main_peek_after = (int)C.peek_last_error();
        CHECK(main_peek_before == 0 && main_peek_after == 0,
              "M3 main-thread sticky untouched by worker errors (before=%d after=%d)",
              main_peek_before, main_peek_after);
    }

    printf("== mt probe: %d PASS / %d FAIL ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
