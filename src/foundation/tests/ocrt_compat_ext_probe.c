/*
 * ocrt_compat_ext_probe.c — SA-0158 C-level differential probe for the
 * NEW compat families (streams/events, device+properties, error
 * strings, pinned host memory, version queries) + thread-model landing.
 *
 * ⚠ TEST-ONLY OBSERVER — NOT part of the foundation.
 *   compat side: dlopen the compat .so + dlsym official names (framework
 *   style). Reference side: links the official libcudart (public headers)
 *   — black-box observation of official behavior (AGENTS.md §6).
 *
 * Axes (codes/data compared on BOTH sides; see
 * docs/understanding/compat/cudart-build.md §3):
 *   E-S1..6  streams: create/flags/priority/destroy/sync/query/
 *            waitEvent/isCapturing + foreign-handle consumption
 *   E-E1..5  events: create/flags/record/sync/query/elapsed + NULL codes
 *   E-D1..7  device: get/set/count/synchronize/attribute spread/
 *            canAccessPeer + cudaGetDeviceProperties FIELD-BY-FIELD diff
 *   E-X1     cudaGetErrorString/Name: every public enumerator + unknown
 *            codes (string parity vs official)
 *   E-P1..4  pinned: hostAlloc flags/data path/freeHost/HostRegister/
 *            HostUnregister + NULL/0-size codes
 *   E-V1     version queries (runtime + driver)
 *   E-C1     cross-API handle consumption (compat↔official both ways)
 *   E-T1     sticky parity for the new families (error → peek)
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

/* ---- compat side: dlsym'd pointers (local typedefs; ABI types match
 * the public headers already included for the reference side) ---- */
typedef int cmp_error;
typedef void *cmp_stream;   /* cudaStream_t  (OQ-9: driver handle) */
typedef void *cmp_event;    /* cudaEvent_t */

typedef cmp_error (*fn_mem1)(void **, size_t);            /* cudaMalloc   */
typedef cmp_error (*fn_mem2)(void *);                     /* cudaFree     */
typedef cmp_error (*fn_memcpy_async)(void *, const void *, size_t, int, cmp_stream);
typedef cmp_error (*fn_stream_create)(cmp_stream *);
typedef cmp_error (*fn_stream_create_flags)(cmp_stream *, unsigned);
typedef cmp_error (*fn_stream_create_prio)(cmp_stream *, unsigned, int);
typedef cmp_error (*fn_stream_destroy)(cmp_stream);
typedef cmp_error (*fn_stream_sync)(cmp_stream);
typedef cmp_error (*fn_stream_query)(cmp_stream);
typedef cmp_error (*fn_stream_wait_event)(cmp_stream, cmp_event, unsigned);
typedef cmp_error (*fn_stream_get_prio)(cmp_stream, int *);
typedef cmp_error (*fn_stream_is_capturing)(cmp_stream, int *);
typedef cmp_error (*fn_event_create)(cmp_event *);
typedef cmp_error (*fn_event_create_flags)(cmp_event *, unsigned);
typedef cmp_error (*fn_event_destroy)(cmp_event);
typedef cmp_error (*fn_event_record)(cmp_event, cmp_stream);
typedef cmp_error (*fn_event_record_flags)(cmp_event, cmp_stream, unsigned);
typedef cmp_error (*fn_event_sync)(cmp_event);
typedef cmp_error (*fn_event_query)(cmp_event);
typedef cmp_error (*fn_event_elapsed)(float *, cmp_event, cmp_event);
typedef cmp_error (*fn_get_device)(int *);
typedef cmp_error (*fn_set_device)(int);
typedef cmp_error (*fn_get_device_count)(int *);
typedef cmp_error (*fn_get_device_props)(struct cudaDeviceProp *, int);
typedef cmp_error (*fn_device_get_attr)(int *, int, int);
typedef cmp_error (*fn_device_sync)(void);
typedef cmp_error (*fn_prio_range)(int *, int *);
typedef cmp_error (*fn_can_access_peer)(int *, int, int);
typedef cmp_error (*fn_get_error_str)(int, const char **);  /* wrapper: see below */
typedef const char *(*fn_err_str)(int);
typedef cmp_error (*fn_drv_version)(int *);
typedef cmp_error (*fn_rt_version)(int *);
typedef cmp_error (*fn_host_alloc)(void **, size_t, unsigned);
typedef cmp_error (*fn_free_host)(void *);
typedef cmp_error (*fn_host_register)(void *, size_t, unsigned);
typedef cmp_error (*fn_host_unregister)(void *);
typedef cmp_error (*fn_get_last_error)(void);
typedef cmp_error (*fn_peek_last_error)(void);

static struct {
    void *h;
    fn_mem1 malloc_; fn_mem2 free_;
    fn_memcpy_async memcpy_async;
    fn_stream_create stream_create;
    fn_stream_create_flags stream_create_flags;
    fn_stream_create_prio stream_create_prio;
    fn_stream_destroy stream_destroy;
    fn_stream_sync stream_sync;
    fn_stream_query stream_query;
    fn_stream_wait_event stream_wait_event;
    fn_stream_get_prio stream_get_prio;
    fn_stream_is_capturing stream_is_capturing;
    fn_event_create event_create;
    fn_event_create_flags event_create_flags;
    fn_event_destroy event_destroy;
    fn_event_record event_record;
    fn_event_record_flags event_record_flags;
    fn_event_sync event_sync;
    fn_event_query event_query;
    fn_event_elapsed event_elapsed;
    fn_get_device get_device;
    fn_set_device set_device;
    fn_get_device_count get_device_count;
    fn_get_device_props get_device_props;
    fn_device_get_attr device_get_attr;
    fn_device_sync device_sync;
    fn_prio_range prio_range;
    fn_can_access_peer can_access_peer;
    fn_err_str get_error_string, get_error_name;
    fn_drv_version driver_get_version;
    fn_rt_version runtime_get_version;
    fn_host_alloc host_alloc;
    fn_free_host free_host;
    fn_host_register host_register;
    fn_host_unregister host_unregister;
    fn_get_last_error get_last_error;
    fn_peek_last_error peek_last_error;
} C;

static int compat_load(const char *path)
{
    static const char *names[] = {
        "cudaMalloc", "cudaFree", "cudaMemcpyAsync",
        "cudaStreamCreate", "cudaStreamCreateWithFlags",
        "cudaStreamCreateWithPriority", "cudaStreamDestroy",
        "cudaStreamSynchronize", "cudaStreamQuery", "cudaStreamWaitEvent",
        "cudaStreamGetPriority", "cudaStreamIsCapturing",
        "cudaEventCreate", "cudaEventCreateWithFlags", "cudaEventDestroy",
        "cudaEventRecord", "cudaEventRecordWithFlags", "cudaEventSynchronize",
        "cudaEventQuery", "cudaEventElapsedTime",
        "cudaGetDevice", "cudaSetDevice", "cudaGetDeviceCount",
        "cudaGetDeviceProperties", "cudaDeviceGetAttribute",
        "cudaDeviceSynchronize", "cudaDeviceGetStreamPriorityRange",
        "cudaDeviceCanAccessPeer",
        "cudaGetErrorString", "cudaGetErrorName",
        "cudaDriverGetVersion", "cudaRuntimeGetVersion",
        "cudaHostAlloc", "cudaFreeHost", "cudaHostRegister",
        "cudaHostUnregister",
        "cudaGetLastError", "cudaPeekAtLastError",
    };
    void **slots[] = {
        (void **)&C.malloc_, (void **)&C.free_, (void **)&C.memcpy_async,
        (void **)&C.stream_create, (void **)&C.stream_create_flags,
        (void **)&C.stream_create_prio, (void **)&C.stream_destroy,
        (void **)&C.stream_sync, (void **)&C.stream_query,
        (void **)&C.stream_wait_event, (void **)&C.stream_get_prio,
        (void **)&C.stream_is_capturing,
        (void **)&C.event_create, (void **)&C.event_create_flags,
        (void **)&C.event_destroy, (void **)&C.event_record,
        (void **)&C.event_record_flags, (void **)&C.event_sync,
        (void **)&C.event_query, (void **)&C.event_elapsed,
        (void **)&C.get_device, (void **)&C.set_device,
        (void **)&C.get_device_count, (void **)&C.get_device_props,
        (void **)&C.device_get_attr, (void **)&C.device_sync,
        (void **)&C.prio_range, (void **)&C.can_access_peer,
        (void **)&C.get_error_string, (void **)&C.get_error_name,
        (void **)&C.driver_get_version, (void **)&C.runtime_get_version,
        (void **)&C.host_alloc, (void **)&C.free_host,
        (void **)&C.host_register, (void **)&C.host_unregister,
        (void **)&C.get_last_error, (void **)&C.peek_last_error,
    };

    C.h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (C.h == NULL) {
        fprintf(stderr, "ext probe: dlopen(%s): %s\n", path, dlerror());
        return -1;
    }
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        *slots[i] = dlsym(C.h, names[i]);
        if (*slots[i] == NULL) {
            fprintf(stderr, "ext probe: dlsym(%s) failed\n", names[i]);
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

/* evaluate each side EXACTLY ONCE (SA-0157 pitfall-2 discipline) */
#define CHECK_EQ(label, a, b)                                           \
    do {                                                                \
        int _a = (int)(a), _b = (int)(b);                               \
        CHECK(_a == _b, "%s: official=%d compat=%d", label, _a, _b);   \
    } while (0)

static uint64_t g_xs = 0x853c49e6748fea9bULL;
static uint64_t xs_next(void)
{
    g_xs ^= g_xs >> 12; g_xs ^= g_xs << 25; g_xs ^= g_xs >> 27;
    return g_xs * 0x2545F4914F6CDD1DULL;
}
static void fill_pattern(uint8_t *buf, size_t n)
{
    for (size_t i = 0; i < n; i++) buf[i] = (uint8_t)(xs_next() >> 33);
}

static void drain_official(void) { for (int i = 0; i < 8 && cudaGetLastError() != cudaSuccess; i++) {} }
static void drain_compat(void)   { for (int i = 0; i < 8 && C.get_last_error() != 0; i++) {} }

/* ==================================================================== */
/* E-S: streams                                                          */
/* ==================================================================== */
static void es_streams(void)
{
    cmp_stream cs = NULL, cs2 = NULL, cs3 = NULL;
    cudaStream_t os = NULL, os2 = NULL;
    int op = 0, cp = 0, olo = 0, ohi = 0, clo = 0, chi = 0;
    enum cudaStreamCaptureStatus osc = (enum cudaStreamCaptureStatus)-1;
    int csc = -1;

    INFO("E-S1 stream create/destroy/sync/query (codes both sides)");
    CHECK_EQ("official streamCreate(default)", cudaStreamCreate(&os), cudaSuccess);
    CHECK_EQ("compat   streamCreate(default)", C.stream_create(&cs), 0);
    CHECK(os != NULL && cs != NULL, "handles non-NULL (official=%p compat=%p)", (void*)os, cs);
    CHECK_EQ("official streamCreate(nonBlocking)", cudaStreamCreateWithFlags(&os2, cudaStreamNonBlocking), cudaSuccess);
    CHECK_EQ("compat   streamCreateWithFlags(nonBlocking)", C.stream_create_flags(&cs2, 0x01), 0);
    CHECK_EQ("official streamSync(legacy NULL)", cudaStreamSynchronize(0), cudaSuccess);
    CHECK_EQ("compat   streamSync(legacy NULL)", C.stream_sync(NULL), 0);
    CHECK_EQ("official streamQuery(empty created)", cudaStreamQuery(os), cudaSuccess);
    CHECK_EQ("compat   streamQuery(empty created)", C.stream_query(cs), 0);
    CHECK_EQ("official streamSync(created)", cudaStreamSynchronize(os2), cudaSuccess);
    CHECK_EQ("compat   streamSync(created)", C.stream_sync(cs2), 0);

    INFO("E-S2 stream priorities");
    CHECK_EQ("official prioRange", cudaDeviceGetStreamPriorityRange(&olo, &ohi), cudaSuccess);
    CHECK_EQ("compat   prioRange", C.prio_range(&clo, &chi), 0);
    CHECK(olo == clo && ohi == chi, "range equal (official=[%d,%d] compat=[%d,%d])", olo, ohi, clo, chi);
    CHECK_EQ("official createWithPriority(0)", cudaStreamCreateWithPriority(&os, 0, 0), cudaSuccess);
    CHECK_EQ("compat   createWithPriority(0)", C.stream_create_prio(&cs3, 0, 0), 0);
    CHECK_EQ("official getPriority", cudaStreamGetPriority(os, &op), cudaSuccess);
    CHECK_EQ("compat   getPriority", C.stream_get_prio(cs3, &cp), 0);
    CHECK(op == cp, "priority equal (official=%d compat=%d)", op, cp);

    INFO("E-S3 isCapturing (never-capture build)");
    CHECK_EQ("official isCapturing(NULL)", cudaStreamIsCapturing(0, &osc), cudaSuccess);
    CHECK_EQ("compat   isCapturing(NULL)", C.stream_is_capturing(NULL, &csc), 0);
    CHECK_EQ("official isCapturing(created)", cudaStreamIsCapturing(os, &osc), cudaSuccess);
    CHECK_EQ("compat   isCapturing(created)", C.stream_is_capturing(cs, &csc), 0);
    CHECK((int)osc == csc && osc == 0, "status equal + None (official=%d compat=%d)", (int)osc, csc);

    INFO("E-S4 waitEvent cross-side (compat stream waits official event)");
    {
        cudaEvent_t oe = NULL;
        void *dev = NULL;
        uint8_t pat[64], back[64];
        fill_pattern(pat, sizeof(pat));
        CHECK_EQ("official eventCreate", cudaEventCreate(&oe), cudaSuccess);
        CHECK_EQ("official malloc", cudaMalloc(&dev, 64), cudaSuccess);
        CHECK_EQ("official H2D", cudaMemcpy(dev, pat, 64, cudaMemcpyHostToDevice), cudaSuccess);
        CHECK_EQ("official eventRecord", cudaEventRecord(oe, 0), cudaSuccess);
        CHECK_EQ("official eventSync", cudaEventSynchronize(oe), cudaSuccess);
        CHECK_EQ("compat   waitEvent(compatStream, officialEvent)",
                 C.stream_wait_event(cs, (cmp_event)oe, 0), 0);
        CHECK_EQ("compat   D2H on compat stream (async)",
                 C.memcpy_async(back, dev, 64, 2, cs), 0);
        CHECK_EQ("compat   sync(compat stream)", C.stream_sync(cs), 0);
        CHECK(memcmp(pat, back, 64) == 0, "E-S4 data path through wait+async");
        CHECK_EQ("official eventDestroy", cudaEventDestroy(oe), cudaSuccess);
        CHECK_EQ("official free", cudaFree(dev), cudaSuccess);
    }

    INFO("E-S5/E-S6 destroy + foreign-handle consumption");
    CHECK_EQ("official streamDestroy(official stream)", cudaStreamDestroy(os), cudaSuccess);
    CHECK_EQ("compat   streamDestroy(compat stream)", C.stream_destroy(cs3), 0);
    /* compat-created stream consumed by the OFFICIAL library (identity) */
    CHECK_EQ("official streamSync(compat stream)", cudaStreamSynchronize(cs2), cudaSuccess);
    CHECK_EQ("official streamDestroy(compat stream)", cudaStreamDestroy(cs2), cudaSuccess);
    /* official-created stream destroyed via compat */
    CHECK_EQ("official streamCreate (for compat destroy)", cudaStreamCreate(&os), cudaSuccess);
    CHECK_EQ("compat   streamDestroy(official stream)", C.stream_destroy((cmp_stream)os), 0);

    drain_official(); drain_compat();
}

/* ==================================================================== */
/* E-E: events                                                           */
/* ==================================================================== */
static void ee_events(void)
{
    cmp_event ce = NULL, ce2 = NULL, ce3 = NULL, ce4 = NULL;
    cudaEvent_t oe = NULL, oe2 = NULL, oe3 = NULL, oe4 = NULL;
    float oms = -1, cms = -1;
    void *dev = NULL;
    uint8_t pat[256], back[256];

    INFO("E-E1 event create/destroy + flags");
    CHECK_EQ("official eventCreate", cudaEventCreate(&oe), cudaSuccess);
    CHECK_EQ("compat   eventCreate", C.event_create(&ce), 0);
    CHECK_EQ("official eventCreateWithFlags(disableTiming)", cudaEventCreateWithFlags(&oe2, cudaEventDisableTiming), cudaSuccess);
    CHECK_EQ("compat   eventCreateWithFlags(disableTiming)", C.event_create_flags(&ce2, 0x02), 0);
    CHECK_EQ("official eventCreateWithFlags(blockingSync)", cudaEventCreateWithFlags(&oe3, cudaEventBlockingSync), cudaSuccess);
    CHECK_EQ("compat   eventCreateWithFlags(blockingSync)", C.event_create_flags(&ce3, 0x01), 0);

    INFO("E-E2 record/sync/query on legacy stream");
    fill_pattern(pat, sizeof(pat));
    CHECK_EQ("official malloc", cudaMalloc(&dev, sizeof(pat)), cudaSuccess);
    CHECK_EQ("official record(NULL)", cudaEventRecord(oe, 0), cudaSuccess);
    CHECK_EQ("compat   record(NULL)", C.event_record(ce, NULL), 0);
    CHECK_EQ("official sync", cudaEventSynchronize(oe), cudaSuccess);
    CHECK_EQ("compat   sync", C.event_sync(ce), 0);
    CHECK_EQ("official query", cudaEventQuery(oe), cudaSuccess);
    CHECK_EQ("compat   query", C.event_query(ce), 0);

    INFO("E-E3 elapsed between timing events (deterministic axes)");
    CHECK_EQ("official eventCreate (timing end)", cudaEventCreate(&oe4), cudaSuccess);
    CHECK_EQ("compat   eventCreate (timing end)", C.event_create(&ce4), 0);
    CHECK_EQ("official H2D", cudaMemcpy(dev, pat, sizeof(pat), cudaMemcpyHostToDevice), cudaSuccess);
    CHECK_EQ("official record(start)", cudaEventRecord(oe, 0), cudaSuccess);
    CHECK_EQ("compat   record(start)", C.event_record(ce, NULL), 0);
    CHECK_EQ("official D2H", cudaMemcpy(back, dev, sizeof(pat), cudaMemcpyDeviceToHost), cudaSuccess);
    CHECK_EQ("official record(end)", cudaEventRecord(oe4, 0), cudaSuccess);
    CHECK_EQ("compat   record(end)", C.event_record(ce4, NULL), 0);
    /* NOTE: deliberately NO "immediate elapsed" comparison — measured
     * FLAKY on the OFFICIAL side itself (tests/oq_elapsed_states.c
     * state A: rc=600 in 7/8 runs, rc=0 in 1/8 — the record is still in
     * flight; the official passes the driver's NOT_READY straight
     * through). Timing races are not assertions (foundation pitfall-4).
     * Two deterministic axes instead: */
    /* axis 1: end NEVER recorded → both sides report the driver's
     * INVALID_HANDLE (400) — deterministic (oq_elapsed_states C/D:
     * official 4/4 = 400; compat pass-through identical). */
    {
        cmp_event ceu = NULL;
        cudaEvent_t oeu = NULL;
        float m1 = -1, m2 = -1;
        CHECK_EQ("official eventCreate (unrecorded)", cudaEventCreate(&oeu), cudaSuccess);
        CHECK_EQ("compat   eventCreate (unrecorded)", C.event_create(&ceu), 0);
        CHECK_EQ("official elapsed(unrecorded end)", cudaEventElapsedTime(&m1, oe, oeu), cudaErrorInvalidResourceHandle);
        CHECK_EQ("compat   elapsed(unrecorded end)", C.event_elapsed(&m2, ce, ceu), 400);
        CHECK_EQ("official eventDestroy(unrecorded)", cudaEventDestroy(oeu), cudaSuccess);
        CHECK_EQ("compat   eventDestroy(unrecorded)", C.event_destroy(ceu), 0);
    }
    /* axis 2: completed events (both sides synced) → success + sane ms */
    CHECK_EQ("official legacy sync", cudaStreamSynchronize(0), cudaSuccess);
    CHECK_EQ("compat   legacy sync", C.stream_sync(NULL), 0);
    {
        int orc = cudaEventElapsedTime(&oms, oe, oe4);
        int crc = C.event_elapsed(&cms, ce, ce4);
        CHECK_EQ("official elapsed(after sync)", orc, cudaSuccess);
        CHECK_EQ("compat   elapsed(after sync)", crc, 0);
        CHECK(oms >= 0.0f && oms < 60000.0f, "official elapsed sane (%.3f ms)", oms);
        CHECK(cms >= 0.0f && cms < 60000.0f, "compat elapsed sane (%.3f ms)", cms);
    }
    CHECK(memcmp(pat, back, sizeof(pat)) == 0, "E-E3 data intact");

    INFO("E-E4 elapsed on disable-timing events (error code parity)");
    CHECK_EQ("official record(disableTiming)", cudaEventRecord(oe2, 0), cudaSuccess);
    CHECK_EQ("compat   record(disableTiming)", C.event_record(ce2, NULL), 0);
    CHECK_EQ("official elapsed(disableTiming)", cudaEventElapsedTime(&oms, oe2, oe2), cudaErrorInvalidResourceHandle);
    CHECK_EQ("compat   elapsed(disableTiming)", C.event_elapsed(&cms, ce2, ce2), 400);

    INFO("E-E5 NULL-argument codes");
    CHECK_EQ("official eventSync(NULL)", cudaEventSynchronize(0), cudaErrorInvalidResourceHandle);
    CHECK_EQ("compat   eventSync(NULL)", C.event_sync(NULL), 400);
    CHECK_EQ("official eventQuery(NULL)", cudaEventQuery(0), cudaErrorInvalidResourceHandle);
    CHECK_EQ("compat   eventQuery(NULL)", C.event_query(NULL), 400);
    CHECK_EQ("official eventDestroy(NULL)", cudaEventDestroy(0), cudaErrorInvalidResourceHandle);
    CHECK_EQ("compat   eventDestroy(NULL)", C.event_destroy(NULL), 400);
    CHECK_EQ("official streamDestroy(NULL)", cudaStreamDestroy(0), cudaErrorInvalidResourceHandle);
    CHECK_EQ("compat   streamDestroy(NULL)", C.stream_destroy(NULL), 400);

    INFO("cleanup");
    CHECK_EQ("cleanup", cudaEventDestroy(oe) + cudaEventDestroy(oe2) + cudaEventDestroy(oe3)
                       + cudaEventDestroy(oe4), 4 * cudaSuccess);
    CHECK_EQ("compat   eventDestroy x4", C.event_destroy(ce) + C.event_destroy(ce2)
                       + C.event_destroy(ce3) + C.event_destroy(ce4), 0);
    CHECK_EQ("official free", cudaFree(dev), cudaSuccess);

    drain_official(); drain_compat();
}

/* ==================================================================== */
/* E-D: device family + properties field-by-field                        */
/* ==================================================================== */
static int cmp_props(const struct cudaDeviceProp *o, const struct cudaDeviceProp *c)
{
    int mism = 0, total = 0;
#define CMPF(f) do { total++; \
        if (memcmp(&o->f, &c->f, sizeof(o->f)) != 0) { \
            mism++; INFO("  prop mismatch: %s (official vs compat differ)", #f); \
        } } while (0)
    CMPF(name); CMPF(uuid); CMPF(luidDeviceNodeMask);
    CMPF(totalGlobalMem); CMPF(sharedMemPerBlock); CMPF(regsPerBlock);
    CMPF(warpSize); CMPF(memPitch); CMPF(maxThreadsPerBlock);
    CMPF(maxThreadsDim); CMPF(maxGridSize); CMPF(totalConstMem);
    CMPF(major); CMPF(minor); CMPF(textureAlignment);
    CMPF(texturePitchAlignment); CMPF(multiProcessorCount);
    CMPF(integrated); CMPF(canMapHostMemory); CMPF(maxTexture1D);
    CMPF(maxTexture1DMipmap); CMPF(maxTexture2D); CMPF(maxTexture2DMipmap);
    CMPF(maxTexture2DLinear); CMPF(maxTexture2DGather); CMPF(maxTexture3D);
    CMPF(maxTexture3DAlt); CMPF(maxTextureCubemap); CMPF(maxTexture1DLayered);
    CMPF(maxTexture2DLayered); CMPF(maxTextureCubemapLayered);
    CMPF(maxSurface1D); CMPF(maxSurface2D); CMPF(maxSurface3D);
    CMPF(maxSurface1DLayered); CMPF(maxSurface2DLayered);
    CMPF(maxSurfaceCubemap); CMPF(maxSurfaceCubemapLayered);
    CMPF(surfaceAlignment); CMPF(concurrentKernels); CMPF(ECCEnabled);
    CMPF(pciBusID); CMPF(pciDeviceID); CMPF(pciDomainID); CMPF(tccDriver);
    CMPF(asyncEngineCount); CMPF(unifiedAddressing); CMPF(memoryBusWidth);
    CMPF(l2CacheSize); CMPF(persistingL2CacheMaxSize);
    CMPF(maxThreadsPerMultiProcessor); CMPF(streamPrioritiesSupported);
    CMPF(globalL1CacheSupported); CMPF(localL1CacheSupported);
    CMPF(sharedMemPerMultiprocessor); CMPF(regsPerMultiprocessor);
    CMPF(managedMemory); CMPF(isMultiGpuBoard); CMPF(multiGpuBoardGroupID);
    CMPF(hostNativeAtomicSupported); CMPF(pageableMemoryAccess);
    CMPF(concurrentManagedAccess); CMPF(computePreemptionSupported);
    CMPF(canUseHostPointerForRegisteredMem); CMPF(cooperativeLaunch);
    CMPF(sharedMemPerBlockOptin); CMPF(pageableMemoryAccessUsesHostPageTables);
    CMPF(directManagedMemAccessFromHost); CMPF(maxBlocksPerMultiProcessor);
    CMPF(accessPolicyMaxWindowSize); CMPF(reservedSharedMemPerBlock);
    CMPF(hostRegisterSupported); CMPF(sparseCudaArraySupported);
    CMPF(hostRegisterReadOnlySupported); CMPF(timelineSemaphoreInteropSupported);
    CMPF(memoryPoolsSupported); CMPF(gpuDirectRDMASupported);
    CMPF(gpuDirectRDMAFlushWritesOptions); CMPF(gpuDirectRDMAWritesOrdering);
    CMPF(memoryPoolSupportedHandleTypes);
    CMPF(deferredMappingCudaArraySupported); CMPF(ipcEventSupported);
    CMPF(clusterLaunch); CMPF(unifiedFunctionPointers);
    CMPF(deviceNumaConfig); CMPF(deviceNumaId); CMPF(mpsEnabled);
    CMPF(hostNumaId); CMPF(gpuPciDeviceID); CMPF(gpuPciSubsystemID);
    CMPF(hostNumaMultinodeIpcSupported);
    /* luid + reserved: DIAGNOSED, not strict-compared (first run showed
     * divergence; the facts below decide the alignment — public doc says
     * luid is "undefined on ... non-Windows platforms", and reserved is
     * reserved-for-future). */
#undef CMPF
    INFO("  diag luid official=[%02X %02X %02X %02X %02X %02X %02X %02X] mask=%u",
         (unsigned char)o->luid[0], (unsigned char)o->luid[1],
         (unsigned char)o->luid[2], (unsigned char)o->luid[3],
         (unsigned char)o->luid[4], (unsigned char)o->luid[5],
         (unsigned char)o->luid[6], (unsigned char)o->luid[7],
         o->luidDeviceNodeMask);
    INFO("  diag luid compat  =[%02X %02X %02X %02X %02X %02X %02X %02X] mask=%u",
         (unsigned char)c->luid[0], (unsigned char)c->luid[1],
         (unsigned char)c->luid[2], (unsigned char)c->luid[3],
         (unsigned char)c->luid[4], (unsigned char)c->luid[5],
         (unsigned char)c->luid[6], (unsigned char)c->luid[7],
         c->luidDeviceNodeMask);
    {
        static const unsigned char kAA = 0xAA;
        int off_aa = 1, cmp_aa = 1, off_zero = 1;
        for (size_t i = 0; i < sizeof(o->reserved)/sizeof(o->reserved[0]); i++) {
            if ((unsigned char)o->reserved[i] != kAA) off_aa = 0;
            if ((unsigned char)c->reserved[i] != kAA) cmp_aa = 0;
            if (o->reserved[i] != 0) off_zero = 0;
        }
        INFO("  diag reserved: official kept-caller-0xAA=%d official-zeroed=%d compat-kept-0xAA=%d",
             off_aa, off_zero, cmp_aa);
    }
    CHECK(mism == 0, "E-D7 cudaGetDeviceProperties field-by-field: %d/%d fields match",
          total - mism, total);
    return mism;
}

static void ed_device(void)
{
    int od = -1, cd = -1, oc = -1, cc = -1;
    int oca = -1, cca = -1;

    INFO("E-D1/E-D2 getDevice / getDeviceCount");
    CHECK_EQ("official getDevice", cudaGetDevice(&od), cudaSuccess);
    CHECK_EQ("compat   getDevice", C.get_device(&cd), 0);
    CHECK(od == cd, "device equal (official=%d compat=%d)", od, cd);
    CHECK_EQ("official getCount", cudaGetDeviceCount(&oc), cudaSuccess);
    CHECK_EQ("compat   getCount", C.get_device_count(&cc), 0);
    CHECK(oc == cc && oc >= 1, "count equal (official=%d compat=%d)", oc, cc);

    INFO("E-D3 setDevice");
    CHECK_EQ("official setDevice(0)", cudaSetDevice(0), cudaSuccess);
    CHECK_EQ("compat   setDevice(0)", C.set_device(0), 0);
    CHECK_EQ("official setDevice(7) invalid", cudaSetDevice(7), cudaErrorInvalidDevice);
    CHECK_EQ("compat   setDevice(7) invalid", C.set_device(7), 101);
    CHECK_EQ("official setDevice(-1)", cudaSetDevice(-1), cudaErrorInvalidDevice);
    CHECK_EQ("compat   setDevice(-1)", C.set_device(-1), 101);
    CHECK_EQ("official getDevice after invalid set", cudaGetDevice(&od), cudaSuccess);
    CHECK_EQ("compat   getDevice after invalid set", C.get_device(&cd), 0);
    CHECK(od == cd, "device still equal (official=%d compat=%d)", od, cd);

    INFO("E-D4 deviceSynchronize");
    CHECK_EQ("official deviceSync", cudaDeviceSynchronize(), cudaSuccess);
    CHECK_EQ("compat   deviceSync", C.device_sync(), 0);

    INFO("E-D5 deviceGetAttribute spread");
    {
        static const int attrs[] = {
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 18, 19, 20,
            30, 31, 32, 33, 34, 35, 37, 38, 39, 40, 41, 50, 51,
            75, 76, 78, 79, 80, 81, 82, 83, 84, 85, 86, 88, 90, 91, 95,
            97, 99, 100, 101, 106, 108, 109, 111, 112, 113, 114, 115,
            116, 117, 118, 119, 120, 121, 125, 130, 131, 133, 134, 139,
            140, 143, 147,
            /* unsupported / out-of-range: code parity axes */
            0, 999, -3,
        };
        int mism = 0;
        for (size_t i = 0; i < sizeof(attrs)/sizeof(attrs[0]); i++) {
            int ov = -12345, cv = -12345;
            int orc = cudaDeviceGetAttribute(&ov, attrs[i], 0);
            int crc = C.device_get_attr(&cv, attrs[i], 0);
            if (orc != crc || (orc == cudaSuccess && ov != cv)) {
                mism++;
                INFO("  attr %d mismatch: official(code=%d,val=%d) compat(code=%d,val=%d)",
                     attrs[i], orc, ov, crc, cv);
            }
        }
        CHECK(mism == 0, "E-D5 attribute spread: %zu attrs compared, %d mismatches",
              sizeof(attrs)/sizeof(attrs[0]), mism);
        /* invalid device ordinal → code parity */
        {
            int ov = 0, cv = 0;
            CHECK_EQ("official attr dev=7", cudaDeviceGetAttribute(&ov, 1, 7), cudaErrorInvalidDevice);
            CHECK_EQ("compat   attr dev=7", C.device_get_attr(&cv, 1, 7), 101);
        }
    }

    INFO("E-D6 canAccessPeer");
    CHECK_EQ("official canAccessPeer(0,0)", cudaDeviceCanAccessPeer(&oca, 0, 0), cudaSuccess);
    CHECK_EQ("compat   canAccessPeer(0,0)", C.can_access_peer(&cca, 0, 0), 0);
    CHECK(oca == cca, "value equal (official=%d compat=%d)", oca, cca);
    CHECK_EQ("official canAccessPeer(0,7)", cudaDeviceCanAccessPeer(&oca, 0, 7), cudaErrorInvalidDevice);
    CHECK_EQ("compat   canAccessPeer(0,7)", C.can_access_peer(&cca, 0, 7), 101);

    INFO("E-D7 cudaGetDeviceProperties field-by-field");
    {
        struct cudaDeviceProp op, cp;
        memset(&op, 0xAA, sizeof(op));
        memset(&cp, 0xAA, sizeof(cp));
        CHECK_EQ("official getDeviceProperties", cudaGetDeviceProperties(&op, 0), cudaSuccess);
        CHECK_EQ("compat   getDeviceProperties", C.get_device_props(&cp, 0), 0);
        cmp_props(&op, &cp);
        INFO("  (info) name='%s' major=%d minor=%d SMs=%d totalMem=%zu",
             op.name, op.major, op.minor, op.multiProcessorCount, op.totalGlobalMem);
        /* invalid ordinal → code parity */
        CHECK_EQ("official props dev=7", cudaGetDeviceProperties(&op, 7), cudaErrorInvalidDevice);
        CHECK_EQ("compat   props dev=7", C.get_device_props(&cp, 7), 101);
    }

    drain_official(); drain_compat();
}

/* ==================================================================== */
/* E-X1: error names/strings                                             */
/* ==================================================================== */
static void ex_error_strings(void)
{
    /* every enumerator of the public enum cudaError (driver_types.h
     * 199-1124) — the compat table must return IDENTICAL strings */
    static const int known[] = {
        0,1,2,3,4,5,6,7,8,9,12,13,16,17,18,19,20,21,22,23,24,25,26,27,28,
        31,32,34,35,36,37,43,44,45,46,49,52,53,65,66,67,68,69,98,100,101,
        102,103,127,200,201,205,206,207,208,209,210,211,212,213,214,215,
        216,217,218,219,220,221,222,223,224,225,226,300,301,302,303,304,
        400,401,402,500,600,700,701,702,703,704,705,708,709,710,711,712,
        713,714,715,716,717,718,719,720,721,800,801,802,803,804,805,806,
        807,808,809,810,811,812,900,901,902,903,904,905,906,907,908,909,
        910,911,912,913,914,915,999,10000,
    };
    /* values NOT in the enum: official behavior observed, not assumed */
    static const int unknown[] = { 10, 11, 14, 15, 29, 30, 33, 51, 54, 97,
                                   128, 202, 203, 204, 706, 707, 722, 998,
                                   1001, 65535, -1 };
    int name_mism = 0, str_mism = 0, unk_mism = 0;

    for (size_t i = 0; i < sizeof(known)/sizeof(known[0]); i++) {
        const char *on = cudaGetErrorName(known[i]);
        const char *os_ = cudaGetErrorString(known[i]);
        const char *cn = C.get_error_name(known[i]);
        const char *cs = C.get_error_string(known[i]);
        if (!on || !cn || strcmp(on, cn) != 0) {
            name_mism++;
            INFO("  name mismatch @%d: official='%s' compat='%s'", known[i],
                 on ? on : "(null)", cn ? cn : "(null)");
        }
        if (!os_ || !cs || strcmp(os_, cs) != 0) {
            str_mism++;
            INFO("  string mismatch @%d: official='%s' compat='%s'", known[i],
                 os_ ? os_ : "(null)", cs ? cs : "(null)");
        }
    }
    CHECK(name_mism == 0, "E-X1 cudaGetErrorName: %zu enumerators, %d mismatches",
          sizeof(known)/sizeof(known[0]), name_mism);
    CHECK(str_mism == 0, "E-X1 cudaGetErrorString: %zu enumerators, %d mismatches",
          sizeof(known)/sizeof(known[0]), str_mism);

    for (size_t i = 0; i < sizeof(unknown)/sizeof(unknown[0]); i++) {
        const char *on = cudaGetErrorName(unknown[i]);
        const char *cn = C.get_error_name(unknown[i]);
        int same = (on == NULL && cn == NULL) ||
                   (on && cn && strcmp(on, cn) == 0);
        if (!same) {
            unk_mism++;
            INFO("  unknown-code mismatch @%d: official='%s' compat='%s'",
                 unknown[i], on ? on : "(null)", cn ? cn : "(null)");
        }
    }
    CHECK(unk_mism == 0, "E-X1 unknown codes: %zu probed, %d mismatches (official fallback aligned)",
          sizeof(unknown)/sizeof(unknown[0]), unk_mism);
}

/* ==================================================================== */
/* E-P: pinned host memory                                               */
/* ==================================================================== */
static void ep_pinned(void)
{
    static const unsigned flagset[] = { 0x00, 0x01, 0x02, 0x04 };
    size_t sizes[] = { 64, 1u << 20 };

    INFO("E-P1 hostAlloc flags + data path");
    for (size_t si = 0; si < 2; si++) {
        for (size_t fi = 0; fi < 4; fi++) {
            char label[64];
            void *oh = NULL, *ch = NULL;
            void *dev = NULL;
            uint8_t pat[64], back[64];
            fill_pattern(pat, sizeof(pat));
            snprintf(label, sizeof(label), "official hostAlloc(%zu,0x%02X)", sizes[si], flagset[fi]);
            int orc = cudaHostAlloc(&oh, sizes[si], flagset[fi]);
            snprintf(label, sizeof(label), "compat   hostAlloc(%zu,0x%02X)", sizes[si], flagset[fi]);
            int crc = C.host_alloc(&ch, sizes[si], flagset[fi]);
            CHECK_EQ(label, orc, crc);
            if (orc == cudaSuccess && oh) {
                /* data path through pinned source (async on legacy stream) */
                memcpy(oh, pat, 64); /* hostAlloc does NOT clear (driver contract) */
                CHECK_EQ("official malloc(dev)", cudaMalloc(&dev, 64), cudaSuccess);
                CHECK_EQ("official async H2D from pinned", cudaMemcpyAsync(dev, oh, 64, cudaMemcpyHostToDevice, 0), cudaSuccess);
                CHECK_EQ("official sync", cudaDeviceSynchronize(), cudaSuccess);
                CHECK_EQ("official D2H", cudaMemcpy(back, dev, 64, cudaMemcpyDeviceToHost), cudaSuccess);
                CHECK(memcmp(pat, back, 64) == 0, "pinned data path flag=0x%02X size=%zu", flagset[fi], sizes[si]);
                CHECK_EQ("official free", cudaFree(dev), cudaSuccess);
                CHECK_EQ("official freeHost", cudaFreeHost(oh), cudaSuccess);
            }
            if (crc == 0 && ch) {
                CHECK_EQ("compat   freeHost", C.free_host(ch), 0);
            }
        }
    }

    INFO("E-P2 freeHost(NULL) / hostAlloc(0) codes");
    CHECK_EQ("official freeHost(NULL)", cudaFreeHost(NULL), cudaSuccess);
    CHECK_EQ("compat   freeHost(NULL)", C.free_host(NULL), 0);
    {
        void *oh = NULL, *ch = NULL;
        int orc = cudaHostAlloc(&oh, 0, 0);
        int crc = C.host_alloc(&ch, 0, 0);
        CHECK_EQ("official hostAlloc(0)", orc, crc);
        if (orc == cudaSuccess && oh) cudaFreeHost(oh);
        if (crc == 0 && ch) C.free_host(ch);
    }

    INFO("E-P3 hostRegister / unregister — side-local sequences (codes)");
    {
        /* official side: register → double (712) → unregister */
        void *reg = malloc(4096);
        memset(reg, 0, 4096);
        CHECK_EQ("official hostRegister", cudaHostRegister(reg, 4096, 0), cudaSuccess);
        CHECK_EQ("official hostRegister(again)", cudaHostRegister(reg, 4096, 0), cudaErrorHostMemoryAlreadyRegistered);
        CHECK_EQ("official hostUnregister", cudaHostUnregister(reg), cudaSuccess);
        CHECK_EQ("official hostUnregister(again)", cudaHostUnregister(reg), cudaErrorHostMemoryNotRegistered);
        free(reg);
    }
    {
        /* compat side: same sequence */
        void *reg = malloc(4096);
        memset(reg, 0, 4096);
        CHECK_EQ("compat   hostRegister", C.host_register(reg, 4096, 0), 0);
        CHECK_EQ("compat   hostRegister(again)", C.host_register(reg, 4096, 0), 712);
        CHECK_EQ("compat   hostUnregister", C.host_unregister(reg), 0);
        CHECK_EQ("compat   hostUnregister(again)", C.host_unregister(reg), 713);
        free(reg);
    }
    {
        void *reg = malloc(4096);
        void *dev = NULL;
        uint8_t pat[64], back[64];
        fill_pattern(pat, 64);
        memset(reg, 0, 64); memcpy(reg, pat, 64);
        CHECK_EQ("compat hostRegister", C.host_register(reg, 4096, 0), 0);
        CHECK_EQ("official malloc(dev)", cudaMalloc(&dev, 64), cudaSuccess);
        CHECK_EQ("official async H2D from registered", cudaMemcpyAsync(dev, reg, 64, cudaMemcpyHostToDevice, 0), cudaSuccess);
        CHECK_EQ("official sync", cudaDeviceSynchronize(), cudaSuccess);
        CHECK_EQ("official D2H", cudaMemcpy(back, dev, 64, cudaMemcpyDeviceToHost), cudaSuccess);
        CHECK(memcmp(pat, back, 64) == 0, "registered-memory data path");
        CHECK_EQ("official hostUnregister", cudaHostUnregister(reg), cudaSuccess);
        CHECK_EQ("official free(dev)", cudaFree(dev), cudaSuccess);
        free(reg);
    }

    INFO("E-P4 hostRegister(NULL) code");
    CHECK_EQ("official hostRegister(NULL)", cudaHostRegister(NULL, 64, 0), cudaErrorInvalidValue);
    CHECK_EQ("compat   hostRegister(NULL)", C.host_register(NULL, 64, 0), 1);

    drain_official(); drain_compat();
}

/* ==================================================================== */
/* E-V1: version queries                                                 */
/* ==================================================================== */
static void ev_versions(void)
{
    int ov = -1, cv = -1;
    INFO("E-V1 version queries");
    CHECK_EQ("official runtimeGetVersion", cudaRuntimeGetVersion(&ov), cudaSuccess);
    CHECK_EQ("compat   runtimeGetVersion", C.runtime_get_version(&cv), 0);
    CHECK(ov == cv, "runtime version equal (official=%d compat=%d)", ov, cv);
    ov = cv = -1;
    CHECK_EQ("official driverGetVersion", cudaDriverGetVersion(&ov), cudaSuccess);
    CHECK_EQ("compat   driverGetVersion", C.driver_get_version(&cv), 0);
    CHECK(ov == cv, "driver version equal (official=%d compat=%d)", ov, cv);
    drain_official(); drain_compat();
}

/* ==================================================================== */
/* E-T1: sticky parity for new families                                  */
/* ==================================================================== */
static void et_sticky(void)
{
    int oe, ce;
    INFO("E-T1 sticky parity (setDevice invalid → peek)");
    (void)cudaSetDevice(7);            /* error into official sticky */
    oe = (int)cudaPeekAtLastError();
    (void)cudaGetLastError();          /* reset */
    (void)C.set_device(7);
    ce = (int)C.peek_last_error();
    (void)C.get_last_error();
    CHECK(oe == ce && oe != 0, "peek equal + nonzero (official=%d compat=%d)", oe, ce);
    /* success does not clear sticky (SA-0157 E3 semantics held by core) */
    (void)C.set_device(7);
    (void)C.set_device(0);             /* success */
    ce = (int)C.peek_last_error();
    (void)C.get_last_error();
    CHECK(ce != 0, "sticky survives success (peek=%d)", ce);
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <path-to-libocrt_compat.so>\n", argv[0]);
        return 2;
    }
    if (compat_load(argv[1]) != 0) return 2;

    printf("== SA-0158 compat ext probe vs official cudart ==\n");
    es_streams();
    ee_events();
    ed_device();
    ex_error_strings();
    ep_pinned();
    ev_versions();
    et_sticky();

    printf("== ext probe: %d PASS / %d FAIL ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
