/*
 * ocrt_compat_x159_probe.c — SA-0159 C-level differential probe for the
 * 64 new compat symbols (T1 real / T2 bookkeeping / T3 gates).
 *
 * ⚠ TEST-ONLY OBSERVER — NOT part of the foundation.
 *   compat side: dlopen(argv[1]) + dlsym official names (framework style).
 *   Reference side: links the official libcudart (public headers) + dlsym
 *   of official-EXPORTED internal symbols (__cuda*) for observation.
 *
 * Axes (compared on BOTH sides wherever the official side is safely
 * observable; see docs/understanding/compat/pytorch-mem-e2e.md §3):
 *   X1  cudaPointerGetAttributes parity: pointer-class matrix (device /
 *       pinned / heap / stack / NULL / garbage — the managed axis is
 *       UNOBSERVABLE on WSL: cudaMallocManaged fails there, design probe P1)
 *       × (ret, type, device, alias kinds) + attributes==NULL + sticky
 *       parity + reserved-non-clearing
 *   X2  cudaProfilerStart/Stop parity (no tool attached)
 *   X3  cudaDeviceGetPCIBusId parity (ret + string)
 *   X4  __cudaGetKernel miss parity (ret compared; out-param value
 *       RECORDED both sides — the design probe did not capture what the
 *       official writes on miss)
 *   X5  __cudaPush/PopCallConfiguration parity (push ret, pop round-trip
 *       values, empty-pop ret + sticky both sides, then drain)
 *   X6  registration bookkeeping functional (COMPAT-ONLY by design: a fake
 *       fatbin image is not safe to hand the official parser)
 *   X7  gate contract: all remaining gates (44 public + __cudaLaunchKernel
 *       after the SA-0162 func/attr promotion removed 4 — see the table
 *       comment) exist (dlsym), return 801, and leave sticky CLEAN;
 *       __cudaInitModule → 1
 *
 * Exit code 0 = all compared axes agree; nonzero = mismatches found.
 */
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- local ABI mirrors (layout verified against the official headers by
 * the design probe P0: sizeof(cudaPointerAttributes)==88, offsets
 * type=0 device=4 devicePointer=8 hostPointer=16 reserved=24;
 * sizeof(dim3)==12) ---- */
struct x159_attrs {
    int  type;          /* enum cudaMemoryType (int ABI) */
    int  device;
    void *devicePointer;
    void *hostPointer;
    long reserved[8];
};
struct x159_dim3 { unsigned int x, y, z; };
_Static_assert(sizeof(struct x159_attrs) == 88, "attrs ABI mirror");
_Static_assert(sizeof(struct x159_dim3) == 12, "dim3 ABI mirror");

typedef int cmp_error;

typedef cmp_error (*fn_pga)(struct x159_attrs *, const void *);
typedef cmp_error (*fn_prof)(void);
typedef cmp_error (*fn_pci)(char *, int, int);
typedef cmp_error (*fn_getkernel)(void **, const void *);
typedef unsigned  (*fn_push)(struct x159_dim3, struct x159_dim3, size_t, void *);
typedef cmp_error (*fn_pop)(struct x159_dim3 *, struct x159_dim3 *, size_t *, void *);
typedef void *(*fn_regfb)(void *);
typedef void (*fn_regfb_end)(void *);
typedef void (*fn_regfn)(void *, const void *, void *, const char *, int,
                         void *, void *, void *, void *, void *);
typedef void (*fn_regvar)(void *, void *, void *, const char *, int, size_t,
                          int, int);
typedef void (*fn_unregfb)(void *);
typedef cmp_error (*fn_get_last_error)(void);
typedef char (*fn_initmod)(void *);
typedef cmp_error (*fn_capinfo)(void *, int *, unsigned long long *,
                                void **, const void **, const void **,
                                size_t *);
typedef cmp_error (*fn_entrypoint)(const char *, void **, unsigned int,
                                   unsigned long long, int *);
typedef cmp_error (*fn_gate0)(void); /* generic gate caller: gates ignore
                                      * their args by contract (x86-64 SysV:
                                      * an arg-ignoring callee reads nothing,
                                      * so the mismatched call shape is
                                      * observationally safe) */

static struct {
    void *h;
    fn_pga pga;
    fn_prof profiler_start, profiler_stop;
    fn_pci pci_bus_id;
    fn_getkernel get_kernel;
    fn_push push_cfg;
    fn_pop  pop_cfg;
    fn_regfb reg_fatbin;
    fn_regfb_end reg_fatbin_end;
    fn_regfn reg_function;
    fn_regvar reg_var;
    fn_unregfb unreg_fatbin;
    fn_get_last_error get_last_error;
    fn_initmod init_module;
    fn_capinfo cap_info;
    fn_entrypoint entry_point;
} C;

static int npass, nfail;

#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        if (cond) { npass++; printf("  PASS "); printf(__VA_ARGS__); printf("\n"); } \
        else      { nfail++; printf("  FAIL "); printf(__VA_ARGS__); printf("\n"); } \
    } while (0)

#define CHECK_EQ(label, official, compat)                                       \
    do {                                                                        \
        long _o = (long)(official);                                             \
        long _c = (long)(compat);                                               \
        if (_o == _c) { npass++; printf("  PASS %s (=%ld)\n", label, _o); }     \
        else { nfail++; printf("  FAIL %s official=%ld compat=%ld\n",           \
                                label, _o, _c); }                               \
    } while (0)

static const char *kind(const void *a, const void *b)
{
    if (a == NULL) return "NULL";
    if (a == b)    return "SAME";
    return "DIFF";
}

static void *load_sym(const char *name)
{
    void *p = dlsym(C.h, name);
    if (p == NULL) fprintf(stderr, "x159 probe: dlsym(%s): %s\n", name, dlerror());
    return p;
}

/* fake "host stub" for the X6 bookkeeping axis */
static void fake_stub(void) { }

/* ---- X7 gate table: 50 public gates + __cudaLaunchKernel ---- */
static const char *g_gates[] = {
    /* launch (4) */
    "cudaLaunchKernel", "cudaLaunchKernelExC",
    "cudaLaunchCooperativeKernel", "cudaLaunchHostFunc",
    /* library / symbol (5) */
    "cudaLibraryLoadData", "cudaLibraryGetKernel", "cudaLibraryUnload",
    "cudaGetSymbolAddress", "cudaMemcpyToSymbol",
    /* function attributes / occupancy (5 → 1): 4 PROMOTED to real impls
     * in SA-0162 (func/attribute family — the flash-attention unblock;
     * cudaFuncGetAttributes / cudaFuncSetAttribute /
     * cudaOccupancyMaxActiveBlocksPerMultiprocessor{,WithFlags} moved to
     * compat_funcattr.c and no longer return 801; the zero-arg gate call
     * below cannot safely invoke them — their func parameter is a registry
     * key). SA-0159 iter-2 precedent: promoted symbols leave this table
     * with a comment (cap_info / entry_point above). cudaKernelSetAttribute-
     * ForDevice STAYS a gate (library family boundary — SA-0163+). */
    "cudaKernelSetAttributeForDevice",
    /* driver entry point — PROMOTED to real impl iter-2 (X9 below) */
    /* graph (11) */
    "cudaGraphAddNode", "cudaGraphConditionalHandleCreate", "cudaGraphDestroy",
    "cudaGraphExecDestroy", "cudaGraphGetNodes",
    "cudaGraphInstantiateWithFlags", "cudaGraphLaunch",
    "cudaGraphNodeGetDependencies", "cudaGraphRetainUserObject",
    "cudaUserObjectCreate", "cudaUserObjectRelease",
    /* stream capture (6; GetCaptureInfo promoted to real impl iter-2) */
    "cudaStreamAddCallback", "cudaStreamBeginCapture",
    "cudaStreamBeginCaptureToGraph", "cudaStreamEndCapture",
    "cudaStreamUpdateCaptureDependencies",
    "cudaThreadExchangeStreamCaptureMode",
    /* memory pool / async allocation (9) */
    "cudaMallocAsync", "cudaFreeAsync", "cudaMemPoolGetAttribute",
    "cudaMemPoolSetAttribute", "cudaMemPoolSetAccess", "cudaMemPoolTrimTo",
    "cudaDeviceGetDefaultMemPool", "cudaDeviceGetGraphMemAttribute",
    "cudaDeviceSetGraphMemAttribute",
    /* IPC (5) */
    "cudaIpcGetMemHandle", "cudaIpcOpenMemHandle", "cudaIpcCloseMemHandle",
    "cudaIpcGetEventHandle", "cudaIpcOpenEventHandle",
    /* peer (2) */
    "cudaDeviceEnablePeerAccess", "cudaMemcpyPeerAsync",
    /* pitched async copy (1) */
    "cudaMemcpy2DAsync",
    /* internal launch gate (1) */
    "__cudaLaunchKernel",
};

int main(int argc, char **argv)
{
    /* Unbuffered stdout: a segfault must not eat the axis log (iter-2 lost
     * a whole run to buffering — crash forensics). */
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 2) {
        fprintf(stderr, "usage: %s <path-to-libocrt_compat.so>\n", argv[0]);
        return 2;
    }
    C.h = dlopen(argv[1], RTLD_LAZY | RTLD_LOCAL);
    if (C.h == NULL) {
        fprintf(stderr, "x159 probe: dlopen(%s): %s\n", argv[1], dlerror());
        return 2;
    }
    C.pga            = (fn_pga)load_sym("cudaPointerGetAttributes");
    C.profiler_start = (fn_prof)load_sym("cudaProfilerStart");
    C.profiler_stop  = (fn_prof)load_sym("cudaProfilerStop");
    C.pci_bus_id     = (fn_pci)load_sym("cudaDeviceGetPCIBusId");
    C.get_kernel     = (fn_getkernel)load_sym("__cudaGetKernel");
    C.push_cfg       = (fn_push)load_sym("__cudaPushCallConfiguration");
    C.pop_cfg        = (fn_pop)load_sym("__cudaPopCallConfiguration");
    C.reg_fatbin     = (fn_regfb)load_sym("__cudaRegisterFatBinary");
    C.reg_fatbin_end = (fn_regfb_end)load_sym("__cudaRegisterFatBinaryEnd");
    C.reg_function   = (fn_regfn)load_sym("__cudaRegisterFunction");
    C.reg_var        = (fn_regvar)load_sym("__cudaRegisterVar");
    C.unreg_fatbin   = (fn_unregfb)load_sym("__cudaUnregisterFatBinary");
    C.get_last_error = (fn_get_last_error)load_sym("cudaGetLastError");
    C.init_module    = (fn_initmod)load_sym("__cudaInitModule");
    C.cap_info       = (fn_capinfo)load_sym("cudaStreamGetCaptureInfo");
    C.entry_point    = (fn_entrypoint)load_sym("cudaGetDriverEntryPointByVersion");
    if (!C.pga || !C.profiler_start || !C.profiler_stop || !C.pci_bus_id ||
        !C.get_kernel || !C.push_cfg || !C.pop_cfg || !C.reg_fatbin ||
        !C.reg_fatbin_end || !C.reg_function || !C.reg_var ||
        !C.unreg_fatbin || !C.get_last_error || !C.init_module ||
        !C.cap_info || !C.entry_point) {
        fprintf(stderr, "x159 probe: missing dlsym'd symbol(s)\n");
        return 2;
    }

    /* ================= X1: cudaPointerGetAttributes ================= */
    printf("== X1 cudaPointerGetAttributes parity ==\n");
    {
        void *dev = NULL, *pin = NULL;
        char stackbuf[256];
        void *heap = malloc(4096);
        struct { const char *name; void *ptr; } cases[6];
        int rc;

        rc = cudaMalloc(&dev, 4096);
        CHECK(rc == 0, "X1 setup cudaMalloc official=%d", rc);
        rc = cudaHostAlloc(&pin, 4096, cudaHostAllocPortable);
        CHECK(rc == 0, "X1 setup cudaHostAlloc official=%d", rc);
        cases[0].name = "device";  cases[0].ptr = dev;
        cases[1].name = "pinned";  cases[1].ptr = pin;
        cases[2].name = "heap";    cases[2].ptr = heap;
        cases[3].name = "stack";   cases[3].ptr = (void *)stackbuf;
        cases[4].name = "null";    cases[4].ptr = NULL;
        cases[5].name = "garbage"; cases[5].ptr = (void *)(uintptr_t)0x10;
        /* managed axis omitted: cudaMallocManaged fails on this WSL host
         * (design probe P1 ret=1) → unobservable; documented in the doc. */

        for (int i = 0; i < 6; i++) {
            struct cudaPointerAttributes ao;
            struct x159_attrs ac;
            char label[128];
            memset(&ao, 0xAA, sizeof(ao));
            memset(&ac, 0xAA, sizeof(ac));
            int ro = cudaPointerGetAttributes(&ao, cases[i].ptr);
            int rc2 = C.pga(&ac, cases[i].ptr);
            snprintf(label, sizeof(label), "X1 %s ret", cases[i].name);
            CHECK_EQ(label, ro, rc2);
            snprintf(label, sizeof(label), "X1 %s type", cases[i].name);
            CHECK_EQ(label, (int)ao.type, (int)ac.type);
            snprintf(label, sizeof(label), "X1 %s device", cases[i].name);
            CHECK_EQ(label, ao.device, ac.device);
            CHECK(strcmp(kind(ao.devicePointer, cases[i].ptr),
                         kind(ac.devicePointer, cases[i].ptr)) == 0 &&
                  strcmp(kind(ao.hostPointer, cases[i].ptr),
                         kind(ac.hostPointer, cases[i].ptr)) == 0,
                  "X1 %s aliases official(dev=%s,host=%s) compat(dev=%s,host=%s)",
                  cases[i].name,
                  kind(ao.devicePointer, cases[i].ptr),
                  kind(ao.hostPointer, cases[i].ptr),
                  kind(ac.devicePointer, cases[i].ptr),
                  kind(ac.hostPointer, cases[i].ptr));
            int ao_res = 1, ac_res = 1;
            long aa;
            memset(&aa, 0xAA, sizeof(aa));   /* the per-long 0xAA pattern
                                              * (memset fills BYTES — comparing
                                              * against int 0xAA was the first
                                              * draft's bug, 2026-12-18) */
            for (int k = 0; k < 8; k++) {
                if (ao.reserved[k] != aa) ao_res = 0;
                if (ac.reserved[k] != aa) ac_res = 0;
            }
            /* OUR contract: compat leaves reserved untouched (caller bytes
             * survive). The OFFICIAL does NOT: black-box dumps (2026-12-18,
             * oq24c) show it overwriting reserved[0..7] with internal
             * ASLR-dependent values (library/stack/heap pointers, per-call
             * varying) — unreproducible by design, and the field is
             * documented "Must be zero" (no consumer reads it; torch
             * doesn't). Recorded as INFO, NOT a parity FAIL: compat keeps
             * caller bytes (documented divergence on a reserved field). */
            CHECK(ac_res == 1, "X1 %s compat reserved untouched", cases[i].name);
            if (!ao_res)
                printf("  INFO X1 %s official overwrote reserved with "
                       "internal values (leak, unreproducible — documented)\n",
                       cases[i].name);
        }
        /* attributes == NULL axis + sticky parity, then drain both */
        int ro = cudaPointerGetAttributes(NULL, dev);
        int rc2 = C.pga(NULL, dev);
        CHECK_EQ("X1 attrsNULL ret", ro, rc2);
        CHECK_EQ("X1 attrsNULL sticky official", 1, (int)cudaGetLastError());
        CHECK_EQ("X1 attrsNULL sticky compat", 1, (int)C.get_last_error());

        if (dev) cudaFree(dev);
        if (pin) cudaFreeHost(pin);
        free(heap);
    }

    /* ================= X2: profiler ================= */
    printf("== X2 profiler parity ==\n");
    CHECK_EQ("X2 profilerStart", (int)cudaProfilerStart(),
             (int)C.profiler_start());
    CHECK_EQ("X2 profilerStop", (int)cudaProfilerStop(),
             (int)C.profiler_stop());

    /* ================= X3: PCIBusId ================= */
    printf("== X3 cudaDeviceGetPCIBusId parity ==\n");
    {
        char bo[64], bc[64];
        memset(bo, '?', sizeof(bo));
        memset(bc, '?', sizeof(bc));
        int ro = cudaDeviceGetPCIBusId(bo, (int)sizeof(bo), 0);
        int rc = C.pci_bus_id(bc, (int)sizeof(bc), 0);
        CHECK_EQ("X3 ret", ro, rc);
        CHECK(ro == 0 && rc == 0 && strcmp(bo, bc) == 0,
              "X3 string official='%s' compat='%s'", bo, bc);
    }

    /* ================= X4: __cudaGetKernel miss ================= */
    printf("== X4 __cudaGetKernel miss parity ==\n");
    {
        fn_getkernel ogk = (fn_getkernel)(uintptr_t)
            dlsym(RTLD_DEFAULT, "__cudaGetKernel");
        CHECK(ogk != NULL, "X4 official __cudaGetKernel dlsym");
        if (ogk != NULL) {
            void *ko = (void *)(uintptr_t)0xDEAD;
            void *kc = (void *)(uintptr_t)0xDEAD;
            int ro = ogk(&ko, (const void *)(uintptr_t)0x1234);
            int rc = C.get_kernel(&kc, (const void *)(uintptr_t)0x1234);
            CHECK_EQ("X4 miss ret", ro, rc);
            /* Observed official behavior (2026-12-18): the official
             * ECHOES the queried address into the out-param on miss —
             * compat mirrors it (iter-2). Assert, don't just record. */
            CHECK(ko == kc, "X4 miss out-param echo parity official=%p compat=%p",
                  ko, kc);
        }
    }

    /* ================= X5: push/pop call configuration ================= */
    printf("== X5 push/pop config parity ==\n");
    {
        fn_push opush = (fn_push)(uintptr_t)
            dlsym(RTLD_DEFAULT, "__cudaPushCallConfiguration");
        fn_pop  opop  = (fn_pop)(uintptr_t)
            dlsym(RTLD_DEFAULT, "__cudaPopCallConfiguration");
        CHECK(opush != NULL && opop != NULL, "X5 official push/pop dlsym");
        if (opush != NULL && opop != NULL) {
            struct x159_dim3 g, b;
            size_t sm_o, sm_c;
            void *st_o, *st_c;
            unsigned po, pc;
            int ro, rc;

            po = opush((struct x159_dim3){2, 3, 4}, (struct x159_dim3){5, 6, 7},
                       (size_t)128, (void *)(uintptr_t)0xDEF);
            pc = C.push_cfg((struct x159_dim3){2, 3, 4},
                            (struct x159_dim3){5, 6, 7}, (size_t)128,
                            (void *)(uintptr_t)0xDEF);
            CHECK_EQ("X5 push ret", (long)po, (long)pc);

            g = (struct x159_dim3){0, 0, 0}; b = g;
            sm_o = 999; sm_c = 999;
            st_o = NULL; st_c = NULL;
            ro = opop(&g, &b, &sm_o, &st_o);
            rc = C.pop_cfg(&g, &b, &sm_c, &st_c);
            CHECK_EQ("X5 pop1 ret", ro, rc);
            CHECK(g.x == 2 && g.y == 3 && g.z == 4 &&
                  b.x == 5 && b.y == 6 && b.z == 7 &&
                  sm_o == 128 && sm_c == 128 &&
                  st_o == (void *)(uintptr_t)0xDEF &&
                  st_c == st_o,
                  "X5 pop1 round-trip official(g=%u,%u,%u b=%u,%u,%u sm=%zu st=%p) "
                  "compat(sm=%zu st=%p)",
                  g.x, g.y, g.z, b.x, b.y, b.z, sm_o, st_o, sm_c, st_c);

            ro = opop(&g, &b, &sm_o, &st_o);
            rc = C.pop_cfg(&g, &b, &sm_c, &st_c);
            CHECK_EQ("X5 pop2-empty ret", ro, rc);
            CHECK_EQ("X5 pop2-empty sticky official", 52,
                     (int)cudaGetLastError());
            CHECK_EQ("X5 pop2-empty sticky compat", 52,
                     (int)C.get_last_error());
        }
    }

    /* ================= X6: registration bookkeeping (compat-only) ===== */
    printf("== X6 registration bookkeeping (compat-only) ==\n");
    {
        static int fatbin_image; /* opaque stand-in for a fatbin section */
        void *token = C.reg_fatbin(&fatbin_image);
        CHECK(token != NULL, "X6 RegisterFatBinary token non-NULL");
        void *k = (void *)(uintptr_t)0xBEEF;
        int rc = C.get_kernel(&k, (const void *)(uintptr_t)fake_stub);
        CHECK_EQ("X6 GetKernel before register (miss)", 98, rc);
        CHECK(k == (void *)(uintptr_t)fake_stub,
              "X6 GetKernel miss echoes input (official parity, X4)");
        if (token != NULL) {
            C.reg_function(token, (const void *)(uintptr_t)fake_stub,
                           (char *)"devfn", (const char *)"stubname", -1,
                           NULL, NULL, NULL, NULL, NULL);
            C.reg_var(token, (char *)"hostvar", (char *)"devaddr",
                      (const char *)"varname", 1, (size_t)64, 0, 1);
            C.reg_fatbin_end(token);
            k = (void *)(uintptr_t)0xBEEF;
            rc = C.get_kernel(&k, (const void *)(uintptr_t)fake_stub);
            CHECK_EQ("X6 GetKernel after register (hit)", 0, rc);
            CHECK(k != NULL, "X6 GetKernel hit token non-NULL");
            C.unreg_fatbin(token);
            k = (void *)(uintptr_t)0xBEEF;
            rc = C.get_kernel(&k, (const void *)(uintptr_t)fake_stub);
            CHECK_EQ("X6 GetKernel after unregister (miss)", 98, rc);
            CHECK(k == (void *)(uintptr_t)fake_stub,
                  "X6 GetKernel miss-after-unregister echoes input");
            /* double unregister = robustness (no crash) */
            C.unreg_fatbin(token);
            CHECK(1, "X6 double UnregisterFatBinary no crash");
        }
        /* bookkeeping must not pollute sticky */
        CHECK_EQ("X6 sticky clean after bookkeeping", 0,
                 (int)C.get_last_error());
    }

    /* ================= X7: gate contract ================= */
    printf("== X7 gate contract (%zu gates) ==\n", sizeof(g_gates)/sizeof(g_gates[0]));
    {
        size_t i;
        int bad_sym = 0, bad_ret = 0;
        for (i = 0; i < sizeof(g_gates)/sizeof(g_gates[0]); i++) {
            void *p = dlsym(C.h, g_gates[i]);
            if (p == NULL) { bad_sym++; printf("  FAIL gate dlsym %s\n", g_gates[i]); nfail++; continue; }
            fn_gate0 g0 = (fn_gate0)(uintptr_t)p;
            int r = g0();
            if (r != 801) {
                bad_ret++;
                printf("  FAIL gate %s ret=%d (expected 801)\n", g_gates[i], r);
                nfail++;
            }
        }
        npass += (int)(sizeof(g_gates)/sizeof(g_gates[0])) - bad_sym - bad_ret;
        CHECK(bad_sym == 0, "X7 all gate symbols dlsym (bad=%d)", bad_sym);
        CHECK(bad_ret == 0, "X7 all gates return 801 (bad=%d)", bad_ret);
        char im = C.init_module(NULL);
        CHECK(im == 1, "X7 __cudaInitModule gate char == 1 (got %d)", (int)im);
        CHECK_EQ("X7 sticky clean after all gates", 0,
                 (int)C.get_last_error());
    }

    /* ================= X8: stream capture info (promoted) ============== */
    printf("== X8 cudaStreamGetCaptureInfo parity ==\n");
    {
        /* legacy NULL stream + an official-created stream + garbage handle.
         * This build never captures → driver answers None/empty; the
         * criterion is official-vs-compat equality of ret + all outputs. */
        cudaStream_t s = NULL;
        int rc_create = cudaStreamCreate(&s);
        CHECK(rc_create == 0, "X8 setup cudaStreamCreate official=%d", rc_create);
        void *streams[2];
        const char *snames[2] = { "legacy-NULL", "created" };
        streams[0] = NULL;
        streams[1] = s;
        /* NOTE: a garbage-handle axis was DROPPED in iter-2: the official
         * runtime SEGFAULTS on an invalid stream handle (observed 2026-12-18:
         * cudaStreamGetCaptureInfo((cudaStream_t)0x10) crashed the probe) —
         * the official contract is UB on invalid handles, so there is no
         * official behavior to compare. Compat's driver pass-through
         * validates instead (driver returns an error) — documented
         * intentional divergence on the UB axis. */
        for (int i = 0; i < 2; i++) {
            /* official types on the official side (clean compile); ABI
             * casts for the compat fn typedef */
            enum cudaStreamCaptureStatus so = (enum cudaStreamCaptureStatus)99;
            enum cudaStreamCaptureStatus sc = (enum cudaStreamCaptureStatus)98;
            unsigned long long io = 0x1111, ic = 0x2222;
            cudaGraph_t go = (cudaGraph_t)(uintptr_t)0x3333;
            cudaGraph_t gc = (cudaGraph_t)(uintptr_t)0x4444;
            const cudaGraphNode_t *do_ = (const cudaGraphNode_t *)(uintptr_t)0x5555;
            const cudaGraphNode_t *dc = (const cudaGraphNode_t *)(uintptr_t)0x6666;
            const cudaGraphEdgeData *eo = (const cudaGraphEdgeData *)(uintptr_t)0x7777;
            const cudaGraphEdgeData *ec = (const cudaGraphEdgeData *)(uintptr_t)0x8888;
            size_t no = 9999, nc = 8888;
            int ro = cudaStreamGetCaptureInfo((cudaStream_t)streams[i], &so, &io,
                                              &go, &do_, &eo, &no);
            int rc2 = C.cap_info(streams[i], (int *)&sc, &ic, (void **)&gc,
                                 (const void **)&dc, (const void **)&ec, &nc);
            char label[128];
            snprintf(label, sizeof(label), "X8 %s ret", snames[i]);
            CHECK_EQ(label, ro, rc2);
            if (ro == 0 && rc2 == 0) {
                snprintf(label, sizeof(label), "X8 %s status", snames[i]);
                CHECK_EQ(label, (int)so, (int)sc);
                /* Observed official behavior (2026-12-18): for a
                 * NON-capturing stream the official writes ONLY
                 * captureStatus_out — id/graph/deps/edgeData/numDeps are
                 * left UNTOUCHED (caller sentinels survive). The driver
                 * pass-through shows the same shape. Parity criterion =
                 * "wrote-or-not" agreement (+ values when both wrote). */
                int io_w = (io != 0x1111ULL), ic_w = (ic != 0x2222ULL);
                int go_w = (go != (cudaGraph_t)(uintptr_t)0x3333);
                int gc_w = (gc != (cudaGraph_t)(uintptr_t)0x4444);
                int do_w = (do_ != (const cudaGraphNode_t *)(uintptr_t)0x5555);
                int dc_w = (dc != (const cudaGraphNode_t *)(uintptr_t)0x6666);
                int eo_w = (eo != (const cudaGraphEdgeData *)(uintptr_t)0x7777);
                int ec_w = (ec != (const cudaGraphEdgeData *)(uintptr_t)0x8888);
                int no_w = (no != 9999), nc_w = (nc != 8888);
                CHECK(io_w == ic_w, "X8 %s id write-parity official=%d compat=%d",
                      snames[i], io_w, ic_w);
                CHECK(go_w == gc_w, "X8 %s graph write-parity official=%d compat=%d",
                      snames[i], go_w, gc_w);
                CHECK(do_w == dc_w, "X8 %s deps write-parity official=%d compat=%d",
                      snames[i], do_w, dc_w);
                CHECK(eo_w == ec_w, "X8 %s edgeData write-parity official=%d compat=%d",
                      snames[i], eo_w, ec_w);
                CHECK(no_w == nc_w, "X8 %s numDeps write-parity official=%d compat=%d",
                      snames[i], no_w, nc_w);
                if (io_w && ic_w) CHECK(io == ic, "X8 %s id value", snames[i]);
                if (go_w && gc_w) CHECK(go == gc, "X8 %s graph value", snames[i]);
                if (do_w && dc_w) CHECK(do_ == dc, "X8 %s deps value", snames[i]);
                if (eo_w && ec_w) CHECK(eo == ec, "X8 %s edgeData value", snames[i]);
                if (no_w && nc_w) CHECK_EQ("X8 numDeps value", (long)no, (long)nc);
            }
        }
        if (s) cudaStreamDestroy(s);
    }

    /* ================= X9: driver entry point (promoted) =============== */
    printf("== X9 cudaGetDriverEntryPointByVersion parity ==\n");
    {
        struct { const char *name; const char *sym; unsigned ver; } cases[] = {
            { "known-v13000",   "cuMemAllocAsync",      13000u },
            { "known-v10000",   "cuMemAllocAsync",      10000u },
            { "known-vfuture",  "cuMemAllocAsync",      999999u },
            { "unknown",        "cuNoSuchSymbol12345",  13000u },
        };
        for (unsigned i = 0; i < sizeof(cases)/sizeof(cases[0]); i++) {
            void *fo = (void *)(uintptr_t)0xDEAD, *fc = (void *)(uintptr_t)0xDEAD;
            enum cudaDriverEntryPointQueryResult so =
                (enum cudaDriverEntryPointQueryResult)99;
            enum cudaDriverEntryPointQueryResult sc =
                (enum cudaDriverEntryPointQueryResult)98;
            int ro = cudaGetDriverEntryPointByVersion(cases[i].sym, &fo,
                                                      cases[i].ver, 0ull, &so);
            int rc2 = C.entry_point(cases[i].sym, &fc, cases[i].ver, 0ull,
                                    (int *)&sc);
            char label[128];
            snprintf(label, sizeof(label), "X9 %s ret", cases[i].name);
            CHECK_EQ(label, ro, rc2);
            /* Write-parity comparison (X8 lesson): on error returns the
             * official leaves status/fn UNTOUCHED (observed 2026-12-18,
             * vfuture axis) — compare wrote-or-not, then values. */
            int so_w = (so != (enum cudaDriverEntryPointQueryResult)99);
            int sc_w = (sc != (enum cudaDriverEntryPointQueryResult)98);
            CHECK(so_w == sc_w, "X9 %s status write-parity official=%d compat=%d",
                  cases[i].name, so_w, sc_w);
            if (so_w && sc_w) {
                snprintf(label, sizeof(label), "X9 %s status value", cases[i].name);
                CHECK_EQ(label, (int)so, (int)sc);
            }
            int fo_w = (fo != (void *)(uintptr_t)0xDEAD);
            int fc_w = (fc != (void *)(uintptr_t)0xDEAD);
            CHECK(fo_w == fc_w, "X9 %s fn write-parity official=%d compat=%d",
                  cases[i].name, fo_w, fc_w);
            if (fo_w && fc_w) {
                CHECK(fo == fc, "X9 %s fn value official=%p compat=%p",
                      cases[i].name, fo, fc);
            }
        }
    }

    printf("x159 probe: %d PASS / %d FAIL\n", npass, nfail);
    return nfail == 0 ? 0 : 1;
}
