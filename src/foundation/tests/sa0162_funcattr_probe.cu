/*
 * sa0162_funcattr_probe.cu — SA-0162 differential probe for the promoted
 * func/attribute family (cudaFuncSetAttribute / cudaFuncGetAttributes /
 * cudaOccupancyMaxActiveBlocksPerMultiprocessor{,WithFlags}).
 *
 * ⚠ TEST-ONLY OBSERVER — NOT part of the foundation.
 *   Same binary runs on BOTH sides (differential, SA-0160 stage-3 pattern):
 *     official = no preload (links the system cudart via rpath)
 *     compat   = LD_PRELOAD=$BUILD/libocrt_compat.so (soname dedup)
 *   The D section dlopens libcuda.so.1 directly (TEST-ONLY exception, same
 *   as SA-0160 E2) to observe the DRIVER-level per-attribute values that
 *   the official runtime's cudaFuncGetAttributes assembles from.
 *
 * Axes (all compared official-vs-compat by log diff; every value must be
 * deterministic — no pointers/addresses in the output):
 *   D   driver-level per-attribute dump (attrs 0..15 × both kernels,
 *       read-only) + driver occupancy sanity — the assembly key for
 *       cudaFuncGetAttributes field mapping
 *   P0  cudaFuncGetAttributes(fa_fill): full struct dump with the whole
 *       struct pre-filled 0xAA → observes WHICH fields the official writes
 *       and what happens to reserved[16] (caller bytes vs zeroed vs
 *       internal values — the cudaPointerAttributes.reserved precedent)
 *   P0b cudaFuncGetAttributes(fa_smem64) baseline (maxDynamicSharedSize
 *       before any opt-in raise)
 *   P1  THE FLASH SHAPE, data-verified: SetAttribute(fa_smem64, 8, 65536)
 *       → ret; GetAttributes reflects it; launch <<<128,128,65536>>>;
 *       sync; lastError; out[] data check (expected 3*(k%128));
 *       repeat-set idempotence; per-function isolation (fa_fill keeps 48KB)
 *   P2  SetAttribute edge matrix: read-only attr(0) / negative value /
 *       over-optin value / carveout(9,100) / unknown attr(999) /
 *       cluster attr(10,1) — ret + sticky (cudaGetLastError) after each
 *   P5  occupancy: (fa_fill,128,0) / WithFlags flags=0 / flags=1 /
 *       (fa_smem64,128,65536 post-raise) / blockSize=0 / garbage flags
 *   P7  launch sanity AFTER everything (registry-hash regression on the
 *       compat side): fa_fill launch + data check
 *   P3  garbage/unregistered func pointer (LAST — markers around it: the
 *       official contract for a nonexistent function is documented as an
 *       error return (InvalidDeviceFunction/InvalidValue), but if the
 *       official crashes here the axis is dropped per the iter-2 X8
 *       precedent — UB axes have no official behavior to compare)
 *
 * Usage: sa0162_funcattr_probe [fatbin-path]   (D section needs the path)
 * Exit 0 always — the log IS the evidence (diff decides).
 */
#include <cuda_runtime.h>

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* kernels (sa0162_funcattr_kernels.cu) */
extern "C" __global__ void fa_fill(float *out, int n, float val);
extern "C" __global__ void fa_smem64(int n, float *out);

#define CHECK(cond, ...) do { if (!(cond)) { printf("  FAIL: "); \
    printf(__VA_ARGS__); printf("\n"); nfail++; } } while (0)

static int nfail = 0;

/* plain host function — the "exists as an address but never registered"
 * func pointer for the P3 axis */
static void fake_stub(void) { }

static void dump_attrs(const char *tag, const struct cudaFuncAttributes *a)
{
    printf("%s sharedSizeBytes=%zu constSizeBytes=%zu localSizeBytes=%zu "
           "maxThreadsPerBlock=%d numRegs=%d ptxVersion=%d binaryVersion=%d "
           "cacheModeCA=%d maxDynamicSharedSizeBytes=%d "
           "preferredShmemCarveout=%d clusterDimMustBeSet=%d "
           "requiredClusterWidth=%d requiredClusterHeight=%d "
           "requiredClusterDepth=%d clusterSchedulingPolicyPreference=%d "
           "nonPortableClusterSizeAllowed=%d\n",
           tag,
           a->sharedSizeBytes, a->constSizeBytes, a->localSizeBytes,
           a->maxThreadsPerBlock, a->numRegs, a->ptxVersion,
           a->binaryVersion, a->cacheModeCA, a->maxDynamicSharedSizeBytes,
           a->preferredShmemCarveout, a->clusterDimMustBeSet,
           a->requiredClusterWidth, a->requiredClusterHeight,
           a->requiredClusterDepth, a->clusterSchedulingPolicyPreference,
           a->nonPortableClusterSizeAllowed);
    printf("%s reserved=", tag);
    for (int k = 0; k < 16; k++) printf(" %08x", (unsigned)a->reserved[k]);
    printf("\n");
}

/* ---- D section: driver-level observation (TEST-ONLY, read-only) ------- */
typedef int cudevice;
typedef int (*fn_cuInit)(unsigned);
typedef int (*fn_cuDeviceGet)(cudevice *, int);
typedef int (*fn_cuCtxRetain)(void **, cudevice);
typedef int (*fn_cuCtxSetCurrent)(void *);
typedef int (*fn_cuModuleLoadData)(void **, const void *);
typedef int (*fn_cuModuleGetFunction)(void **, void *, const char *);
typedef int (*fn_cuFuncGetAttribute)(int *, int, void *);
typedef int (*fn_cuOcc)(int *, void *, int, size_t);
typedef int (*fn_cuOccFlags)(int *, void *, int, size_t, unsigned);

static void section_D(const char *fatbin_path)
{
    void *h;
    fn_cuInit f_init;
    fn_cuDeviceGet f_devget;
    fn_cuCtxRetain f_retain;
    fn_cuCtxSetCurrent f_setcur;
    fn_cuModuleLoadData f_load;
    fn_cuModuleGetFunction f_getfn;
    fn_cuFuncGetAttribute f_getattr;
    fn_cuOcc f_occ;
    fn_cuOccFlags f_occfl;
    void *ctx = NULL, *mod = NULL, *fn_fill = NULL, *fn_smem = NULL;
    cudevice dev = 0;
    FILE *fp;
    long sz;
    unsigned char *img;
    int r;

    printf("== D driver-level per-attribute dump (TEST-ONLY) ==\n");
    h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (h == NULL) { printf("D SKIP dlopen: %s\n", dlerror()); return; }
    f_init    = (fn_cuInit)dlsym(h, "cuInit");
    f_devget  = (fn_cuDeviceGet)dlsym(h, "cuDeviceGet");
    f_retain  = (fn_cuCtxRetain)dlsym(h, "cuDevicePrimaryCtxRetain");
    f_setcur  = (fn_cuCtxSetCurrent)dlsym(h, "cuCtxSetCurrent");
    f_load    = (fn_cuModuleLoadData)dlsym(h, "cuModuleLoadData");
    f_getfn   = (fn_cuModuleGetFunction)dlsym(h, "cuModuleGetFunction");
    f_getattr = (fn_cuFuncGetAttribute)dlsym(h, "cuFuncGetAttribute");
    f_occ     = (fn_cuOcc)dlsym(h, "cuOccupancyMaxActiveBlocksPerMultiprocessor");
    f_occfl   = (fn_cuOccFlags)dlsym(h, "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
    if (!f_init || !f_devget || !f_retain || !f_setcur || !f_load ||
        !f_getfn || !f_getattr || !f_occ || !f_occfl) {
        printf("D SKIP missing dlsym\n"); dlclose(h); return;
    }
    r = f_init(0);            printf("D cuInit=%d\n", r);
    r = f_devget(&dev, 0);    printf("D cuDeviceGet=%d dev=%d\n", r, dev);
    r = f_retain(&ctx, dev);  printf("D ctxRetain=%d\n", r);
    r = f_setcur(ctx);        printf("D ctxSetCurrent=%d\n", r);

    fp = fopen(fatbin_path, "rb");
    if (fp == NULL) { printf("D SKIP no fatbin: %s\n", fatbin_path);
                      dlclose(h); return; }
    fseek(fp, 0, SEEK_END); sz = ftell(fp); fseek(fp, 0, SEEK_SET);
    img = (unsigned char *)malloc((size_t)sz);
    if (img == NULL || fread(img, 1, (size_t)sz, fp) != (size_t)sz) {
        printf("D SKIP fatbin read\n"); fclose(fp); dlclose(h); return;
    }
    fclose(fp);
    r = f_load(&mod, img);    printf("D moduleLoad=%d\n", r);
    free(img);
    if (r != 0 || mod == NULL) { dlclose(h); return; }
    r = f_getfn(&fn_fill, mod, "fa_fill");
    printf("D getFunction fa_fill=%d\n", r);
    r = f_getfn(&fn_smem, mod, "fa_smem64");
    printf("D getFunction fa_smem64=%d\n", r);

    for (int a = 0; a <= 15; a++) {
        int v = -12345;
        r = f_getattr(&v, a, fn_fill);
        printf("D attr[%d] fa_fill ret=%d val=%d\n", a, r, v);
    }
    for (int a = 0; a <= 15; a++) {
        int v = -12345;
        r = f_getattr(&v, a, fn_smem);
        printf("D attr[%d] fa_smem64 ret=%d val=%d\n", a, r, v);
    }
    {
        int nb = -1;
        r = f_occ(&nb, fn_fill, 128, 0);
        printf("D occ fa_fill bs128 smem0 ret=%d nb=%d\n", r, nb);
        r = f_occfl(&nb, fn_fill, 128, 0, 0);
        printf("D occfl fa_fill flags0 ret=%d nb=%d\n", r, nb);
        r = f_occ(&nb, fn_smem, 128, 65536);
        printf("D occ fa_smem64 bs128 smem65536 ret=%d nb=%d\n", r, nb);
    }
    dlclose(h);
}

int main(int argc, char **argv)
{
    /* unbuffered: a crash must not eat the axis log (iter-2 lesson) */
    setvbuf(stdout, NULL, _IONBF, 0);

    printf("SA0162 funcattr probe start\n");
    printf("sizeof(cudaFuncAttributes)=%zu\n", sizeof(struct cudaFuncAttributes));

    if (argc > 1) section_D(argv[1]);

    float *out = NULL;
    CHECK(cudaMalloc(&out, 65536 * sizeof(float)) == cudaSuccess,
          "setup cudaMalloc");
    CHECK(cudaMemset(out, 0, 65536 * sizeof(float)) == cudaSuccess,
          "setup cudaMemset");

    /* ---- P0: GetAttributes(fa_fill), struct pre-filled 0xAA ---------- */
    printf("== P0 cudaFuncGetAttributes fa_fill (pre-filled 0xAA) ==\n");
    {
        struct cudaFuncAttributes a;
        memset(&a, 0xAA, sizeof(a));
        int r = cudaFuncGetAttributes(&a, (const void *)fa_fill);
        printf("P0 ret=%d\n", r);
        dump_attrs("P0", &a);
        printf("P0 sticky=%d\n", (int)cudaGetLastError());
    }

    /* ---- P0b: GetAttributes(fa_smem64) baseline ---------------------- */
    printf("== P0b cudaFuncGetAttributes fa_smem64 (baseline) ==\n");
    {
        struct cudaFuncAttributes a;
        memset(&a, 0xAA, sizeof(a));
        int r = cudaFuncGetAttributes(&a, (const void *)fa_smem64);
        printf("P0b ret=%d\n", r);
        dump_attrs("P0b", &a);
        printf("P0b sticky=%d\n", (int)cudaGetLastError());
    }

    /* ---- P1: the flash shape — raise attr 8 to 64KB, data-verified --- */
    printf("== P1 SetAttribute(fa_smem64, 8, 65536) + 64KB launch ==\n");
    {
        int r1 = cudaFuncSetAttribute((const void *)fa_smem64,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      65536);
        int r2 = cudaFuncSetAttribute((const void *)fa_smem64,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      65536); /* idempotence */
        printf("P1 set ret1=%d ret2=%d sticky=%d\n",
               r1, r2, (int)cudaGetLastError());

        struct cudaFuncAttributes a;
        memset(&a, 0xAA, sizeof(a));
        int rg = cudaFuncGetAttributes(&a, (const void *)fa_smem64);
        printf("P1 get ret=%d maxDynamicSharedSizeBytes=%d\n",
               rg, a.maxDynamicSharedSizeBytes);
        dump_attrs("P1-after", &a);

        /* per-function isolation: fa_fill must keep the default */
        struct cudaFuncAttributes b;
        memset(&b, 0xAA, sizeof(b));
        int rg2 = cudaFuncGetAttributes(&b, (const void *)fa_fill);
        printf("P1-isolation fa_fill ret=%d maxDynamicSharedSizeBytes=%d\n",
               rg2, b.maxDynamicSharedSizeBytes);

        /* the launch that REQUIRES the raise (>48KB dynamic smem) */
        fa_smem64<<<128, 128, 65536>>>(16384, out);
        int rs = cudaDeviceSynchronize();
        int re = (int)cudaGetLastError();
        printf("P1 launch sync=%d lastError=%d\n", rs, re);
        {
            float *h = (float *)malloc(65536 * sizeof(float));
            int bad = 0;
            cudaMemcpy(h, out, 65536 * sizeof(float), cudaMemcpyDeviceToHost);
            for (int k = 0; k < 16384; k++) {
                float expect = 3.0f * (float)(k % 128);
                if (h[k] != expect) { bad++;
                    if (bad <= 3) printf("P1 data mismatch k=%d got=%f want=%f\n",
                                         k, h[k], expect); }
            }
            printf("P1 data bad=%d/16384\n", bad);
            free(h);
        }
        printf("P1 sticky=%d\n", (int)cudaGetLastError());
    }

    /* ---- P2: SetAttribute edge matrix (ret + sticky per case) -------- */
    printf("== P2 SetAttribute edge matrix ==\n");
    {
        struct { const char *name; int attr; int value; } cases[] = {
            { "readonly-attr0",   0,   1024      },
            { "neg-value",        8,   -1        },
            { "over-optin",       8,   999999999 },
            { "carveout-100",     9,   100       },
            { "unknown-attr999",  999, 1         },
            { "cluster-attr10",   10,  1         },
        };
        for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
            int r = cudaFuncSetAttribute((const void *)fa_fill,
                                         (cudaFuncAttribute)cases[i].attr,
                                         cases[i].value);
            printf("P2 %s ret=%d sticky=%d\n", cases[i].name, r,
                   (int)cudaGetLastError());
        }
        /* does the carveout hint show up in GetAttributes? */
        struct cudaFuncAttributes a;
        memset(&a, 0xAA, sizeof(a));
        int rg = cudaFuncGetAttributes(&a, (const void *)fa_fill);
        printf("P2-after-carveout get ret=%d preferredShmemCarveout=%d "
               "maxDynamicSharedSizeBytes=%d\n", rg,
               a.preferredShmemCarveout, a.maxDynamicSharedSizeBytes);
    }

    /* ---- P5: occupancy ----------------------------------------------- */
    printf("== P5 occupancy ==\n");
    {
        int nb = -1;
        int r;
        r = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb,
                (const void *)fa_fill, 128, 0);
        printf("P5 occ fa_fill bs128 smem0 ret=%d nb=%d sticky=%d\n",
               r, nb, (int)cudaGetLastError());
        r = cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&nb,
                (const void *)fa_fill, 128, 0, 0);
        printf("P5 occfl flags0 ret=%d nb=%d sticky=%d\n",
               r, nb, (int)cudaGetLastError());
        r = cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&nb,
                (const void *)fa_fill, 128, 0, 1);
        printf("P5 occfl flags1 ret=%d nb=%d sticky=%d\n",
               r, nb, (int)cudaGetLastError());
        r = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb,
                (const void *)fa_smem64, 128, 65536);
        printf("P5 occ fa_smem64 bs128 smem65536 ret=%d nb=%d sticky=%d\n",
               r, nb, (int)cudaGetLastError());
        r = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb,
                (const void *)fa_fill, 0, 0);
        printf("P5 occ bs0 ret=%d sticky=%d\n",
               r, (int)cudaGetLastError());
        r = cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&nb,
                (const void *)fa_fill, 128, 0, 0xdeadbeefu);
        printf("P5 occfl garbage-flags ret=%d nb=%d sticky=%d\n",
               r, nb, (int)cudaGetLastError());
    }

    /* ---- P7: launch sanity after everything (hash regression) -------- */
    printf("== P7 launch sanity (post-everything) ==\n");
    {
        fa_fill<<<64, 128>>>(out, 64 * 128, 2.5f);
        int rs = cudaDeviceSynchronize();
        int re = (int)cudaGetLastError();
        float *h = (float *)malloc(65536 * sizeof(float));
        int bad = 0;
        cudaMemcpy(h, out, 65536 * sizeof(float), cudaMemcpyDeviceToHost);
        for (int k = 0; k < 64 * 128; k++)
            if (h[k] != 2.5f) bad++;
        printf("P7 sync=%d lastError=%d bad=%d/%d\n",
               rs, re, bad, 64 * 128);
        free(h);
    }

    /* ---- P3: garbage/unregistered func (LAST — markers around it) ---- */
    printf("== P3 garbage func pointer (markers around; crash = UB axis) ==\n");
    printf("P3-MARK-BEGIN\n");
    {
        int r1 = cudaFuncSetAttribute((const void *)&fake_stub,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      65536);
        printf("P3 set-garbage ret=%d sticky=%d\n", r1,
               (int)cudaGetLastError());
        struct cudaFuncAttributes a;
        memset(&a, 0xAA, sizeof(a));
        int r2 = cudaFuncGetAttributes(&a, (const void *)&fake_stub);
        printf("P3 get-garbage ret=%d sticky=%d\n", r2,
               (int)cudaGetLastError());
        int nb = -1;
        int r3 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb,
                (const void *)&fake_stub, 128, 0);
        printf("P3 occ-garbage ret=%d nb=%d sticky=%d\n", r3, nb,
               (int)cudaGetLastError());
        int r4 = cudaFuncSetAttribute(NULL,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      65536);
        printf("P3 set-null ret=%d sticky=%d\n", r4,
               (int)cudaGetLastError());
        int r5 = cudaFuncGetAttributes(&a, NULL);
        printf("P3 get-null ret=%d sticky=%d\n", r5,
               (int)cudaGetLastError());
        int r6 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, NULL,
                                                               128, 0);
        printf("P3 occ-null ret=%d sticky=%d\n", r6,
               (int)cudaGetLastError());
    }
    printf("P3-MARK-END\n");

    cudaFree(out);
    printf("SA0162 funcattr probe done nfail=%d\n", nfail);
    return 0;
}
