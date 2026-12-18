/*
 * sa0160_obs_shim.c — TEST-ONLY observation shim (SA-0160 stage 2, OQ-15).
 *
 * PURPOSE (taskbook SA-0160 stage 2: kernel-launch chain path map):
 *   Interpose the nvcc registration/launch internal symbols, LOG every
 *   event (fatbin blob header, registered names, launch config, kernel
 *   args array), and FORWARD to the OFFICIAL cudart (dlopen RTLD_NOLOAD +
 *   handle-scoped dlsym — the standard preload-forwarding pattern, which
 *   resolves to the official definition because the shim is not in
 *   libcudart's own scope). The observed process then behaves EXACTLY like
 *   the official runtime — the shim is a pure observer.
 *
 *   Runs ONLY under LD_PRELOAD for TEST-ONLY observation runs (allowed:
 *   "黑盒探针 TEST-ONLY 链官方 cudart 观察"). It is NOT part of the
 *   compat/ocrt product (that code carries the zero-dl* red line; this
 *   test observer may and must use dlopen/dlsym).
 *
 * Clean-room note: interposed signatures transcribed from the PUBLIC crt
 * headers (crt/host_runtime.h, crt/device_functions.h — the same
 * transcription ocrt_compat.h carries). No official binary inspected.
 *
 * Env: OCRT_OBS_LOG=<path> — log file (default stderr). Unbuffered.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sys/uio.h>
#include <unistd.h>

/* dim3 — public vector_types.h (by-value in launch signatures) */
struct dim3 { unsigned int x, y, z; };

static FILE *g_logf;

/* ---- official function pointer types (transcribed from public crt) ---- */
typedef void       **(*fn_reg_fatbin_t)(void *);
typedef void          (*fn_reg_end_t)(void **);
typedef void          (*fn_reg_func_t)(void **, const char *, char *,
                                       const char *, int, void *, void *,
                                       void *, void *, void *);
typedef void          (*fn_reg_var_t)(void **, char *, char *, const char *,
                                      int, size_t, int, int);
typedef void          (*fn_unreg_t)(void **);
typedef int           (*fn_getkernel_t)(void **, const void *);
typedef int           (*fn_launch_t)(void *, struct dim3, struct dim3,
                                     void **, size_t, void *);
typedef unsigned      (*fn_push_t)(struct dim3, struct dim3, size_t, void *);
typedef int           (*fn_pop_t)(struct dim3 *, struct dim3 *, size_t *,
                                  void *);
typedef int           (*fn_pub_launch_t)(const void *, struct dim3,
                                         struct dim3, void **, size_t,
                                         void *);

static struct {
    void *h;
    fn_reg_fatbin_t reg_fatbin;
    fn_reg_end_t    reg_end;
    fn_reg_func_t   reg_func;
    fn_reg_var_t    reg_var;
    fn_unreg_t      unreg;
    fn_getkernel_t  get_kernel;
    fn_launch_t     launch;
    fn_push_t       push;
    fn_pop_t        pop;
    fn_pub_launch_t pub_launch;
} g_off;

/* ---- mini observation tables (TEST-ONLY; bounded, linear) -------------
 * Caps sized for the torch observation run (2026-12-18: 23718 REG-FUNC —
 * an 8192 cap overflowed and hid the fill/sum kernel names; lesson: size
 * observation tables for the target workload or report overflow). */
#define OBS_MAX 65536
static struct { const void *stub; const char *name; } g_stub2name[OBS_MAX];
static int g_n_stub2name;
static int g_stub2name_overflow;
static struct { void *token; const char *name; } g_tok2name[OBS_MAX];
static int g_n_tok2name;
static int g_tok2name_overflow;
static pthread_mutex_t g_obs_mtx = PTHREAD_MUTEX_INITIALIZER;

static const char *stub2name(const void *stub)
{
    int i;
    const char *r = NULL;
    pthread_mutex_lock(&g_obs_mtx);
    for (i = 0; i < g_n_stub2name; i++)
        if (g_stub2name[i].stub == stub) { r = g_stub2name[i].name; break; }
    pthread_mutex_unlock(&g_obs_mtx);
    return r;
}

static void tok2name_put(void *token, const char *name)
{
    pthread_mutex_lock(&g_obs_mtx);
    if (g_n_tok2name < OBS_MAX) {
        g_tok2name[g_n_tok2name].token = token;
        g_tok2name[g_n_tok2name].name = name;
        g_n_tok2name++;
    } else {
        g_tok2name_overflow = 1;
    }
    pthread_mutex_unlock(&g_obs_mtx);
}

static const char *tok2name(void *token)
{
    int i;
    const char *r = NULL;
    pthread_mutex_lock(&g_obs_mtx);
    for (i = 0; i < g_n_tok2name; i++)
        if (g_tok2name[i].token == token) { r = g_tok2name[i].name; break; }
    pthread_mutex_unlock(&g_obs_mtx);
    return r;
}

static void obs_init(void)
{
    const char *p = getenv("OCRT_OBS_LOG");
    g_logf = (p != NULL) ? fopen(p, "w") : stderr;
    if (g_logf == NULL) g_logf = stderr;
    setvbuf(g_logf, NULL, _IONBF, 0);

    g_off.h = dlopen("libcudart.so.13", RTLD_NOW | RTLD_NOLOAD);
    if (g_off.h == NULL) g_off.h = dlopen("libcudart.so.13", RTLD_NOW);
    if (g_off.h == NULL) {
        fprintf(stderr, "[obs-shim] FATAL: libcudart.so.13 not resolvable\n");
        abort();
    }
    g_off.reg_fatbin = (fn_reg_fatbin_t)dlsym(g_off.h, "__cudaRegisterFatBinary");
    g_off.reg_end    = (fn_reg_end_t)   dlsym(g_off.h, "__cudaRegisterFatBinaryEnd");
    g_off.reg_func   = (fn_reg_func_t)  dlsym(g_off.h, "__cudaRegisterFunction");
    g_off.reg_var    = (fn_reg_var_t)   dlsym(g_off.h, "__cudaRegisterVar");
    g_off.unreg      = (fn_unreg_t)     dlsym(g_off.h, "__cudaUnregisterFatBinary");
    g_off.get_kernel = (fn_getkernel_t) dlsym(g_off.h, "__cudaGetKernel");
    g_off.launch     = (fn_launch_t)    dlsym(g_off.h, "__cudaLaunchKernel");
    g_off.push       = (fn_push_t)      dlsym(g_off.h, "__cudaPushCallConfiguration");
    g_off.pop        = (fn_pop_t)       dlsym(g_off.h, "__cudaPopCallConfiguration");
    g_off.pub_launch = (fn_pub_launch_t)dlsym(g_off.h, "cudaLaunchKernel");
    if (!g_off.reg_fatbin || !g_off.reg_func || !g_off.get_kernel ||
        !g_off.launch || !g_off.push || !g_off.pop || !g_off.pub_launch) {
        fprintf(stderr, "[obs-shim] FATAL: official symbol missing\n");
        abort();
    }
    fprintf(g_logf, "[obs-shim] init OK (official cudart handle %p)\n", g_off.h);
}

#define OBS_READY() do { if (!g_off.h) { pthread_once(&g_once, obs_init); } } while (0)
static pthread_once_t g_once = PTHREAD_ONCE_INIT;

static void hexdump(const char *tag, const void *p, size_t n)
{
    const unsigned char *b = (const unsigned char *)p;
    size_t i;
    fprintf(g_logf, "%s", tag);
    for (i = 0; i < n; i++) fprintf(g_logf, "%02x", b[i]);
    fprintf(g_logf, "\n");
}

/* Safe (non-faulting) read via process_vm_readv(self) — used for peeking
 * at registration-blob targets that may or may not be mapped. */
static int safe_read(void *dst, const void *src, size_t n)
{
    struct iovec loc, rem;
    ssize_t k;
    loc.iov_base = dst; loc.iov_len = n;
    rem.iov_base = (void *)src; rem.iov_len = n;
    k = process_vm_readv(getpid(), &loc, 1, &rem, 1, 0);
    return (k == (ssize_t)n) ? 0 : -1;
}

static void safe_hexdump(const char *tag, const void *p, size_t n)
{
    unsigned char buf[256];
    size_t i;
    if (n > sizeof(buf)) n = sizeof(buf);
    if (p == NULL || safe_read(buf, p, n) != 0) {
        fprintf(g_logf, "%s(unreadable %p)\n", tag, p);
        return;
    }
    fprintf(g_logf, "%s", tag);
    for (i = 0; i < n; i++) fprintf(g_logf, "%02x", buf[i]);
    fprintf(g_logf, "\n");
}

/* ---- __fatBinC_Wrapper_t — PUBLIC fatbinary_section.h layout ----------
 * (transcribed; the registration blob's structure per the toolkit's own
 * public header):
 *   int magic;                  // FATBINC_MAGIC 0x466243B1
 *   int version;                // 1 (FATBINC_VERSION) or 2 (LINK_VERSION)
 *   const unsigned long long *data;
 *   void *filename_or_fatbins;  // v1: offline filename; v2: prelinked array
 */
#define OBS_FATBINC_MAGIC 0x466243B1
typedef struct {
    int magic;
    int version;
    const unsigned long long *data;
    void *filename_or_fatbins;
} fatbinc_wrapper;

static void log_wrapper(const void *blob)
{
    fatbinc_wrapper w;
    if (blob == NULL) return;
    if (safe_read(&w, blob, sizeof(w)) != 0) {
        fprintf(g_logf, "[obs]   wrapper=(unreadable)\n");
        return;
    }
    fprintf(g_logf, "[obs]   wrapper magic=0x%08x version=%d data=%p fn=%p\n",
            (unsigned)w.magic, w.version, (const void *)w.data,
            w.filename_or_fatbins);
    if ((unsigned)w.magic != OBS_FATBINC_MAGIC) {
        fprintf(g_logf, "[obs]   (not a FATBINC wrapper — raw image?)\n");
        return;
    }
    if (w.version == 1) {
        if (w.data != NULL)
            safe_hexdump("[obs]   data[0..63]:", (const void *)w.data, 64);
        if (w.filename_or_fatbins != NULL) {
            char fn[512];
            if (safe_read(fn, w.filename_or_fatbins, sizeof(fn) - 1) == 0) {
                fn[sizeof(fn) - 1] = 0;
                fprintf(g_logf, "[obs]   filename=%s\n", fn);
            } else {
                fprintf(g_logf, "[obs]   filename=(unreadable %p)\n",
                        w.filename_or_fatbins);
            }
        }
    } else {
        fprintf(g_logf, "[obs]   (version %d — prelinked-array layout "
                "not transcribed; boundary)\n", w.version);
    }
}

/* Dump the first `count` slots of a kernel-args array: slot address + the
 * 8 bytes it points at (arg-value peek). TEST-ONLY safety: the peek uses
 * process_vm_readv(self) — an UNMAPPED target returns an error instead of
 * faulting (slots past the declared args hold arbitrary stack residue);
 * fflush before each read so the log survives anything. */
static void dump_args(const char *tag, void **args, int count)
{
    int i;
    for (i = 0; i < count; i++) {
        uintptr_t slot = (uintptr_t)args[i];
        uint64_t val = 0;
        struct iovec loc, rem;
        ssize_t n;
        fprintf(g_logf, "%s arg[%d] slot=%p", tag, i, (void *)slot);
        fflush(g_logf);
        if (slot >= 0x10000u) {
            loc.iov_base = &val; loc.iov_len = sizeof(val);
            rem.iov_base = (void *)slot; rem.iov_len = sizeof(val);
            n = process_vm_readv(getpid(), &loc, 1, &rem, 1, 0);
            if (n == (ssize_t)sizeof(val))
                fprintf(g_logf, " val=0x%016llx\n", (unsigned long long)val);
            else
                fprintf(g_logf, " val=(unreadable n=%zd)\n", n);
        } else {
            fprintf(g_logf, " val=(null-slot)\n");
        }
        fflush(g_logf);
    }
}

/* ---- interposers (log + forward) --------------------------------------- */

void **__cudaRegisterFatBinary(void *fatCubin)
{
    void **tok;
    OBS_READY();
    tok = g_off.reg_fatbin(fatCubin);
    fprintf(g_logf, "[obs] REG-FATBIN blob=%p token=%p\n", fatCubin, (void *)tok);
    hexdump("[obs]   blob[0..127]:", fatCubin, 128);
    log_wrapper(fatCubin);
    return tok;
}

void __cudaRegisterFatBinaryEnd(void **fatCubinHandle)
{
    OBS_READY();
    fprintf(g_logf, "[obs] REG-FATBIN-END handle=%p\n", (void *)fatCubinHandle);
    g_off.reg_end(fatCubinHandle);
}

void __cudaRegisterFunction(void **fatCubinHandle, const char *hostFun,
                            char *deviceFun, const char *deviceName,
                            int thread_limit, void *tid, void *bid,
                            void *bDim, void *gDim, void *wSize)
{
    OBS_READY();
    fprintf(g_logf,
            "[obs] REG-FUNC handle=%p hostFun=%p deviceFun=%s deviceName=%s tl=%d\n",
            (void *)fatCubinHandle, (const void *)hostFun,
            deviceFun ? deviceFun : "(null)",
            deviceName ? deviceName : "(null)", thread_limit);
    pthread_mutex_lock(&g_obs_mtx);
    if (g_n_stub2name < OBS_MAX) {
        g_stub2name[g_n_stub2name].stub = hostFun;
        g_stub2name[g_n_stub2name].name = deviceName;
        g_n_stub2name++;
    } else {
        g_stub2name_overflow = 1;
    }
    pthread_mutex_unlock(&g_obs_mtx);
    g_off.reg_func(fatCubinHandle, hostFun, deviceFun, deviceName,
                   thread_limit, tid, bid, bDim, gDim, wSize);
}

void __cudaRegisterVar(void **fatCubinHandle, char *hostVar,
                       char *deviceAddress, const char *deviceName,
                       int ext, size_t size, int constant, int global)
{
    OBS_READY();
    fprintf(g_logf, "[obs] REG-VAR handle=%p hostVar=%p deviceName=%s size=%zu\n",
            (void *)fatCubinHandle, (void *)hostVar,
            deviceName ? deviceName : "(null)", size);
    g_off.reg_var(fatCubinHandle, hostVar, deviceAddress, deviceName,
                  ext, size, constant, global);
}

void __cudaUnregisterFatBinary(void **fatCubinHandle)
{
    OBS_READY();
    fprintf(g_logf, "[obs] UNREG-FATBIN handle=%p\n", (void *)fatCubinHandle);
    g_off.unreg(fatCubinHandle);
}

int __cudaGetKernel(void *kernelPtr, const void *entryFuncAddr)
{
    int rc;
    OBS_READY();
    rc = g_off.get_kernel(kernelPtr, entryFuncAddr);
    {
        const char *nm = stub2name(entryFuncAddr);
        fprintf(g_logf,
                "[obs] GET-KERNEL stub=%p name=%s ret=%d token=%p\n",
                entryFuncAddr, nm ? nm : "(unregistered)", rc,
                kernelPtr ? *(void **)kernelPtr : NULL);
        if (rc == 0 && kernelPtr != NULL && nm != NULL)
            tok2name_put(*(void **)kernelPtr, nm);
    }
    return rc;
}

unsigned __cudaPushCallConfiguration(struct dim3 gridDim, struct dim3 blockDim,
                                     size_t sharedMem, void *stream)
{
    unsigned rc;
    OBS_READY();
    rc = g_off.push(gridDim, blockDim, sharedMem, stream);
    fprintf(g_logf, "[obs] PUSH-CFG grid=(%u,%u,%u) block=(%u,%u,%u) smem=%zu stream=%p ret=%u\n",
            gridDim.x, gridDim.y, gridDim.z,
            blockDim.x, blockDim.y, blockDim.z, sharedMem, stream, rc);
    return rc;
}

int __cudaPopCallConfiguration(struct dim3 *gridDim, struct dim3 *blockDim,
                               size_t *sharedMem, void *stream)
{
    int rc;
    OBS_READY();
    rc = g_off.pop(gridDim, blockDim, sharedMem, stream);
    return rc;
}

int __cudaLaunchKernel(void *kernel, struct dim3 gridDim, struct dim3 blockDim,
                       void **args, size_t sharedMem, void *stream)
{
    int rc;
    const char *nm;
    OBS_READY();
    nm = tok2name(kernel);
    fprintf(g_logf,
            "[obs] LAUNCH-INTERNAL kernel=%p name=%s grid=(%u,%u,%u) block=(%u,%u,%u) smem=%zu stream=%p\n",
            kernel, nm ? nm : "(unknown-token)",
            gridDim.x, gridDim.y, gridDim.z,
            blockDim.x, blockDim.y, blockDim.z, sharedMem, stream);
    fflush(g_logf);
    dump_args("[obs]   ", args, 12);
    rc = g_off.launch(kernel, gridDim, blockDim, args, sharedMem, stream);
    fprintf(g_logf, "[obs] LAUNCH-INTERNAL ret=%d\n", rc);
    return rc;
}

int cudaLaunchKernel(const void *func, struct dim3 gridDim,
                     struct dim3 blockDim, void **args, size_t sharedMem,
                     void *stream)
{
    int rc;
    const char *nm;
    OBS_READY();
    nm = stub2name(func);
    fprintf(g_logf,
            "[obs] LAUNCH-PUBLIC func=%p name=%s grid=(%u,%u,%u) block=(%u,%u,%u) smem=%zu stream=%p\n",
            func, nm ? nm : "(unknown)",
            gridDim.x, gridDim.y, gridDim.z,
            blockDim.x, blockDim.y, blockDim.z, sharedMem, stream);
    fflush(g_logf);
    dump_args("[obs]   ", args, 12);
    rc = g_off.pub_launch(func, gridDim, blockDim, args, sharedMem, stream);
    fprintf(g_logf, "[obs] LAUNCH-PUBLIC ret=%d\n", rc);
    return rc;
}