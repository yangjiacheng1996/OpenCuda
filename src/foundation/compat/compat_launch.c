/*
 * compat_launch.c — OpenCuda independent foundation: CUDA runtime
 *                   compatibility layer, SA-0160 (T-foundation-compat-launch)
 *                   kernel-launch policy + LOUD WALL (OQ-28) + real-launch
 *                   engine (registration materialization).
 *
 * WHAT THIS FILE IS
 * -----------------
 * The single policy point for every kernel-launch entry point the compat
 * layer exports:
 *
 *   __cudaLaunchKernel   (internal nvcc-stub path — torch's measured path)
 *   cudaLaunchKernel     (public path — C10 explicit launches + legacy stubs)
 *   cudaLaunchKernelExC  (public config form — wall only, SA-0161 scope)
 *   cudaLaunchCooperativeKernel (public — wall only, SA-0161 scope)
 *
 * WHY THE WALL IS LOUD (OQ-28; SA-0159 stage-10 forensics, pytorch-mem-e2e.md
 * §2.4): the nvcc launch-stub macro casts the launch result to (void)
 * (crt/host_runtime.h, __cudaLaunch — public header). An 801 returned on
 * that path is DISCARDED by the caller: the kernel does not run, the
 * framework does not notice, and downstream data is silently corrupt
 * (measured: torch.full((4,),7.0) → compat x0=0.0/sum=0.0 vs official
 * 7.0/28.0). Returning an error code is therefore NOT sufficient safety
 * on the stub path — the process must fail visibly. Policy (taskbook
 * SA-0160 stage 1): a launch this build cannot execute aborts the process
 * with a diagnostic; compute either really runs or fails loudly.
 *
 * REAL-LAUNCH ENGINE (stage 3) — the registration materialization chain,
 * fully mapped by SA-0160 stage-2 observation (own nvcc artifacts +
 * TEST-ONLY shim over the official runtime; see compat-launch.md):
 *
 *   [compile]  nvcc emits, per device TU:
 *                .nv_fatbin      — raw fatbin container (magic 0xBA55ED50)
 *                .nvFatBinSegment — __fatBinC_Wrapper_t array (PUBLIC
 *                                  fatbinary_section.h layout):
 *                                    {int magic=0x466243B1; int version;
 *                                     const unsigned long long *data;
 *                                     void *filename_or_fatbins;}
 *                                  v1: data → embedded container (in-binary
 *                                  mode, filename NULL) OR offline filename;
 *                                  v2: prelinked array (device-link era).
 *                stub code       — __device_stub__<mangled>: args array of
 *                                  pointers-to-declared-arg-values (observed:
 *                                  NO hidden args for plain kernels), then
 *                                  __cudaGetKernel (statically cached per
 *                                  launch site) + pop-config +
 *                                  __cudaLaunchKernel — return discarded.
 *   [load]     ELF constructor: __cudaRegisterFatBinary(&wrapper) →
 *              __cudaRegisterFunction(token, host_stub_addr, deviceName,
 *              deviceName, ...) ×N (deviceName = PLAIN name for extern "C",
 *              MANGLED name for C++ — both observed) → End → atexit Unreg.
 *   [materialize — this file]
 *              token → registry node (compat_reg.c accessors) →
 *              wrapper parse (public layout above) →
 *                v1 + data:      ocrtModuleLoadData(wrapper->data)
 *                                (public cuModuleLoadData doc: image "may be
 *                                a cubin or fatbin as output by nvcc" —
 *                                driver parses the container; SA-0160 E2
 *                                probe: DATA-OK)
 *                v1 + filename:  read the offline file → same load
 *                v2:             NOT SUPPORTED → loud wall (SA-0161
 *                                boundary; observed in libtorch_nvshmem)
 *              → ocrtGetFunction(module, device_name) → launch.
 *   [launch]   ocrtLaunchKernel(func, grid, block, smem, stream, args, NULL)
 *              — args forwarded VERBATIM (the stub array layout IS the
 *              cuLaunchKernel kernelParams layout — observed + differential).
 *
 * Failure taxonomy (deliberate, two kinds):
 *   - "cannot execute" (engine boundary / materialization failed / token or
 *     function unresolvable) → LOUD WALL (silent skip = corruption, abort
 *     = safety);
 *   - "driver refused the launch" (real launch attempted, driver error) →
 *     mapped cudaError returned + recorded into sticky (the official
 *     failure model: checked consumers see the code; stub-path consumers
 *     see it via cudaGetLastError — parity, not editorializing).
 *
 * Mode selection (env OCRT_COMPAT_LAUNCH_MODE, parsed once — see
 * compat_gate_internal.h): unset/"real" → real launch where the engine
 * covers the path, loud wall where it does not (default); "wall" → loud
 * wall on every launch entry (forensics); "legacy801" → exact SA-0159 gate
 * behavior (handled at the call sites via COMPAT_GATE; this file's entry
 * points are not reached in that mode).
 *
 * Thread safety: the materialization tables are guarded by one dedicated
 * mutex; the registry walks go through compat_reg.c's own lock (never held
 * simultaneously with g_mat_mtx — lock ordering: registry first, tables
 * second, no nesting).
 *
 * Clean-room note: official names/signatures/error semantics transcribed
 * from public headers (crt/host_runtime.h, crt/device_functions.h,
 * cuda_runtime_api.h, fatbinary_section.h) + black-box observation of our
 * OWN nvcc artifacts and the official runtime's public behavior. No
 * official userspace library referenced; driver access solely via ocrt.
 */
#include "ocrt.h"
#include "ocrt_compat.h"
#include "compat_internal.h"
#include "compat_gate_internal.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* mode (env parsed once)                                             */
/* ------------------------------------------------------------------ */

int compat160_launch_mode(void)
{
    static int mode = -1; /* benign one-shot race — see header note */

    if (mode < 0) {
        const char *e = getenv("OCRT_COMPAT_LAUNCH_MODE");
        if (e != NULL && strcmp(e, "legacy801") == 0) {
            mode = COMPAT160_MODE_LEGACY801;
        } else if (e != NULL && strcmp(e, "wall") == 0) {
            mode = COMPAT160_MODE_WALL;
        } else {
            /* unset / "real" / anything unrecognized → default REAL.
             * An unknown value must NOT silently pick the corruption-prone
             * legacy behavior; REAL degrades to the loud wall, which is
             * the safe direction. */
            mode = COMPAT160_MODE_REAL;
        }
    }
    return mode;
}

/* ------------------------------------------------------------------ */
/* LOUD WALL                                                           */
/* ------------------------------------------------------------------ */

void compat160_launch_wall(const char *sym, const char *detail)
{
    fputs("[ocrt-compat] LOUD-WALL: kernel launch REFUSED "
          "(no silent data corruption)\n", stderr);
    fprintf(stderr, "[ocrt-compat]   entry point : %s\n", sym);
    fprintf(stderr, "[ocrt-compat]   detail      : %s\n",
            detail != NULL ? detail : "(none)");
    fputs("[ocrt-compat] Why: the nvcc launch-stub macro discards the launch\n"
          "[ocrt-compat] return value ((void) cast, crt/host_runtime.h), so an\n"
          "[ocrt-compat] error return on this path would be SILENT — the kernel\n"
          "[ocrt-compat] would not run and downstream data would be corrupt.\n"
          "[ocrt-compat] Failing loudly instead (abort). Escape hatch:\n"
          "[ocrt-compat] OCRT_COMPAT_LAUNCH_MODE=legacy801 reinstates the silent\n"
          "[ocrt-compat] 801 gate (NOT recommended — OQ-28 data-corruption risk).\n",
          stderr);
    fflush(stderr);
    abort();
}

/* ------------------------------------------------------------------ */
/* fatbin wrapper (PUBLIC fatbinary_section.h layout — transcribed)   */
/* ------------------------------------------------------------------ */

#define COMPAT160_FATBINC_MAGIC         0x466243B1
#define COMPAT160_FATBINC_VERSION       1
#define COMPAT160_FATBINC_LINK_VERSION  2

typedef struct {
    int magic;
    int version;
    const unsigned long long *data;
    void *filename_or_fatbins; /* v1: offline filename; v2: prelinked array */
} compat160_fatbinc;

/* What the wrapper resolves to (one of):
 *   COMPAT160_IMG_EMBEDDED  — image = wrapper->data (in-binary container)
 *   COMPAT160_IMG_FILE      — image = contents of the offline filename
 *                             (buffer owned by the materialization table,
 *                             process-lifetime — the driver may reference
 *                             the image beyond the load call for lazily
 *                             loaded kernels; ocrt.h contract)
 *   COMPAT160_IMG_V2        — prelinked array; NOT SUPPORTED (SA-0161)
 *   COMPAT160_IMG_BAD       — not a FATBINC wrapper at all */
enum { COMPAT160_IMG_EMBEDDED = 0, COMPAT160_IMG_FILE = 1,
       COMPAT160_IMG_V2 = 2, COMPAT160_IMG_BAD = 3 };

static int compat160_wrapper_resolve(const void *blob,
                                     const void **image_out,
                                     char **filename_out)
{
    compat160_fatbinc w;

    if (blob == NULL) return COMPAT160_IMG_BAD;
    memcpy(&w, blob, sizeof(w));
    if ((unsigned)w.magic != COMPAT160_FATBINC_MAGIC)
        return COMPAT160_IMG_BAD;
    if (w.version == COMPAT160_FATBINC_LINK_VERSION)
        return COMPAT160_IMG_V2;
    if (w.version != COMPAT160_FATBINC_VERSION)
        return COMPAT160_IMG_BAD;

    if (w.filename_or_fatbins != NULL) {
        /* v1 offline mode: the wrapper carries the fatbin FILE path
         * (public header comment). Read it; the buffer is owned by the
         * caller (materialization table keeps it process-lifetime). */
        FILE *f;
        long n;
        char *buf;
        f = fopen((const char *)w.filename_or_fatbins, "rb");
        if (f == NULL) return COMPAT160_IMG_BAD;
        fseek(f, 0, SEEK_END);
        n = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (n <= 0) { fclose(f); return COMPAT160_IMG_BAD; }
        buf = (char *)malloc((size_t)n);
        if (buf == NULL) { fclose(f); return COMPAT160_IMG_BAD; }
        if (fread(buf, 1, (size_t)n, f) != (size_t)n) {
            free(buf); fclose(f); return COMPAT160_IMG_BAD;
        }
        fclose(f);
        *image_out = buf;
        if (filename_out != NULL) *filename_out =
            (char *)w.filename_or_fatbins; /* borrowed (wrapper storage) */
        return COMPAT160_IMG_FILE;
    }

    if (w.data == NULL) return COMPAT160_IMG_BAD;
    *image_out = (const void *)w.data;
    return COMPAT160_IMG_EMBEDDED;
}

/* ------------------------------------------------------------------ */
/* materialization tables (record-level module + node-level function)  */
/* ------------------------------------------------------------------ */

typedef struct mat_rec_st {
    struct mat_rec_st *next;
    const void *fatbin;      /* wrapper pointer — record key */
    ocrt_module module;      /* valid when state == 1 */
    char *file_buf;          /* offline-mode image buffer (never freed:
                              * the driver may reference the image lazily) */
    int state;               /* 0 = not present, 1 = loaded */
} mat_rec;

typedef struct mat_func_st {
    struct mat_func_st *next;
    const void *node;        /* registry function node == launch token */
    ocrt_function function;  /* valid when state == 1 */
    int state;
} mat_func;

static mat_rec *g_mat_recs;
static mat_func *g_mat_funcs;
static pthread_mutex_t g_mat_mtx = PTHREAD_MUTEX_INITIALIZER;

/* Caller holds g_mat_mtx. */
static mat_rec *mat_rec_find_locked(const void *fatbin)
{
    mat_rec *m;
    for (m = g_mat_recs; m != NULL; m = m->next)
        if (m->fatbin == fatbin) return m;
    return NULL;
}

/* Caller holds g_mat_mtx. */
static mat_func *mat_func_find_locked(const void *node)
{
    mat_func *m;
    for (m = g_mat_funcs; m != NULL; m = m->next)
        if (m->node == node) return m;
    return NULL;
}

/* Resolve + load the module for one registration record. Returns
 * OCRT_SUCCESS + *module_out, or an ocrt error code / compat sentinel
 * (negative: -1002 v2-unsupported, -1003 bad wrapper). The wrapper image
 * lifetime contract holds: embedded → wrapper .rodata (process-lifetime);
 * file → owned buffer stored in the table entry (process-lifetime). */
static int mat_load_module(const void *fatbin, ocrt_module *module_out)
{
    const void *image = NULL;
    mat_rec *m;
    int kind = compat160_wrapper_resolve(fatbin, &image, NULL);
    int r;

    *module_out = NULL;

    if (kind == COMPAT160_IMG_V2) {
        /* prelinked-array wrapper (device-link era; observed once in
         * libtorch_nvshmem) — layout not in the public header; parsing it
         * would be guesswork. Boundary → caller loud-walls. (SA-0161.) */
        return -1002;
    }
    if (kind == COMPAT160_IMG_BAD) {
        return -1003; /* not a FATBINC wrapper */
    }

    r = (int)ocrtModuleLoadData(module_out, image);
    if (r != OCRT_SUCCESS) return r;

    /* table entry (loaded; success cached — loads are expensive) */
    m = (mat_rec *)calloc(1, sizeof(*m));
    if (m == NULL) {
        ocrtModuleUnload(*module_out);
        *module_out = NULL;
        return (int)OCRT_ERROR_OUT_OF_MEMORY;
    }
    m->fatbin = fatbin;
    m->module = *module_out;
    m->file_buf = (kind == COMPAT160_IMG_FILE) ? (char *)image : NULL;
    m->state = 1;
    m->next = g_mat_recs;
    g_mat_recs = m;
    return OCRT_SUCCESS;
}

/* Resolve the launch for one registry node. Returns OCRT_SUCCESS +
 * *function_out, or an ocrt error / compat sentinel (negative). */
static int mat_resolve_function(const void *fatbin, const void *node,
                                const char *name, ocrt_function *function_out)
{
    mat_rec *mr;
    ocrt_module module;
    int r;

    *function_out = NULL;
    if (name == NULL) return OCRT_ERROR_INVALID_VALUE;

    /* fast path: function already materialized */
    pthread_mutex_lock(&g_mat_mtx);
    {
        mat_func *mf = mat_func_find_locked(node);
        if (mf != NULL && mf->state == 1) {
            ocrt_function f = mf->function;
            pthread_mutex_unlock(&g_mat_mtx);
            *function_out = f;
            return OCRT_SUCCESS;
        }
    }
    pthread_mutex_unlock(&g_mat_mtx);

    /* module for this record (load once, cached by wrapper pointer) */
    pthread_mutex_lock(&g_mat_mtx);
    mr = mat_rec_find_locked(fatbin);
    if (mr != NULL && mr->state == 1) {
        module = mr->module;
    } else {
        r = mat_load_module(fatbin, &module);
        if (r != OCRT_SUCCESS) {
            pthread_mutex_unlock(&g_mat_mtx);
            return r;
        }
    }
    pthread_mutex_unlock(&g_mat_mtx);

    /* function by registered device name (plain for extern "C", mangled
     * for C++ — both observed; driver resolves either from the container) */
    {
        ocrt_function f = NULL;
        ocrt_result gr = ocrtGetFunction(&f, module, name);
        mat_func *mf;
        if (gr != OCRT_SUCCESS) return (int)gr;
        pthread_mutex_lock(&g_mat_mtx);
        mf = mat_func_find_locked(node);
        if (mf == NULL) {
            mf = (mat_func *)calloc(1, sizeof(*mf));
            if (mf == NULL) {
                pthread_mutex_unlock(&g_mat_mtx);
                return (int)OCRT_ERROR_OUT_OF_MEMORY;
            }
            mf->node = node;
            mf->function = f;
            mf->state = 1;
            mf->next = g_mat_funcs;
            g_mat_funcs = mf;
        } else {
            mf->function = f; /* concurrent first-launch: last wins, same
                               * value in practice (same name+module) */
        }
        pthread_mutex_unlock(&g_mat_mtx);
        *function_out = f;
    }
    return OCRT_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* launch entry points                                                 */
/* ------------------------------------------------------------------ */

/* Shared real-launch core: resolve → materialize → ocrtLaunchKernel.
 * `sym` identifies the entry point for wall messages. */
static cudaError_t compat160_launch_core(const char *sym,
                                         const void *fatbin,
                                         const void *node,
                                         const char *name,
                                         struct dim3 gridDim,
                                         struct dim3 blockDim,
                                         void **args, size_t sharedMem,
                                         cudaStream_t stream)
{
    ocrt_function fn = NULL;
    ocrt_stream s = NULL;
    int borrowed = 0;
    ocrt_result r;
    int mr;

    /* engine boundary: init (driver + per-thread context) */
    mr = (int)compat_ensure();
    if (mr != 0) {
        char buf[128];
        snprintf(buf, sizeof(buf),
                 "runtime init failed before launch (cudaError %d)", mr);
        compat160_launch_wall(sym, buf);
    }

    /* materialize: module + function handle */
    {
        int r2 = mat_resolve_function(fatbin, node, name, &fn);
        if (r2 == -1002) {
            compat160_launch_wall(sym,
                "fatbin wrapper v2 (prelinked array — device-link era; "
                "SA-0161 boundary)");
        } else if (r2 == -1003) {
            compat160_launch_wall(sym,
                "registration blob is not a FATBINC wrapper (bad format)");
        } else if (r2 != OCRT_SUCCESS) {
            char buf[160];
            snprintf(buf, sizeof(buf),
                     "kernel materialization failed (kernel=%s, driver/ocrt "
                     "error %d)", name ? name : "(null)", r2);
            compat160_launch_wall(sym, buf);
        }
    }
    if (fn == NULL) {
        compat160_launch_wall(sym, "materialization produced no function");
    }

    /* stream: cudaStream_t IS the driver stream handle (OQ-9) — borrow
     * wrapper for the ocrt call (compat_stream.c pattern); NULL = legacy
     * stream, passed through. */
    if (stream != NULL) {
        r = ocrtStreamBorrow(&s, (void *)stream);
        if (r != OCRT_SUCCESS) {
            char buf[128];
            snprintf(buf, sizeof(buf),
                     "stream borrow failed (ocrt error %d)", (int)r);
            compat160_launch_wall(sym, buf);
        }
        borrowed = 1;
    }

    r = ocrtLaunchKernel(fn,
                         gridDim.x, gridDim.y, gridDim.z,
                         blockDim.x, blockDim.y, blockDim.z,
                         (unsigned int)sharedMem,
                         s, args, NULL);
    if (borrowed) ocrtStreamRelease(s);

    if (r != OCRT_SUCCESS) {
        /* driver refused the launch → the OFFICIAL failure model: mapped
         * error returned + sticky (checked consumers see the code;
         * stub-path consumers see it via cudaGetLastError). NOT a wall:
         * this is a real launch attempt that failed, not an uncovered
         * capability. */
        cudaError_t e = compat_map_error((int)r);
        compat_record(e);
        return e;
    }
    return cudaSuccess;
}

cudaError_t compat160_internal_launch(cudaKernel_t kernel,
                                      struct dim3 gridDim,
                                      struct dim3 blockDim,
                                      void **args, size_t sharedMem,
                                      cudaStream_t stream)
{
    const void *fatbin = NULL, *node = NULL;
    const char *name = NULL;

    if (compat160_launch_mode() == COMPAT160_MODE_WALL) {
        compat160_launch_wall("__cudaLaunchKernel",
                              "OCRT_COMPAT_LAUNCH_MODE=wall (forensic mode)");
    }

    /* token → registry node (SA-0160 token = function node). A miss means
     * an unresolvable/stale/forged token (e.g. the GetKernel-miss echo of
     * an unregistered address) — cannot execute → loud wall. */
    if (!compat160_reg_lookup_token(kernel, &fatbin, &name, &node)) {
        compat160_launch_wall("__cudaLaunchKernel",
                              "launch token does not resolve to a registered "
                              "kernel (stale/forged token or unregistered "
                              "entry function)");
    }
    return compat160_launch_core("__cudaLaunchKernel", fatbin, node, name,
                                 gridDim, blockDim, args, sharedMem, stream);
}

cudaError_t compat160_public_launch(const void *func,
                                    struct dim3 gridDim,
                                    struct dim3 blockDim,
                                    void **args, size_t sharedMem,
                                    cudaStream_t stream)
{
    const void *fatbin = NULL, *node = NULL;
    const char *name = NULL;

    if (compat160_launch_mode() == COMPAT160_MODE_WALL) {
        compat160_launch_wall("cudaLaunchKernel",
                              "OCRT_COMPAT_LAUNCH_MODE=wall (forensic mode)");
    }

    /* public path: func = host entry-function address (the same registry
     * key __cudaGetKernel uses — nvcc stubs and C10 pass it). */
    if (!compat160_reg_lookup_stub(func, &fatbin, &name, &node)) {
        compat160_launch_wall("cudaLaunchKernel",
                              "function not resolvable in the registration "
                              "registry (unregistered entry function)");
    }
    return compat160_launch_core("cudaLaunchKernel", fatbin, node, name,
                                 gridDim, blockDim, args, sharedMem, stream);
}

/* ------------------------------------------------------------------ */
/* SA-0162 PURE ADDITION: materialization accessor for the func/      */
/* attribute family (compat_funcattr.c). Same engine, same two-level */
/* caches, same lifetime contract as the launch path — the launch    */
/* entry points above keep calling mat_resolve_function directly;    */
/* no existing behavior changed. Returns OCRT_SUCCESS + *function_out */
/* or an ocrt error / compat sentinel (the caller maps, checked-path  */
/* model — NOT a wall: attribute/occupancy calls are value-checking  */
/* entry points, not value-discarding stub paths).                   */
/* ------------------------------------------------------------------ */

int compat160_materialize(const void *fatbin, const void *node,
                          const char *name, ocrt_function *function_out)
{
    return mat_resolve_function(fatbin, node, name, function_out);
}