/*
 * ocrt_driver.c — driver loader: dlopen("libcuda.so.1") + dlsym table.
 *
 * This is the *only* place in the foundation that touches the dynamic
 * loader. Everything above this layer sees plain function pointers and
 * never learns whether the driver came from dlopen or elsewhere.
 *
 * Clean-room: only publicly documented driver entry points are resolved
 * (AGENTS.md §1: the driver API is the sole NVIDIA dependency).
 */
#include "ocrt_driver.h"

#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

/* Candidate driver locations, tried in order when so_path is NULL.
 * "libcuda.so.1" first: on a healthy system ld.so finds it via the normal
 * search path (WSL: /usr/lib/wsl/lib is in ldconfig). The absolute
 * fallbacks cover containers / unusual layouts. */
static const char *const kCandidatePaths[] = {
    "libcuda.so.1",
    "/usr/lib/wsl/lib/libcuda.so.1",
    "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
    "/usr/lib64/libcuda.so.1",
};

#define kMaxCandidates (sizeof(kCandidatePaths) / sizeof(kCandidatePaths[0]))

/* Resolve one symbol; on failure record its name and return -1. */
static int resolve_one(void *handle, const char *name, void **out,
                       const char **missing)
{
    void *p = dlsym(handle, name);
    if (p == NULL) {
        *missing = name;
        return -1;
    }
    *out = p;
    return 0;
}

static int resolve_table(void *handle, ocrt_driver_api *api,
                         const char **missing)
{
    if (resolve_one(handle, "cuInit", (void **)&api->cuInit, missing)) return -1;
    if (resolve_one(handle, "cuDriverGetVersion", (void **)&api->cuDriverGetVersion, missing)) return -1;
    if (resolve_one(handle, "cuDeviceGetCount", (void **)&api->cuDeviceGetCount, missing)) return -1;
    if (resolve_one(handle, "cuDeviceGetName", (void **)&api->cuDeviceGetName, missing)) return -1;
    if (resolve_one(handle, "cuDeviceGet", (void **)&api->cuDeviceGet, missing)) return -1;
    if (resolve_one(handle, "cuDeviceTotalMem_v2", (void **)&api->cuDeviceTotalMem_v2, missing)) return -1;
    if (resolve_one(handle, "cuDevicePrimaryCtxRetain", (void **)&api->cuDevicePrimaryCtxRetain, missing)) return -1;
    /* CUDA 12+: the base name maps to _v2 (public cuda.h alias); bind the
     * versioned symbol explicitly so we are immune to base-name changes. */
    if (resolve_one(handle, "cuDevicePrimaryCtxRelease_v2", (void **)&api->cuDevicePrimaryCtxRelease, missing)) return -1;
    if (resolve_one(handle, "cuCtxSetCurrent", (void **)&api->cuCtxSetCurrent, missing)) return -1;
    if (resolve_one(handle, "cuMemAlloc_v2", (void **)&api->cuMemAlloc_v2, missing)) return -1;
    if (resolve_one(handle, "cuMemFree_v2", (void **)&api->cuMemFree_v2, missing)) return -1;
    if (resolve_one(handle, "cuMemcpyHtoD_v2", (void **)&api->cuMemcpyHtoD_v2, missing)) return -1;
    if (resolve_one(handle, "cuMemcpyDtoH_v2", (void **)&api->cuMemcpyDtoH_v2, missing)) return -1;
    if (resolve_one(handle, "cuMemcpyDtoD_v2", (void **)&api->cuMemcpyDtoD_v2, missing)) return -1;
    if (resolve_one(handle, "cuMemsetD8_v2", (void **)&api->cuMemsetD8_v2, missing)) return -1;
    if (resolve_one(handle, "cuMemGetInfo_v2", (void **)&api->cuMemGetInfo_v2, missing)) return -1;
    if (resolve_one(handle, "cuGetErrorString", (void **)&api->cuGetErrorString, missing)) return -1;
    /* SA-0155: streams / events / stream-ordered memory.
     * Version-name discipline (pitfall ⑥): bind the symbol cuda.h itself
     * resolves to — verified against `nm -D libcuda.so.1` on CUDA 13:
     *   cuStreamCreate / cuStreamQuery / cuStreamSynchronize : base names
     *     are current (no _v2 exported);
     *   cuStreamDestroy / cuEventDestroy / cuEventElapsedTime
     *     : base name is an alias/deprecated-signature → bind _v2;
     *   cuEventCreate / cuEventRecord / cuEventSynchronize / cuEventQuery
     *     : base names are current;
     *   cuMemsetD8Async : no _v2 variant exists. */
    if (resolve_one(handle, "cuStreamCreate", (void **)&api->cuStreamCreate, missing)) return -1;
    if (resolve_one(handle, "cuStreamDestroy_v2", (void **)&api->cuStreamDestroy_v2, missing)) return -1;
    if (resolve_one(handle, "cuStreamSynchronize", (void **)&api->cuStreamSynchronize, missing)) return -1;
    if (resolve_one(handle, "cuStreamQuery", (void **)&api->cuStreamQuery, missing)) return -1;
    if (resolve_one(handle, "cuEventCreate", (void **)&api->cuEventCreate, missing)) return -1;
    if (resolve_one(handle, "cuEventRecord", (void **)&api->cuEventRecord, missing)) return -1;
    if (resolve_one(handle, "cuEventDestroy_v2", (void **)&api->cuEventDestroy_v2, missing)) return -1;
    if (resolve_one(handle, "cuEventSynchronize", (void **)&api->cuEventSynchronize, missing)) return -1;
    if (resolve_one(handle, "cuEventQuery", (void **)&api->cuEventQuery, missing)) return -1;
    if (resolve_one(handle, "cuEventElapsedTime_v2", (void **)&api->cuEventElapsedTime_v2, missing)) return -1;
    if (resolve_one(handle, "cuMemcpyHtoDAsync_v2", (void **)&api->cuMemcpyHtoDAsync_v2, missing)) return -1;
    if (resolve_one(handle, "cuMemcpyDtoHAsync_v2", (void **)&api->cuMemcpyDtoHAsync_v2, missing)) return -1;
    if (resolve_one(handle, "cuMemcpyDtoDAsync_v2", (void **)&api->cuMemcpyDtoDAsync_v2, missing)) return -1;
    if (resolve_one(handle, "cuMemsetD8Async", (void **)&api->cuMemsetD8Async, missing)) return -1;
    /* SA-0156: modules / launch / stream-wait. nm -D verified (CUDA 13):
     * all six bind by base name — no _v2 exports exist for any of them
     * (cuModuleGetFunction included, against the initial guess of a _v2);
     * cuLaunchKernel / cuStreamWaitEvent additionally export _ptsz
     * variants which stay unbound (per-thread-default-stream out of
     * scope — streams-events doc OQ-13). */
    if (resolve_one(handle, "cuModuleLoad", (void **)&api->cuModuleLoad, missing)) return -1;
    if (resolve_one(handle, "cuModuleLoadData", (void **)&api->cuModuleLoadData, missing)) return -1;
    if (resolve_one(handle, "cuModuleUnload", (void **)&api->cuModuleUnload, missing)) return -1;
    if (resolve_one(handle, "cuModuleGetFunction", (void **)&api->cuModuleGetFunction, missing)) return -1;
    if (resolve_one(handle, "cuLaunchKernel", (void **)&api->cuLaunchKernel, missing)) return -1;
    if (resolve_one(handle, "cuStreamWaitEvent", (void **)&api->cuStreamWaitEvent, missing)) return -1;
    /* SA-0157: pointer introspection for cudaMemcpyDefault inference.
     * nm -D verified (CUDA 13): base name only, no _v2 export. */
    if (resolve_one(handle, "cuPointerGetAttribute", (void **)&api->cuPointerGetAttribute, missing)) return -1;
    /* SA-0158: device / context / priority / host-memory services.
     * Version-name discipline (pitfall ⑥), nm -D + cuda.h double-checked
     * 2026-12-18 — see the typedef notes in ocrt_driver.h:
     *   cuMemHostRegister / cuDeviceGetUuid: public cuda.h aliases point
     *     at _v2 → bind _v2 explicitly;
     *   cuCtxGetDevice / cuCtxSynchronize: _v2 exports exist but are
     *     DIFFERENT explicit-ctx functions, not renamed signatures —
     *     cudaGetDevice/cudaDeviceSynchronize correspond to the BASE
     *     names (cuda.h doc comments) → bind base;
     *   all others: base name is current. */
    if (resolve_one(handle, "cuCtxGetCurrent", (void **)&api->cuCtxGetCurrent, missing)) return -1;
    if (resolve_one(handle, "cuCtxGetDevice", (void **)&api->cuCtxGetDevice, missing)) return -1;
    if (resolve_one(handle, "cuCtxSynchronize", (void **)&api->cuCtxSynchronize, missing)) return -1;
    if (resolve_one(handle, "cuStreamCreateWithPriority", (void **)&api->cuStreamCreateWithPriority, missing)) return -1;
    if (resolve_one(handle, "cuStreamGetPriority", (void **)&api->cuStreamGetPriority, missing)) return -1;
    if (resolve_one(handle, "cuCtxGetStreamPriorityRange", (void **)&api->cuCtxGetStreamPriorityRange, missing)) return -1;
    if (resolve_one(handle, "cuDeviceGetAttribute", (void **)&api->cuDeviceGetAttribute, missing)) return -1;
    if (resolve_one(handle, "cuMemHostAlloc", (void **)&api->cuMemHostAlloc, missing)) return -1;
    if (resolve_one(handle, "cuMemFreeHost", (void **)&api->cuMemFreeHost, missing)) return -1;
    if (resolve_one(handle, "cuMemHostRegister_v2", (void **)&api->cuMemHostRegister, missing)) return -1;
    if (resolve_one(handle, "cuMemHostUnregister", (void **)&api->cuMemHostUnregister, missing)) return -1;
    if (resolve_one(handle, "cuEventRecordWithFlags", (void **)&api->cuEventRecordWithFlags, missing)) return -1;
    if (resolve_one(handle, "cuDeviceGetUuid_v2", (void **)&api->cuDeviceGetUuid, missing)) return -1;
    if (resolve_one(handle, "cuDeviceGetLuid", (void **)&api->cuDeviceGetLuid, missing)) return -1;
    if (resolve_one(handle, "cuDeviceCanAccessPeer", (void **)&api->cuDeviceCanAccessPeer, missing)) return -1;
    /* SA-0159: capture-info + driver entry point (nm -D + cuda.h
     * double-checked 2026-12-18 — see ocrt_driver.h typedef notes):
     *   cuStreamGetCaptureInfo_v3 — the _v3 export matches the runtime's
     *     7-output signature (base/_v2 have fewer outputs);
     *   cuGetProcAddress — base name = the current 5-arg API (_v2 is the
     *     older 4-arg lineage; both exported, base is current). */
    if (resolve_one(handle, "cuStreamGetCaptureInfo_v3", (void **)&api->cuStreamGetCaptureInfo_v3, missing)) return -1;
    /* cuGetProcAddress: bind the _v2 symbol — the BASE name is the older
     * 4-arg lineage (symbol, pfn, version, flags; no status out-param —
     * cuda.h:25830 inside the __CUDA_API_VERSION_INTERNAL region), while
     * _v2 is the current 5-arg form with status (cuda.h:25833 wrapper
     * passes symbolStatus through). nm -D shows both exported (2026-12-18).
     * Binding the base name left driverStatus untouched — caught by the
     * x159 probe X9 (pitfall-⑥ version-lineage discipline, fifth apply). */
    if (resolve_one(handle, "cuGetProcAddress_v2", (void **)&api->cuGetProcAddress, missing)) return -1;
    /* SA-0162: func attribute + occupancy (nm -D + cuda.h double-checked
     * 2026-12-18 — sa0162_forensic_funcattr.sh F1: all four bind by base
     * name; no _v2 exports exist for any of them). */
    if (resolve_one(handle, "cuFuncGetAttribute", (void **)&api->cuFuncGetAttribute, missing)) return -1;
    if (resolve_one(handle, "cuFuncSetAttribute", (void **)&api->cuFuncSetAttribute, missing)) return -1;
    if (resolve_one(handle, "cuOccupancyMaxActiveBlocksPerMultiprocessor", (void **)&api->cuOccupancyMaxActiveBlocksPerMultiprocessor, missing)) return -1;
    if (resolve_one(handle, "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags", (void **)&api->cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags, missing)) return -1;
    return 0;
}

int ocrt_driver_load(ocrt_driver_api *api, const char *so_path,
                     char *err_buf, size_t err_buf_len)
{
    const char *paths[1 + kMaxCandidates];
    size_t n_paths = 0;
    const char *missing = NULL;
    char last_err[256];

    last_err[0] = '\0';
    if (api == NULL || err_buf == NULL || err_buf_len == 0) {
        snprintf(err_buf, err_buf_len, "ocrt_driver_load: bad arguments");
        return -1;
    }
    if (so_path != NULL) {
        paths[n_paths++] = so_path;
    }
    for (size_t i = 0; i < kMaxCandidates; i++) {
        paths[n_paths++] = kCandidatePaths[i];
    }

    for (size_t i = 0; i < n_paths; i++) {
        void *handle = dlopen(paths[i], RTLD_LAZY | RTLD_LOCAL);
        if (handle == NULL) {
            const char *e = dlerror();
            snprintf(last_err, sizeof(last_err), "dlopen(%s) failed: %s",
                     paths[i], e != NULL ? e : "unknown");
            continue;
        }
        missing = NULL;
        if (resolve_table(handle, api, &missing) == 0) {
            return 0; /* success */
        }
        snprintf(last_err, sizeof(last_err),
                 "dlopen(%s) ok but symbol missing: %s", paths[i],
                 missing != NULL ? missing : "?");
        dlclose(handle);
    }

    snprintf(err_buf, err_buf_len, "ocrt: cannot load NVIDIA driver — %s",
             last_err[0] != '\0' ? last_err : "no candidate path tried");
    return -1;
}
