/*
 * compat_internal.h — OpenCuda independent foundation: CUDA runtime
 *                     compatibility layer, INTERNAL shared core
 *                     (SA-0158 / T-foundation-compat-cudart-build).
 *
 * What is shared (and why)
 * ------------------------
 * SA-0157's compat_mem.c carried its own private copies of the error
 * mapping, the sticky slot and the lazy-init flag. SA-0158 adds more
 * families (streams/events, device, pinned, error strings) that must
 * share the SAME state:
 *   - one ocrt instance per process → the lazy ocrtInit must happen
 *     exactly once even under concurrent first calls (thread model,
 *     mem.md §2.3 item 3: mutex + atomic flag);
 *   - every family records into the SAME per-thread sticky slot and
 *     maps driver/ocrt codes through ONE table (no per-family forks);
 *   - every entry point binds the calling thread's current context
 *     (mem.md §2.3 items 1/4 — OQ-20 landing: v1 was single-threaded).
 *
 * This is the ONLY sanctioned modification to SA-0157 code: the mapping
 * table, sticky semantics and init contract moved here VERBATIM
 * (provenance comments travel with the code); compat_mem.c now calls
 * these shared functions. Behavior is unchanged for the memory family
 * (regression: the SA-0157 probe suite re-runs against the new .so).
 *
 * Clean-room note: unchanged from ocrt_compat.h — official names/
 * signatures transcribed from the public specification only.
 */
#ifndef OCRT_COMPAT_INTERNAL_H
#define OCRT_COMPAT_INTERNAL_H

#include "ocrt_compat.h"

/* Value-based driver/ocrt-code → cudaError mapping (SA-0157 table, moved
 * verbatim into the shared core; provenance tags [D]/[H] per row kept). */
cudaError_t compat_map_error(int r);

/* Thread-safe lazy init + per-thread context binding. EVERY compat entry
 * point calls this first. Semantics:
 *   - ocrtInit runs at most once per process, under a mutex, with an
 *     atomic done-flag fast path (mem.md §2.3 item 3);
 *   - on success, the CALLING thread's current context is bound via
 *     ocrtThreadEnsureCtx (lazy primary-ctx bind, axis 12c) — every
 *     thread that enters the library gets the context, not just the
 *     thread that happened to initialize (OQ-20);
 *   - failure → mapped cudaError (caller records it into sticky). */
cudaError_t compat_ensure(void);

/* Record a non-success result into the per-thread sticky slot. */
void compat_record(cudaError_t e);

/* cudaGetErrorString / cudaGetErrorName backing tables (public enum
 * names, driver_types.h enum cudaError — transcribed; differential-
 * verified against the official library code-by-code). */
const char *compat_error_string(int e);
const char *compat_error_name(int e);

#endif /* OCRT_COMPAT_INTERNAL_H */
