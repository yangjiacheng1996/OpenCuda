/*
 * oq_elapsed_states.c — SA-0158 rework: root-cause probe for the E-E3
 * failures. TEST-ONLY observer (links official cudart).
 *
 * States measured on the OFFICIAL library (repeated to expose flakiness):
 *   A  start+end both recorded, elapsed IMMEDIATELY (no sync)
 *   B  same, after cudaStreamSynchronize(0)
 *   C  start recorded, end NEVER recorded
 *   D  neither recorded
 * Also measures the compat side for state C (unrecorded end) via dlopen,
 * to confirm compat pass-through parity.
 */
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <stdio.h>

typedef int cmp_error;
typedef void *cmp_event;
typedef cmp_error (*fn_event_create)(cmp_event *);
typedef cmp_error (*fn_event_record)(cmp_event, void *);
typedef cmp_error (*fn_event_elapsed)(float *, cmp_event, cmp_event);
typedef cmp_error (*fn_stream_sync)(void *);

int main(int argc, char **argv)
{
    fn_event_create c_create = NULL;
    fn_event_record c_record = NULL;
    fn_event_elapsed c_elapsed = NULL;
    fn_stream_sync c_sync = NULL;

    if (argc > 1) {
        void *h = dlopen(argv[1], RTLD_LAZY | RTLD_LOCAL);
        if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
        c_create = (fn_event_create)dlsym(h, "cudaEventCreate");
        c_record = (fn_event_record)dlsym(h, "cudaEventRecord");
        c_elapsed = (fn_event_elapsed)dlsym(h, "cudaEventElapsedTime");
        c_sync = (fn_stream_sync)dlsym(h, "cudaStreamSynchronize");
    }

    printf("== A: both recorded, immediate elapsed (x8, flakiness check) ==\n");
    for (int i = 0; i < 8; i++) {
        cudaEvent_t s, e;
        float ms = -1;
        cudaEventCreate(&s); cudaEventCreate(&e);
        cudaEventRecord(s, 0);
        cudaEventRecord(e, 0);
        int rc = cudaEventElapsedTime(&ms, s, e);
        printf("  A[%d] rc=%d ms=%.3f\n", i, rc, ms);
        cudaEventDestroy(s); cudaEventDestroy(e);
        cudaGetLastError();
    }

    printf("== B: both recorded, after stream sync (x4) ==\n");
    for (int i = 0; i < 4; i++) {
        cudaEvent_t s, e;
        float ms = -1;
        cudaEventCreate(&s); cudaEventCreate(&e);
        cudaEventRecord(s, 0);
        cudaEventRecord(e, 0);
        cudaStreamSynchronize(0);
        int rc = cudaEventElapsedTime(&ms, s, e);
        printf("  B[%d] rc=%d ms=%.3f\n", i, rc, ms);
        cudaEventDestroy(s); cudaEventDestroy(e);
        cudaGetLastError();
    }

    printf("== C: start recorded, end NEVER recorded (official x4) ==\n");
    for (int i = 0; i < 4; i++) {
        cudaEvent_t s, e;
        float ms = -1;
        cudaEventCreate(&s); cudaEventCreate(&e);
        cudaEventRecord(s, 0);
        cudaStreamSynchronize(0); /* start is completed; end never recorded */
        int rc = cudaEventElapsedTime(&ms, s, e);
        printf("  C[%d] rc=%d ms=%.3f\n", i, rc, ms);
        cudaEventDestroy(s); cudaEventDestroy(e);
        cudaGetLastError();
    }

    printf("== D: neither recorded (x2) ==\n");
    for (int i = 0; i < 2; i++) {
        cudaEvent_t s, e;
        float ms = -1;
        cudaEventCreate(&s); cudaEventCreate(&e);
        int rc = cudaEventElapsedTime(&ms, s, e);
        printf("  D[%d] rc=%d ms=%.3f\n", i, rc, ms);
        cudaEventDestroy(s); cudaEventDestroy(e);
        cudaGetLastError();
    }

    if (c_create) {
        printf("== C-compat: compat start recorded, compat end NEVER recorded ==\n");
        cmp_event s, e;
        float ms = -1;
        c_create(&s); c_create(&e);
        c_record(s, NULL);
        c_sync(NULL);
        int rc = c_elapsed(&ms, s, e);
        printf("  C-compat rc=%d ms=%.3f\n", rc, ms);
        printf("== B-compat: both recorded + compat legacy sync ==\n");
        c_create(&s); c_create(&e);
        c_record(s, NULL);
        c_record(e, NULL);
        c_sync(NULL);
        rc = c_elapsed(&ms, s, e);
        printf("  B-compat rc=%d ms=%.3f\n", rc, ms);
    }
    return 0;
}
