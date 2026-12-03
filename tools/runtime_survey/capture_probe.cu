/* OpenCuda · SA-0033 · CUDA stream capture vs DRIVER API 探针
 *
 * 回答的问题（docs/reports/cuda-graph-analysis.md §5）：
 *   我们的自研路径走**驱动 API**（cuLaunchKernel / cuMemcpy2D …）。
 *   CUDA 的 stream capture 能不能捕获**驱动 API** 的调用？
 *   会不会「静默不记录」（捕获到的图里没有我们的节点 → 后续 launch 结果错）？
 *
 * 方法：每个场景**一个独立进程**（避免 sticky error 污染 —— CUDA 13 没有 cudaSetLastError）。
 *   用「全局写」的内核做副作用标记（驱动 JIT 不会把带全局写的内核优化掉）。
 *
 * 读法：
 *   0xcdcdcdce = memset(0xCD) + 内核(+1) 被捕获并重放  → 捕获成功
 *   0x00000001 = 只有内核被捕获
 *   0x00000000 = 什么都没被捕获（静默丢弃）
 *
 * 用法：
 *   nvcc -std=c++17 -O2 -I<cuda>/include -o capture_probe capture_probe.cu -lcuda -lcudart
 *   for n in 1 2 3 4 5 6; do ./capture_probe $n; done
 */
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

__global__ void rt_inc_kernel(unsigned int *p) { *p = *p + 1u; }

/* 内嵌 PTX 的等价内核：同样的全局写副作用，但走驱动 API 发射 */
static const char *kPtx =
    ".version 7.0\n"
    ".target sm_80\n"
    ".address_size 64\n"
    ".visible .entry inc_one(.param .u64 p)\n"
    "{\n"
    "  .reg .u64 %rd<2>;\n"
    "  .reg .u32 %r1, %r2;\n"
    "  ld.param.u64 %rd1, [p];\n"
    "  ld.global.u32 %r1, [%rd1];\n"
    "  add.u32 %r2, %r1, 1;\n"
    "  st.global.u32 [%rd1], %r2;\n"
    "  ret;\n"
    "}\n";

static CUfunction g_func = NULL;
static void *d_src = NULL, *d_dst = NULL;
static unsigned int *h_dst = NULL;

static const char *drv_str(CUresult r)
{
    static char buf[160];
    const char *s = NULL;
    cuGetErrorString(r, &s);
    snprintf(buf, sizeof(buf), "%d %s", (int)r, s ? s : "?");
    return buf;
}

static const char *rt_str(cudaError_t e)
{
    static char buf[160];
    snprintf(buf, sizeof(buf), "%d %s", (int)e, cudaGetErrorString(e));
    return buf;
}

static void list_nodes(cudaGraph_t g)
{
    size_t n = 0;
    if (cudaGraphGetNodes(g, NULL, &n) != cudaSuccess) {
        printf("      cudaGraphGetNodes -> FAILED\n");
        return;
    }
    printf("      node count = %zu\n", n);
    if (n == 0) return;
    cudaGraphNode_t *nodes = (cudaGraphNode_t *)malloc(n * sizeof(cudaGraphNode_t));
    cudaGraphGetNodes(g, nodes, &n);
    for (size_t i = 0; i < n; i++) {
        cudaGraphNodeType t;
        cudaGraphNodeGetType(nodes[i], &t);
        const char *tn = "?";
        switch (t) {
        case cudaGraphNodeTypeKernel:      tn = "KERNEL"; break;
        case cudaGraphNodeTypeMemcpy:      tn = "MEMCPY"; break;
        case cudaGraphNodeTypeMemset:      tn = "MEMSET"; break;
        case cudaGraphNodeTypeHost:        tn = "HOST"; break;
        case cudaGraphNodeTypeEmpty:       tn = "EMPTY"; break;
        case cudaGraphNodeTypeEventRecord: tn = "EVENT_RECORD"; break;
        case cudaGraphNodeTypeWaitEvent:   tn = "EVENT_WAIT"; break;
        default: break;
        }
        printf("        node[%zu] = %s\n", i, tn);
    }
    free(nodes);
}

static void setup(void)
{
    cudaSetDevice(0);
    cuInit(0);
    CUdevice cd; CUcontext ctx; CUmodule mod;
    cuDeviceGet(&cd, 0);
    cuDevicePrimaryCtxRetain(&ctx, cd);
    cuCtxSetCurrent(ctx);
    cuModuleLoadDataEx(&mod, kPtx, 0, NULL, NULL);
    cuModuleGetFunction(&g_func, mod, "inc_one");
    cudaMalloc(&d_src, 4096);
    cudaMalloc(&d_dst, 4096);
    cudaMemset(d_src, 0, 4096);
    cudaMemset(d_dst, 0, 4096);
    h_dst = (unsigned int *)malloc(4096);
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 2) {
        printf("usage: capture_probe <1..6>\n"
               "  1: runtime stream + runtime work\n"
               "  2: runtime stream + DRIVER work   <<< 关键场景\n"
               "  3: driver  stream + runtime work\n"
               "  4: driver  stream + driver  work\n"
               "  5: driver  stream + mixed (runtime -> driver)\n"
               "  6: driver  stream + mixed (driver -> runtime)\n");
        return 2;
    }
    int n = atoi(argv[1]);
    if (n < 1 || n > 6) { printf("bad scenario %d\n", n); return 2; }

    setup();

    int stream_is_driver = (n >= 3) ? 1 : 0;
    int work = 0;                      /* 0=runtime 1=driver 2=mixed(rt->drv) 3=mixed(drv->rt) */
    switch (n) {
    case 1: case 3: work = 0; break;
    case 2: case 4: work = 1; break;
    case 5: work = 2; break;
    case 6: work = 3; break;
    default: break;
    }

    cudaStream_t rs = 0;
    CUstream ds = 0;
    if (stream_is_driver) {
        cuStreamCreate(&ds, CU_STREAM_NON_BLOCKING);
        rs = (cudaStream_t)ds;
    } else {
        cudaStreamCreateWithFlags(&rs, cudaStreamNonBlocking);
        ds = (CUstream)rs;
    }
    printf("scenario %d: stream=%s work=%s\n", n,
           stream_is_driver ? "driver" : "runtime",
           work == 0 ? "runtime" : work == 1 ? "DRIVER" :
           work == 2 ? "mixed(rt->drv)" : "mixed(drv->rt)");

    printf("      cudaStreamBeginCapture -> %s\n",
           rt_str(cudaStreamBeginCapture(rs, cudaStreamCaptureModeGlobal)));

    if (work == 0 || work == 2) {
        printf("      cudaMemcpyAsync       -> %s\n",
               rt_str(cudaMemcpyAsync(d_dst, d_src, 64, cudaMemcpyDeviceToDevice, rs)));
    }
    if (work == 1 || work == 2) {
        printf("      cuMemsetD8Async       -> %s\n",
               drv_str(cuMemsetD8Async((CUdeviceptr)d_dst, 0xCD, 32, ds)));
    }
    if (work == 1 || work == 3) {
        void *kp = d_dst;
        unsigned int gx = 1, bx = 1, sh = 0;
        void *args[] = { &kp };
        printf("      cuLaunchKernel        -> %s\n",
               drv_str(cuLaunchKernel(g_func, gx, 1, 1, bx, 1, 1, sh, ds, args, NULL)));
    }
    if (work == 0 || work == 3) {
        rt_inc_kernel<<<1, 1, 0, rs>>>((unsigned int *)d_dst);
        printf("      <<<>>> rt_inc_kernel   -> %s\n", rt_str(cudaGetLastError()));
    }

    cudaGraph_t g = NULL;
    cudaError_t ec = cudaStreamEndCapture(rs, &g);
    printf("      cudaStreamEndCapture  -> %s ; graph=%p\n", rt_str(ec), (void *)g);
    if (ec != cudaSuccess || g == NULL) {
        printf("      ==> capture FAILED\n");
        return 1;
    }
    list_nodes(g);

    cudaGraphExec_t ge = NULL;
    if (cudaGraphInstantiateWithFlags(&ge, g, 0) == cudaSuccess) {
        cudaMemset(d_dst, 0x00, 64);
        cudaDeviceSynchronize();
        cudaGraphLaunch(ge, rs);
        cudaStreamSynchronize(rs);
        cudaMemcpy(h_dst, d_dst, 64, cudaMemcpyDeviceToHost);
        printf("      after replay d_dst[0] = 0x%08x  "
               "(0xcdcdcdce=captured & replayed; 0x00000000=SILENT DROP)\n", h_dst[0]);
        cudaGraphExecDestroy(ge);
    }
    cudaGraphDestroy(g);
    return 0;
}
