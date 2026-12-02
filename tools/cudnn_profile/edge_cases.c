/* =============================================================================
 * OpenCuda · E3 · cuDNN backend **官方边界行为**实测（SA-0026 / E9-cudnn-graph-profile）
 *
 * 干什么
 * ------
 * 用**官方** cuDNN（不经任何拦截器）逐条触发边界输入，把**返回的状态码**记下来：
 *   非法描述符类型 / 非法属性 id / 类型与元素个数不匹配 / 重复 Finalize /
 *   空描述符 / 未 Finalize 就 Get / Finalize 时必填属性缺失 / Get 的缓冲区太小 …
 *
 * 为什么每个用例都 fork 一个子进程
 * --------------------------------
 * 实测发现：**官方 cuDNN 在若干边界输入下会直接段错误**
 *   （例：`cudnnBackendCreateDescriptor(TENSOR, NULL)` → 崩）。
 * 这本身就是要记录的「官方行为」；但不能让一个用例把后面的用例全带走
 * → 每个用例在**子进程**里跑，父进程回收状态码；子进程被信号打死就记成 CRASH。
 *
 * 为什么必须实测
 * --------------
 * AGENTS.md §6.2：「错误码必须透传」—— 框架依赖精确的 cudnnStatus_t 判定分支。
 * 要自己实现 cuDNN 语义，**必须知道官方在这些边界上返回什么**，
 * 否则伪造的成功会让错误在更远的地方爆炸。
 *
 * 净室说明：只用**公开头文件**里的声明与枚举；不反编译、不复制官方实现。
 * 输出：JSON（stdout），由 collect_edge.sh 落盘。
 * ========================================================================== */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <sys/wait.h>

#include <cudnn_graph.h>

/* -------------------------------------------------------------------------- */
/* 用例框架：每个用例 fork 一个子进程                                          */
/* -------------------------------------------------------------------------- */
#define MAX_CASES 64
#define MAX_NAME  128
#define MAX_NOTE  96

typedef struct {
    int  status;     /* cudnnStatus_t */
    int  extra;      /* 附加观测值（如 Get 返回的 elementCount） */
    char note[MAX_NOTE];
} CaseResult;

typedef struct {
    char name[MAX_NAME];
    CaseResult r;
    int  crashed;
    int  signal;
} Case;

static Case g_cases[MAX_CASES];
static int g_ncases = 0;

static const char* status_name(int st) {
    switch (st) {
        case CUDNN_STATUS_SUCCESS: return "CUDNN_STATUS_SUCCESS";
        case CUDNN_STATUS_NOT_INITIALIZED: return "CUDNN_STATUS_NOT_INITIALIZED";
        case CUDNN_STATUS_ALLOC_FAILED:
            /* 官方文档写的是这个名，但它是 **已废弃别名**：
             * CUDNN_STATUS_ALLOC_FAILED == CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED */
            return "CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED";
        case CUDNN_STATUS_BAD_PARAM: return "CUDNN_STATUS_BAD_PARAM";
        case CUDNN_STATUS_BAD_PARAM_NULL_POINTER: return "CUDNN_STATUS_BAD_PARAM_NULL_POINTER";
        case CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED: return "CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED";
        case CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT: return "CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT";
        case CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE: return "CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE";
        case CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE: return "CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE";
        case CUDNN_STATUS_NOT_SUPPORTED: return "CUDNN_STATUS_NOT_SUPPORTED";
        case CUDNN_STATUS_INTERNAL_ERROR: return "CUDNN_STATUS_INTERNAL_ERROR";
        case CUDNN_STATUS_EXECUTION_FAILED: return "CUDNN_STATUS_EXECUTION_FAILED";
        case CUDNN_STATUS_ARCH_MISMATCH: return "CUDNN_STATUS_ARCH_MISMATCH";
        case CUDNN_STATUS_MAPPING_ERROR: return "CUDNN_STATUS_MAPPING_ERROR";
        default: return "CUDNN_STATUS_<other>";
    }
}

typedef CaseResult (*case_fn)(void* arg);
typedef cudnnStatus_t (*status_fn)(void* arg);

/* 统一的执行器：子进程跑 fn，父进程回收状态码（子进程崩了记 CRASH）。
 * ⚠️ 必须让**子进程**自己构造 CaseResult 再写出去 ——
 *    如果父进程用「把 cudnnStatus_t 当 CaseResult 读」的办法，
 *    短返回值的函数只会写 4 字节，其余是**栈上的垃圾** → note 字段乱码。 */
static void run_impl(const char* name, status_fn fn, void* arg, int composite) {
    int pipefd[2];
    if (pipe(pipefd) != 0) { perror("pipe"); return; }
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); close(pipefd[0]); close(pipefd[1]); return; }
    if (pid == 0) {
        close(pipefd[0]);
        CaseResult r;
        memset(&r, 0, sizeof(r));
        if (composite) {
            /* 复合用例自己返回 CaseResult；这里用同一个签名 reinterpret 是不安全的，
             * 所以复合用例走 run_case 单独的实现。 */
            r.status = CUDNN_STATUS_INTERNAL_ERROR;
        } else {
            r.status = (int)fn(arg);
        }
        ssize_t w = write(pipefd[1], &r, sizeof(r));
        (void)w;
        close(pipefd[1]);
        _exit(0);
    }
    close(pipefd[1]);
    CaseResult r;
    memset(&r, 0, sizeof(r));
    r.status = CUDNN_STATUS_INTERNAL_ERROR;
    ssize_t got = read(pipefd[0], &r, sizeof(r));
    close(pipefd[0]);
    int wstatus = 0;
    waitpid(pid, &wstatus, 0);

    int crashed = 0, sig = 0;
    if (got != (ssize_t)sizeof(r)) {
        crashed = 1;
        if (WIFSIGNALED(wstatus)) sig = WTERMSIG(wstatus);
        memset(&r, 0, sizeof(r));
        r.status = CUDNN_STATUS_INTERNAL_ERROR;
    }
    if (g_ncases < MAX_CASES) {
        Case* c = &g_cases[g_ncases++];
        snprintf(c->name, MAX_NAME, "%s", name);
        c->r = r;
        c->crashed = crashed;
        c->signal = sig;
    }
    if (crashed) {
        printf("%-56s -> CRASH (signal %d)\n", name, sig);
    } else if (r.note[0]) {
        printf("%-56s -> %d (%s)  %s\n", name, r.status,
               status_name(r.status), r.note);
    } else {
        printf("%-56s -> %d (%s)\n", name, r.status, status_name(r.status));
    }
}

/* 简单用例：只返回一个 cudnnStatus_t */
static void run_status_case(const char* name, status_fn fn, void* arg) {
    run_impl(name, fn, arg, 0);
}

/* 复合用例：自己构造 CaseResult（含 note / extra） */
static void run_case(const char* name, case_fn fn, void* arg) {
    int pipefd[2];
    if (pipe(pipefd) != 0) { perror("pipe"); return; }
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); close(pipefd[0]); close(pipefd[1]); return; }
    if (pid == 0) {
        close(pipefd[0]);
        CaseResult r = fn(arg);
        ssize_t w = write(pipefd[1], &r, sizeof(r));
        (void)w;
        close(pipefd[1]);
        _exit(0);
    }
    close(pipefd[1]);
    CaseResult r;
    memset(&r, 0, sizeof(r));
    r.status = CUDNN_STATUS_INTERNAL_ERROR;
    ssize_t got = read(pipefd[0], &r, sizeof(r));
    close(pipefd[0]);
    int wstatus = 0;
    waitpid(pid, &wstatus, 0);
    int crashed = 0, sig = 0;
    if (got != (ssize_t)sizeof(r)) {
        crashed = 1;
        if (WIFSIGNALED(wstatus)) sig = WTERMSIG(wstatus);
        memset(&r, 0, sizeof(r));
        r.status = CUDNN_STATUS_INTERNAL_ERROR;
    }
    if (g_ncases < MAX_CASES) {
        Case* c = &g_cases[g_ncases++];
        snprintf(c->name, MAX_NAME, "%s", name);
        c->r = r;
        c->crashed = crashed;
        c->signal = sig;
    }
    if (crashed) {
        printf("%-56s -> CRASH (signal %d)\n", name, sig);
    } else if (r.note[0]) {
        printf("%-56s -> %d (%s)  %s\n", name, r.status,
               status_name(r.status), r.note);
    } else {
        printf("%-56s -> %d (%s)\n", name, r.status, status_name(r.status));
    }
}

#define RES(st)   do { r.status = (int)(st); return r; } while (0)
#define RES2(st,x) do { r.status = (int)(st); r.extra = (int)(x); return r; } while (0)

/* -------------------------------------------------------------------------- */
/* 具体用例                                                                    */
/* -------------------------------------------------------------------------- */
static cudnnHandle_t g_handle = NULL;

static cudnnStatus_t c_create_bad_type(void* a) {
    cudnnBackendDescriptor_t d = NULL;
    (void)a;
    return cudnnBackendCreateDescriptor((cudnnBackendDescriptorType_t)9999, &d);
}
static cudnnStatus_t c_create_neg_type(void* a) {
    cudnnBackendDescriptor_t d = NULL;
    (void)a;
    return cudnnBackendCreateDescriptor((cudnnBackendDescriptorType_t)-1, &d);
}
static cudnnStatus_t c_create_null_out(void* a) {
    (void)a;
    return cudnnBackendCreateDescriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR, NULL);
}
static cudnnStatus_t c_set_bad_attr(void* a) {
    cudnnBackendDescriptor_t d = (cudnnBackendDescriptor_t)a;
    int64_t v = 1;
    return cudnnBackendSetAttribute(d, (cudnnBackendAttributeName_t)999999,
                                     CUDNN_TYPE_INT64, 1, &v);
}
static cudnnStatus_t c_set_wrong_type(void* a) {
    cudnnBackendDescriptor_t d = (cudnnBackendDescriptor_t)a;
    int64_t v = 1;
    return cudnnBackendSetAttribute(d, CUDNN_ATTR_TENSOR_DATA_TYPE,
                                     CUDNN_TYPE_FLOAT, 1, &v);
}
static cudnnStatus_t c_set_zero_count(void* a) {
    cudnnBackendDescriptor_t d = (cudnnBackendDescriptor_t)a;
    return cudnnBackendSetAttribute(d, CUDNN_ATTR_TENSOR_DIMENSIONS,
                                     CUDNN_TYPE_INT64, 0, NULL);
}
static cudnnStatus_t c_set_dims_ok(void* a) {
    cudnnBackendDescriptor_t d = (cudnnBackendDescriptor_t)a;
    int64_t dims[4] = {1, 3, 4, 4};
    return cudnnBackendSetAttribute(d, CUDNN_ATTR_TENSOR_DIMENSIONS,
                                     CUDNN_TYPE_INT64, 4, dims);
}
static cudnnStatus_t c_set_uid_ok(void* a) {
    cudnnBackendDescriptor_t d = (cudnnBackendDescriptor_t)a;
    int64_t v = 1;
    return cudnnBackendSetAttribute(d, CUDNN_ATTR_TENSOR_UNIQUE_ID,
                                     CUDNN_TYPE_INT64, 1, &v);
}
static cudnnStatus_t c_set_dtype_ok(void* a) {
    cudnnBackendDescriptor_t d = (cudnnBackendDescriptor_t)a;
    cudnnDataType_t dt = CUDNN_DATA_FLOAT;
    return cudnnBackendSetAttribute(d, CUDNN_ATTR_TENSOR_DATA_TYPE,
                                     CUDNN_TYPE_DATA_TYPE, 1, &dt);
}
static cudnnStatus_t c_set_align_ok(void* a) {
    cudnnBackendDescriptor_t d = (cudnnBackendDescriptor_t)a;
    int64_t v = 16;
    return cudnnBackendSetAttribute(d, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT,
                                     CUDNN_TYPE_INT64, 1, &v);
}
static cudnnStatus_t c_set_strides_ok(void* a) {
    cudnnBackendDescriptor_t d = (cudnnBackendDescriptor_t)a;
    int64_t s[4] = {48, 16, 4, 1};
    return cudnnBackendSetAttribute(d, CUDNN_ATTR_TENSOR_STRIDES,
                                     CUDNN_TYPE_INT64, 4, s);
}
static cudnnStatus_t c_set_desc_as_value(void* a) {
    cudnnBackendDescriptor_t d = (cudnnBackendDescriptor_t)a;
    cudnnBackendDescriptor_t other = NULL;
    cudnnBackendCreateDescriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR, &other);
    cudnnStatus_t st = cudnnBackendSetAttribute(d, CUDNN_ATTR_TENSOR_DATA_TYPE,
                                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &other);
    cudnnBackendDestroyDescriptor(other);
    return st;
}
static CaseResult c_get_before_finalize(void* a) {
    CaseResult r; memset(&r, 0, sizeof(r));
    cudnnBackendDescriptor_t d = (cudnnBackendDescriptor_t)a;
    int64_t got = 0, buf = 0;
    r.status = (int)cudnnBackendGetAttribute(d, CUDNN_ATTR_TENSOR_DATA_TYPE,
                                             CUDNN_TYPE_DATA_TYPE, 1, &got, &buf);
    snprintf(r.note, MAX_NOTE, "elementCount=%lld", (long long)got);
    return r;
}
static CaseResult c_get_zero_request(void* a) {
    CaseResult r; memset(&r, 0, sizeof(r));
    cudnnBackendDescriptor_t d = (cudnnBackendDescriptor_t)a;
    int64_t got = 0, buf = 0;
    r.status = (int)cudnnBackendGetAttribute(d, CUDNN_ATTR_TENSOR_DATA_TYPE,
                                             CUDNN_TYPE_DATA_TYPE, 0, &got, &buf);
    snprintf(r.note, MAX_NOTE, "elementCount=%lld", (long long)got);
    return r;
}
static cudnnStatus_t c_finalize_missing(void* a) {
    cudnnBackendDescriptor_t d = (cudnnBackendDescriptor_t)a;
    return cudnnBackendFinalize(d);
}
static cudnnStatus_t c_destroy_null(void* a) { (void)a; return cudnnBackendDestroyDescriptor(NULL); }
static cudnnStatus_t c_finalize_null(void* a) { (void)a; return cudnnBackendFinalize(NULL); }
static cudnnStatus_t c_set_null_desc(void* a) {
    (void)a;
    int64_t v = 1;
    return cudnnBackendSetAttribute(NULL, CUDNN_ATTR_TENSOR_UNIQUE_ID,
                                     CUDNN_TYPE_INT64, 1, &v);
}
static cudnnStatus_t c_get_null_desc(void* a) {
    (void)a;
    int64_t got = 0, buf = 0;
    return cudnnBackendGetAttribute(NULL, CUDNN_ATTR_TENSOR_DATA_TYPE,
                                     CUDNN_TYPE_DATA_TYPE, 1, &got, &buf);
}
static cudnnStatus_t c_execute_null(void* a) {
    (void)a;
    return cudnnBackendExecute(g_handle, NULL, NULL);
}
static cudnnStatus_t c_finalize_empty_graph(void* a) {
    (void)a;
    cudnnBackendDescriptor_t g = NULL;
    cudnnStatus_t st = cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, &g);
    if (st != CUDNN_STATUS_SUCCESS) return st;
    st = cudnnBackendFinalize(g);
    cudnnBackendDestroyDescriptor(g);
    return st;
}

/* 「建好一个 TENSOR 描述符」：只建 + 设属性（不 finalize） */
static cudnnStatus_t make_tensor(cudnnBackendDescriptor_t* out) {
    cudnnBackendDescriptor_t d = NULL;
    cudnnStatus_t st = cudnnBackendCreateDescriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR, &d);
    if (st != CUDNN_STATUS_SUCCESS) return st;
    int64_t dims[4] = {1, 3, 4, 4};
    int64_t strides[4] = {48, 16, 4, 1};
    int64_t uid = 7;
    cudnnDataType_t dt = CUDNN_DATA_FLOAT;
    int64_t align = 16;
    st = cudnnBackendSetAttribute(d, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 4, dims);
    if (st == CUDNN_STATUS_SUCCESS)
        st = cudnnBackendSetAttribute(d, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, 4, strides);
    if (st == CUDNN_STATUS_SUCCESS)
        st = cudnnBackendSetAttribute(d, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &uid);
    if (st == CUDNN_STATUS_SUCCESS)
        st = cudnnBackendSetAttribute(d, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &dt);
    if (st == CUDNN_STATUS_SUCCESS)
        st = cudnnBackendSetAttribute(d, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, &align);
    if (st == CUDNN_STATUS_SUCCESS) { *out = d; return CUDNN_STATUS_SUCCESS; }
    cudnnBackendDestroyDescriptor(d);
    return st;
}

/* 复合用例：建 + finalize（两次），把两次的结果都报出来 */
static CaseResult c_finalize_twice(void* a) {
    CaseResult r;
    memset(&r, 0, sizeof(r));
    (void)a;
    cudnnBackendDescriptor_t d = NULL;
    if (make_tensor(&d) != CUDNN_STATUS_SUCCESS) { RES(CUDNN_STATUS_INTERNAL_ERROR); }
    cudnnStatus_t s1 = cudnnBackendFinalize(d);
    cudnnStatus_t s2 = cudnnBackendFinalize(d);
    snprintf(r.note, MAX_NOTE, "1st=%d 2nd=%d", (int)s1, (int)s2);
    r.status = (int)s2;
    r.extra = (int)s1;
    cudnnBackendDestroyDescriptor(d);
    return r;
}

/* 复合用例：建 + finalize 成功之后 Set / Get */
static CaseResult c_after_finalize(void* a) {
    CaseResult r;
    memset(&r, 0, sizeof(r));
    (void)a;
    cudnnBackendDescriptor_t d = NULL;
    if (make_tensor(&d) != CUDNN_STATUS_SUCCESS) { RES(CUDNN_STATUS_INTERNAL_ERROR); }
    cudnnStatus_t s1 = cudnnBackendFinalize(d);
    int64_t v = 2;
    cudnnStatus_t sset = cudnnBackendSetAttribute(d, CUDNN_ATTR_TENSOR_UNIQUE_ID,
                                                  CUDNN_TYPE_INT64, 1, &v);
    int64_t got = 0, buf[8] = {0};
    cudnnStatus_t sget = cudnnBackendGetAttribute(d, CUDNN_ATTR_TENSOR_DIMENSIONS,
                                                  CUDNN_TYPE_INT64, 8, &got, buf);
    snprintf(r.note, MAX_NOTE,
             "finalize=%d set_after=%d get_after=%d elementCount=%lld",
             (int)s1, (int)sset, (int)sget, (long long)got);
    r.status = (int)sset;
    r.extra = (int)s1;
    cudnnBackendDestroyDescriptor(d);
    return r;
}

/* 复合用例：建 + finalize 成功之后 Get（缓冲区只有 1 个元素） */
static CaseResult c_get_small_buf_after_finalize(void* a) {
    CaseResult r;
    memset(&r, 0, sizeof(r));
    (void)a;
    cudnnBackendDescriptor_t d = NULL;
    if (make_tensor(&d) != CUDNN_STATUS_SUCCESS) { RES(CUDNN_STATUS_INTERNAL_ERROR); }
    cudnnStatus_t s1 = cudnnBackendFinalize(d);
    int64_t got = 0, buf[1] = {0};
    cudnnStatus_t sget = cudnnBackendGetAttribute(d, CUDNN_ATTR_TENSOR_DIMENSIONS,
                                                  CUDNN_TYPE_INT64, 1, &got, buf);
    snprintf(r.note, MAX_NOTE, "finalize=%d get=%d elementCount=%lld",
             (int)s1, (int)sget, (long long)got);
    r.status = (int)sget;
    r.extra = (int)s1;
    cudnnBackendDestroyDescriptor(d);
    return r;
}

/* 复合用例：建 + finalize 成功之后 Get（请求 0 个元素） */
static CaseResult c_get_zero_after_finalize(void* a) {
    CaseResult r;
    memset(&r, 0, sizeof(r));
    (void)a;
    cudnnBackendDescriptor_t d = NULL;
    if (make_tensor(&d) != CUDNN_STATUS_SUCCESS) { RES(CUDNN_STATUS_INTERNAL_ERROR); }
    cudnnStatus_t s1 = cudnnBackendFinalize(d);
    int64_t got = 0, buf = 0;
    cudnnStatus_t sget = cudnnBackendGetAttribute(d, CUDNN_ATTR_TENSOR_DATA_TYPE,
                                                  CUDNN_TYPE_DATA_TYPE, 0, &got, &buf);
    snprintf(r.note, MAX_NOTE, "finalize=%d get=%d elementCount=%lld",
             (int)s1, (int)sget, (long long)got);
    r.status = (int)sget;
    r.extra = (int)s1;
    cudnnBackendDestroyDescriptor(d);
    return r;
}

/* -------------------------------------------------------------------------- */
int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);   /* 崩溃时也要留下现场 */
    printf("=== cuDNN backend 边界行为实测 ===\n");

    size_t ver = cudnnGetVersion();          /* cuDNN 9：返回 size_t，无出参 */
    printf("cudnnGetVersion -> %zu\n", ver);

    cudnnStatus_t hst = cudnnCreate(&g_handle);
    printf("cudnnCreate -> %d\n", (int)hst);
    if (hst != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "cudnnCreate 失败，后续用例跳过\n");
        return 1;
    }

    /* ── 1. CreateDescriptor ────────────────────────────────────────────── */
    run_status_case("create: 非法描述符类型 9999", c_create_bad_type, NULL);
    run_status_case("create: 负数类型 -1", c_create_neg_type, NULL);
    run_status_case("create: 输出指针为 NULL", c_create_null_out, NULL);

    /* ── 2. SetAttribute ────────────────────────────────────────────────── */
    cudnnBackendDescriptor_t t = NULL;
    if (make_tensor(&t) != CUDNN_STATUS_SUCCESS) {
        printf("!! 造 TENSOR 描述符失败，部分用例跳过\n");
    } else {
        run_status_case("set(TENSOR): 非法属性 id 999999", c_set_bad_attr, t);
        run_status_case("set(TENSOR): 属性 id 合法但类型错（DATA_TYPE 用 FLOAT 传）", c_set_wrong_type, t);
        run_status_case("set(TENSOR): 元素个数 0", c_set_zero_count, t);
        run_status_case("set(TENSOR): 用 BACKEND_DESCRIPTOR 类型设 DATA_TYPE", c_set_desc_as_value, t);
        run_status_case("set(TENSOR): DIMENSIONS 正常设置", c_set_dims_ok, t);
        run_status_case("set(TENSOR): UNIQUE_ID 正常设置", c_set_uid_ok, t);
        run_status_case("set(TENSOR): DATA_TYPE 正常设置", c_set_dtype_ok, t);
        run_status_case("set(TENSOR): BYTE_ALIGNMENT 正常设置", c_set_align_ok, t);
        run_status_case("set(TENSOR): STRIDES 正常设置", c_set_strides_ok, t);
        run_case("get(TENSOR): 未 Finalize 就 Get", c_get_before_finalize, t);
        run_case("get(TENSOR): 请求的元素个数为 0", c_get_zero_request, t);
    }

    /* ── 3. Finalize 的各种状态 ─────────────────────────────────────────── */
    {
        cudnnBackendDescriptor_t d = NULL;
        if (cudnnBackendCreateDescriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR, &d)
            == CUDNN_STATUS_SUCCESS) {
            run_status_case("finalize(TENSOR): 必填属性缺失（dims/strides/uid/dtype 都没设）",
                            c_finalize_missing, d);
            cudnnBackendDestroyDescriptor(d);
        }
    }
    run_case("finalize(TENSOR): 正常 finalize 后再 finalize 一次", c_finalize_twice, NULL);
    run_case("finalize(TENSOR): 正常 finalize 之后再 Set / 再 Get", c_after_finalize, NULL);
    run_case("finalize(TENSOR): 正常 finalize 之后 Get（缓冲区只有 1 个元素）",
             c_get_small_buf_after_finalize, NULL);
    run_case("finalize(TENSOR): 正常 finalize 之后 Get（请求 0 个元素）",
             c_get_zero_after_finalize, NULL);

    /* ── 4. 空 / 非法描述符 ─────────────────────────────────────────────── */
    run_status_case("destroy(NULL)", c_destroy_null, NULL);
    run_status_case("finalize(NULL)", c_finalize_null, NULL);
    run_status_case("set(NULL, attr)", c_set_null_desc, NULL);
    run_status_case("get(NULL, attr)", c_get_null_desc, NULL);
    run_status_case("execute: 空 plan + 空 variant pack", c_execute_null, NULL);
    run_status_case("finalize(OPERATIONGRAPH): 一个 op 都没设", c_finalize_empty_graph, NULL);

    if (t) cudnnBackendDestroyDescriptor(t);
    cudnnDestroy(g_handle);

    /* ── 输出 JSON（直接写文件，避免 shell 文本管道破坏 UTF-8） ─────────── */
    const char* out_path = (argc > 1) ? argv[1] : NULL;
    FILE* jf = out_path ? fopen(out_path, "w") : stdout;
    if (!jf) { fprintf(stderr, "无法打开输出文件: %s\n", out_path); return 1; }
    fprintf(jf, "{\n  \"schema\": \"opencuda.cudnn_edge_cases/1\",\n");
    fprintf(jf, "  \"cudnn_version\": %zu,\n", ver);
    fprintf(jf, "  \"cases\": [\n");
    for (int i = 0; i < g_ncases; ++i) {
        fprintf(jf, "    {\"name\": \"%s\", \"status\": %d, \"status_name\": \"%s\", "
                    "\"extra\": %d, \"note\": \"%s\", \"crashed\": %s, \"signal\": %d}%s\n",
                g_cases[i].name, g_cases[i].r.status,
                g_cases[i].crashed ? "CUDNN_STATUS_CRASH" : status_name(g_cases[i].r.status),
                g_cases[i].r.extra, g_cases[i].r.note,
                g_cases[i].crashed ? "true" : "false", g_cases[i].signal,
                (i + 1 < g_ncases) ? "," : "");
    }
    fprintf(jf, "  ]\n}\n");
    if (jf != stdout) fclose(jf);
    return 0;
}
