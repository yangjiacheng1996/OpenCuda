/* =============================================================================
 * OpenCuda · E3 · cuDNN backend 画像探针（SA-0026 / E9-cudnn-graph-profile）
 *
 * 目的
 * ----
 * cuDNN 的描述符家族（CreateDescriptor / SetAttribute / GetAttribute / Finalize /
 * DestroyDescriptor / Execute）**要么全本地、要么全转发** —— 因为官方描述符是
 * **不透明结构体**：一旦「创建」由我们接管，官方在「执行」时就会去解引用我们的
 * 对象 → 崩。
 *
 * → 所以在决定「要不要自己算卷积」之前，必须先量清楚：
 *   框架实际建了什么图、设了什么属性、什么顺序、variant pack 里是什么。
 *
 * 本探针**只记录、不改变行为**：
 *   * 所有参数原样转发、返回值原样返回；
 *   * 记录发生在调用真实实现**之前**，读完调用方的缓冲后立即释放锁；
 *   * 探针不链接任何 CUDA/cuDNN 库（只用 dlopen/dlsym 解析真实实现）。
 *
 * 净室说明
 * --------
 *   * 只使用**官方公开头文件**（cudnn_graph.h）里的**声明**与枚举常量；
 *   * 真实实现由**动态链接器**在运行时解析 —— 不复制、不反编译官方二进制；
 *   * 输出里只有**公开 API 的 id / 计数 / 维度 / 步长**这类可观察量。
 *
 * 三个必须知道的坑（都实测踩过）
 * ----------------------------
 * 坑 1：trampoline 里 dlopen 目标库 → 在 **cuDNN 自己的构造函数里**段错误
 *       （重入加载器）。做法：优先 **RTLD_NOLOAD** 拿「已经加载」的实例；
 *       绝不盲目 dlopen 一个可能正在初始化的库。
 *
 * 坑 2：TF / JAX(XLA) 走 `dlopen + dlsym(handle, "cudnnBackendXXX")` 取入口 ——
 *       LD_PRELOAD 的 trampoline 只在**动态链接器**解析符号时生效，
 *       显式 dlsym(handle, ...) 会**绕过**我们 → 必须**额外拦截 dlsym**。
 *
 * 坑 3：同一个符号名可能被**不同的库**各 dlsym 一次（handle 变了），
 *       且**拦截 dlsym 本身**会带来**无限递归**：
 *       官方壳库（libcudnn.so.9）的转发桩内部会 dlsym 同一个名字，
 *       若我们把它重定向回自己的 trampoline → 无限递归 → 爆栈。
 *       做法：三个 thread_local 守卫
 *         g_in_resolver   —— 正在解析真实实现（此时的 dlsym 一律放行）
 *         g_inside_real   —— 正在调用官方真实实现（此时的 dlsym 是官方内部的）
 *         g_in_trampoline —— 已在 trampoline 内（递归重入 → 走子库兜底）
 * ========================================================================== */

#define _GNU_SOURCE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include <dlfcn.h>
#include <time.h>
#include <unistd.h>

#include <cudnn_graph.h>   /* 官方公开头文件：只取声明与枚举常量 */

/* -------------------------------------------------------------------------- */
/* 配置（由 collect.sh 用 -D 传入）                                            */
/* -------------------------------------------------------------------------- */
#ifndef CUDNN_LIB_DIR
#define CUDNN_LIB_DIR ""
#endif
/* 候选 soname（分号分隔）。顺序即优先级：**壳库在前**（官方公开入口）。 */
#ifndef CUDNN_SONAMES
#define CUDNN_SONAMES "libcudnn.so.9;libcudnn_graph.so.9"
#endif

/* -------------------------------------------------------------------------- */
/* 容量上限（TF 一次运行会建 ~5 万个描述符）                                    */
/* -------------------------------------------------------------------------- */
#define MAX_DESCS        300000
#define MAX_ATTRS        800000
#define MAX_REFS         600000
#define MAX_VALS         8
#define MAX_REFS_PER_ATTR 512
#define MAX_EXECUTES      200000
#define HASH_BITS        20
#define HASH_SIZE        (1u << HASH_BITS)

/* -------------------------------------------------------------------------- */
/* 记录结构                                                                    */
/* -------------------------------------------------------------------------- */
typedef struct {
    int32_t  attr;          /* CUDNN_ATTR_*                                */
    int32_t  type;          /* CUDNN_TYPE_*                                */
    int64_t  count;         /* elementCount / requestedElementCount       */
    int32_t  nval;          /* 实际捕获的值的个数                          */
    int32_t  owner;         /* 属于哪个描述符（g_desc 的下标）             */
    int64_t  val[MAX_VALS]; /* 捕获的值（浮点按 IEEE 位模式存）             */
    int64_t  seq;           /* 全局事件序号（调用顺序）                    */
} AttrRec;

typedef struct {
    int32_t  attr;          /* 引用发生在哪个属性上                        */
    int32_t  owner;         /* 属于哪个描述符（g_desc 的下标）             */
    uint64_t target;        /* 目标描述符的内部 id                         */
} RefRec;

typedef struct {
    uint64_t id;            /* 内部 id（不是原始指针，跨进程可比）          */
    void*    handle;        /* 官方给的原始句柄                            */
    int32_t  type;          /* CUDNN_BACKEND_*                             */
    uint8_t  finalized;
    uint8_t  destroyed;
    uint64_t cseq;          /* 创建序号                                    */
    uint64_t fseq;          /* Finalize 序号（0 = 未 finalize）             */
    int32_t  attr_start;
    int32_t  attr_count;
    int32_t  ref_start;
    int32_t  ref_count;
} DescRec;

static DescRec g_desc[MAX_DESCS];
static int32_t g_ndesc = 0;
static AttrRec g_attr[MAX_ATTRS];
static int32_t g_nattr = 0;
static RefRec  g_ref[MAX_REFS];
static int32_t g_nref = 0;
static int32_t g_hash[HASH_SIZE];   /* handle -> desc index，-1 = 空 */

/* 计数与直方图 */
static uint64_t g_calls[6];          /* 6 个被拦截的入口 */
static uint64_t g_fail[6];           /* 返回非 CUDNN_STATUS_SUCCESS 的次数 */
static uint64_t g_status_code[6][8];/* 返回码直方图（低 3 bit 索引 + overflow） */
static uint64_t g_seq = 0;

/* execute 事件 */
typedef struct {
    uint64_t seq;
    uint64_t plan;         /* 内部 id（0 = 未知） */
    uint64_t variant_pack;
    uint64_t ndesc_before; /* 此刻已创建的描述符个数（用于切窗口） */
    int32_t  status;
} ExecRec;
static ExecRec g_exec[MAX_EXECUTES];
static int32_t g_nexec = 0;

/* 描述符类型直方图 */
#define MAX_DISTINCT_TYPES 128
typedef struct { int32_t type; uint64_t count; } TypeHist;
static TypeHist g_type_hist[MAX_DISTINCT_TYPES];
static int32_t g_ntype_hist = 0;

/* 属性使用直方图：key = descType|attr|type|count
 * ⚠️ **Set 与 Get 必须分开统计** —— 对「我们要实现什么」来说：
 *    Set = 框架往描述符里**写**了什么（我们必须**存下来**）；
 *    Get = 框架从描述符里**读**了什么（我们必须**答得出来**）。
 *    两者的工作量与难度完全不同，混在一起就没法做规格了。 */
#define MAX_DISTINCT_ATTRS 4096
typedef struct {
    int32_t desc_type;
    int32_t attr;
    int32_t type;
    int64_t count;
    uint64_t n;
} AttrHist;
static AttrHist g_attr_hist[MAX_DISTINCT_ATTRS];
static int32_t g_nattr_hist = 0;
static AttrHist g_attr_hist_get[MAX_DISTINCT_ATTRS];
static int32_t g_nattr_hist_get = 0;

static void attr_hist_add_impl(AttrHist* tbl, int32_t* n, int32_t desc_type, int32_t attr,
                               int32_t type, int64_t count) {
    for (int32_t i = 0; i < *n; ++i) {
        AttrHist* h = &tbl[i];
        if (h->desc_type == desc_type && h->attr == attr && h->type == type
            && h->count == count) { h->n++; return; }
    }
    if (*n < MAX_DISTINCT_ATTRS) {
        AttrHist* h = &tbl[(*n)++];
        h->desc_type = desc_type; h->attr = attr; h->type = type;
        h->count = count; h->n = 1;
    }
}

static void attr_hist_add(int32_t desc_type, int32_t attr, int32_t type, int64_t count) {
    attr_hist_add_impl(g_attr_hist, &g_nattr_hist, desc_type, attr, type, count);
}

static void attr_hist_add_get(int32_t desc_type, int32_t attr, int32_t type, int64_t count) {
    attr_hist_add_impl(g_attr_hist_get, &g_nattr_hist_get, desc_type, attr, type, count);
}

/* -------------------------------------------------------------------------- */
/* 锁与守卫                                                                    */
/* -------------------------------------------------------------------------- */
static pthread_mutex_t g_lock;
static pthread_mutexattr_t g_lock_attr;
static __thread int g_in_resolver = 0;
static __thread int g_inside_real = 0;
static __thread int g_in_trampoline = 0;

/* -------------------------------------------------------------------------- */
/* 真实实现解析                                                                */
/* -------------------------------------------------------------------------- */
typedef void* (*dlsym_fn)(void*, const char*);
static dlsym_fn g_real_dlsym = NULL;

static void* g_real_create = NULL;
static void* g_real_destroy = NULL;
static void* g_real_finalize = NULL;
static void* g_real_set = NULL;
static void* g_real_get = NULL;
static void* g_real_execute = NULL;

static void*   g_caller_handle[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
static int32_t g_caller_gen[6] = {0, 0, 0, 0, 0, 0};
static int32_t g_caller_seen[6] = {0, 0, 0, 0, 0, 0};
static char    g_resolve_src[6][64];
static char    g_resolve_path[6][512];

/* 被拦截的 6 个入口（顺序即下标） */
enum {
    IDX_CREATE = 0, IDX_DESTROY, IDX_FINALIZE, IDX_SET, IDX_GET, IDX_EXECUTE, IDX_COUNT
};
static const char* k_names[IDX_COUNT] = {
    "cudnnBackendCreateDescriptor", "cudnnBackendDestroyDescriptor",
    "cudnnBackendFinalize", "cudnnBackendSetAttribute",
    "cudnnBackendGetAttribute", "cudnnBackendExecute"
};
/* 各入口的真实函数指针类型 */
typedef cudnnStatus_t (*fn_create_t)(cudnnBackendDescriptorType_t, cudnnBackendDescriptor_t*);
typedef cudnnStatus_t (*fn_destroy_t)(cudnnBackendDescriptor_t);
typedef cudnnStatus_t (*fn_finalize_t)(cudnnBackendDescriptor_t);
typedef cudnnStatus_t (*fn_set_t)(cudnnBackendDescriptor_t, cudnnBackendAttributeName_t,
                                   cudnnBackendAttributeType_t, int64_t, const void*);
typedef cudnnStatus_t (*fn_get_t)(cudnnBackendDescriptor_t, cudnnBackendAttributeName_t,
                                  cudnnBackendAttributeType_t, int64_t, int64_t*, void*);
typedef cudnnStatus_t (*fn_execute_t)(cudnnHandle_t, cudnnBackendDescriptor_t,
                                       cudnnBackendDescriptor_t);

static void ensure_real_dlsym(void) {
    if (!g_real_dlsym) {
        g_real_dlsym = (dlsym_fn)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    }
}

/* 判断某个地址是不是我们自己的 trampoline（防递归） */
static int is_ours(void* p) {
    return p == (void*)&cudnnBackendCreateDescriptor
        || p == (void*)&cudnnBackendDestroyDescriptor
        || p == (void*)&cudnnBackendFinalize
        || p == (void*)&cudnnBackendSetAttribute
        || p == (void*)&cudnnBackendGetAttribute
        || p == (void*)&cudnnBackendExecute;
}

/* 候选 soname 列表（编译期注入，分号分隔；顺序即优先级：**壳库在前**）。 */
static const char* k_sonames[32];
static int g_nsonames = 0;

static void init_sonames(void) {
    if (g_nsonames) return;
    static char buf[2048];
    snprintf(buf, sizeof(buf), "%s", CUDNN_SONAMES);
    char* p = buf;
    while (p && *p && g_nsonames < (int)(sizeof(k_sonames) / sizeof(k_sonames[0]))) {
        char* sep = strchr(p, ';');
        if (sep) *sep = 0;
        if (*p) k_sonames[g_nsonames++] = p;
        p = sep ? sep + 1 : NULL;
    }
}

/*
 * 解析真实实现。优先级：
 *   1. 调用方给的 handle（TF/JAX 的 dlsym 路径 —— 一个字节都不用猜）
 *   2. RTLD_NEXT（符号在全局作用域时可用）
 *   3. 绝对路径 dlopen（**RTLD_NOLOAD 优先** —— 绝不重入加载器）
 * 任何一步取到「我们自己」的地址都视为失败（那是递归）→ 继续往下找。
 */
static void* resolve_symbol(int idx, const char* name) {
    void* p = NULL;
    const char* src = "";
    char path[512];

    ensure_real_dlsym();
    init_sonames();
    g_in_resolver = 1;

    /* 1) 调用方给的 handle */
    if (g_caller_handle[idx] && g_real_dlsym) {
        p = g_real_dlsym(g_caller_handle[idx], name);
        if (p && !is_ours(p)) {
            src = "caller_handle";
            path[0] = 0;
            goto done;
        }
    }

    /* 2) RTLD_NEXT */
    if (g_real_dlsym) {
        p = g_real_dlsym(RTLD_NEXT, name);
        if (p && !is_ours(p)) {
            src = "rtld_next";
            path[0] = 0;
            goto done;
        }
    }

    /* 3) 绝对路径 dlopen —— 先 NOLOAD（不触发构造），失败再真 dlopen */
    for (int i = 0; i < g_nsonames; ++i) {
        snprintf(path, sizeof(path), "%s/%s", CUDNN_LIB_DIR, k_sonames[i]);
        void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
        if (!h) h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;
        if (!g_real_dlsym) continue;
        p = g_real_dlsym(h, name);
        if (p && !is_ours(p)) {
            src = "abs_path";
            goto done;
        }
    }

    path[0] = 0;
    p = NULL;

done:
    g_in_resolver = 0;
    if (p) {
        snprintf(g_resolve_src[idx], sizeof(g_resolve_src[idx]), "%s", src);
        snprintf(g_resolve_path[idx], sizeof(g_resolve_path[idx]), "%s", path);
    } else {
        snprintf(g_resolve_src[idx], sizeof(g_resolve_src[idx]), "unresolved");
        g_resolve_path[idx][0] = 0;
    }
    return p;
}

/* 取（并在需要时重新）解析真实实现 */
static void* get_real(int idx, const char* name) {
    void* slot[IDX_COUNT] = {g_real_create, g_real_destroy, g_real_finalize,
                             g_real_set, g_real_get, g_real_execute};
    int32_t gen = g_caller_gen[idx];
    static int32_t last_gen[IDX_COUNT] = {-1, -1, -1, -1, -1, -1};

    if (slot[idx] && last_gen[idx] == gen) return slot[idx];

    void* p = resolve_symbol(idx, name);
    last_gen[idx] = gen;
    switch (idx) {
        case IDX_CREATE:   g_real_create = p; break;
        case IDX_DESTROY:  g_real_destroy = p; break;
        case IDX_FINALIZE: g_real_finalize = p; break;
        case IDX_SET:      g_real_set = p; break;
        case IDX_GET:      g_real_get = p; break;
        case IDX_EXECUTE:  g_real_execute = p; break;
        default: break;
    }
    return p;
}

/* -------------------------------------------------------------------------- */
/* 描述符注册表                                                                */
/* -------------------------------------------------------------------------- */
static void hash_init(void) {
    for (uint32_t i = 0; i < HASH_SIZE; ++i) g_hash[i] = -1;
}

static uint32_t hash_ptr(const void* p) {
    uint64_t v = (uint64_t)(uintptr_t)p;
    v = (v >> 4) ^ (v >> 20);
    return (uint32_t)(v & (HASH_SIZE - 1));
}

static DescRec* desc_find(void* handle) {
    if (!handle) return NULL;
    uint32_t h = hash_ptr(handle);
    for (uint32_t i = 0; i < HASH_SIZE; ++i) {
        uint32_t idx = (h + i) & (HASH_SIZE - 1);
        int32_t v = g_hash[idx];
        if (v < 0) return NULL;
        if (g_desc[v].handle == handle) return &g_desc[v];
    }
    return NULL;
}

static DescRec* desc_register(void* handle, int32_t type) {
    if (g_ndesc >= MAX_DESCS) return NULL;
    DescRec* d = &g_desc[g_ndesc];
    d->id = (uint64_t)g_ndesc + 1;
    d->handle = handle;
    d->type = type;
    d->finalized = 0;
    d->destroyed = 0;
    d->cseq = ++g_seq;
    d->fseq = 0;
    d->attr_start = g_nattr;
    d->attr_count = 0;
    d->ref_start = g_nref;
    d->ref_count = 0;
    /* ⚠️ **官方会复用描述符句柄**（Destroy 之后同一个指针再被 Create 出来）。
     *    所以这里**必须新建一条记录**并把哈希槽指向它 ——
     *    否则新一代描述符的属性会串到旧一代身上（实测：TF 一次运行创建 49375 个
     *    描述符，但句柄复用后注册表只留下 4338 条 → 画像全错）。
     *    旧记录保留：历史引用（refs 指向 id）仍然指向正确的「那一代」。 */
    uint32_t h = hash_ptr(handle);
    for (uint32_t i = 0; i < HASH_SIZE; ++i) {
        uint32_t idx = (h + i) & (HASH_SIZE - 1);
        if (g_hash[idx] < 0 || g_desc[g_hash[idx]].handle == handle) {
            g_hash[idx] = g_ndesc;
            break;
        }
    }
    g_ndesc++;
    return d;
}

/* 描述符类型直方图 */
static void type_hist_add(int32_t type) {
    for (int32_t i = 0; i < g_ntype_hist; ++i) {
        if (g_type_hist[i].type == type) { g_type_hist[i].count++; return; }
    }
    if (g_ntype_hist < MAX_DISTINCT_TYPES) {
        g_type_hist[g_ntype_hist].type = type;
        g_type_hist[g_ntype_hist].count = 1;
        g_ntype_hist++;
    }
}

/* 属性使用直方图 */
/* （Set / Get 的实现见文件前部：attr_hist_add / attr_hist_add_get） */

/* -------------------------------------------------------------------------- */
/* 值捕获                                                                      */
/* -------------------------------------------------------------------------- */
/*
 * 每种 CUDNN_TYPE_* 的**元素字节数**。
 * 原则：**宁可读小了（截断），不可读大了（越界）**。
 *   - BOOLEAN 按 1 字节读（官方语义是 0/1，int 与 bool 都兼容）
 *   - 枚举一律按 4 字节读（gcc/clang 默认 enum = int，与调用方 ABI 一致）
 *   - VOID_PTR 不捕获值（地址每次运行都变，无信息量），只记个数
 */
static int elem_size(int32_t type) {
    switch (type) {
        case CUDNN_TYPE_INT64:            return 8;
        case CUDNN_TYPE_DOUBLE:           return 8;
        case CUDNN_TYPE_HANDLE:           return 8;
        case CUDNN_TYPE_BACKEND_DESCRIPTOR:return 8;
        case CUDNN_TYPE_FRACTION:         return 8;
        case CUDNN_TYPE_FLOAT:            return 4;
        case CUDNN_TYPE_INT32:            return 4;
        case CUDNN_TYPE_BOOLEAN:          return 1;
        case CUDNN_TYPE_CHAR:             return 1;
        default:                          return 4;   /* 枚举 */
    }
}

static void capture_values(AttrRec* a, const void* values) {
    if (!values || a->count <= 0) return;
    if (a->type == CUDNN_TYPE_VOID_PTR) return;   /* 地址无信息量 */
    int es = elem_size(a->type);
    int64_t n = a->count;
    if (n > MAX_VALS) n = MAX_VALS;
    const unsigned char* p = (const unsigned char*)values;
    for (int64_t i = 0; i < n; ++i) {
        uint64_t raw = 0;
        memcpy(&raw, p + i * es, (size_t)es);
        switch (a->type) {
            case CUDNN_TYPE_INT64:
                a->val[i] = (int64_t)raw; break;
            case CUDNN_TYPE_INT32:
                a->val[i] = (int64_t)(int32_t)(uint32_t)raw; break;
            case CUDNN_TYPE_BOOLEAN:
            case CUDNN_TYPE_CHAR:
                a->val[i] = (int64_t)(uint8_t)raw; break;
            case CUDNN_TYPE_FLOAT:
                a->val[i] = (int64_t)(uint32_t)raw; break;   /* IEEE 位模式 */
            case CUDNN_TYPE_DOUBLE:
                a->val[i] = (int64_t)raw; break;              /* IEEE 位模式 */
            default:
                a->val[i] = (int64_t)(int32_t)(uint32_t)raw; break;  /* 枚举 */
        }
        a->nval++;
    }
}

static void add_ref(DescRec* owner, int32_t attr, uint64_t target_id) {
    if (!owner) return;
    if (g_nref >= MAX_REFS) return;
    g_ref[g_nref].attr = attr;
    g_ref[g_nref].owner = (int32_t)(owner - g_desc);
    g_ref[g_nref].target = target_id;
    g_nref++;
    owner->ref_count++;
}

/* -------------------------------------------------------------------------- */
/* JSON 输出                                                                    */
/* -------------------------------------------------------------------------- */
static void json_str(FILE* f, const char* s) {
    fputc('"', f);
    for (const unsigned char* p = (const unsigned char*)s; *p; ++p) {
        switch (*p) {
            case '"':  fputs("\\\"", f); break;
            case '\\': fputs("\\\\", f); break;
            case '\n': fputs("\\n", f);  break;
            case '\r': fputs("\\r", f);  break;
            case '\t': fputs("\\t", f);  break;
            default:
                if (*p < 0x20) fprintf(f, "\\u%04x", *p);
                else fputc(*p, f);
        }
    }
    fputc('"', f);
}

static void json_i64_array(FILE* f, const int64_t* v, int32_t n) {
    fputc('[', f);
    for (int32_t i = 0; i < n; ++i) {
        if (i) fputc(',', f);
        fprintf(f, "%lld", (long long)v[i]);
    }
    fputc(']', f);
}

/* 导出窗口：只导出「若干张完整图」的描述符明细，其余用直方图概括
 * （TF 一次运行建 ~5 万个描述符，全导会撑爆仓库）。
 *
 * 窗口怎么取：
 *   一次 execute 之前新建的那批描述符 = **恰好一张图**（plan + opgraph + ops + tensors）。
 *   采样若干次 execute（首个 / 中间 / 末个），每个采样点导出它**自己那一张图**
 *   （外扩 64 个描述符的余量）—— 导出的是**若干个不相交区间**，
 *   不是一整段（否则 3 个相隔很远的采样点会把中间全带出来）。
 */
#define MAX_WINDOWS 8
static int32_t g_win_lo[MAX_WINDOWS];
static int32_t g_win_hi[MAX_WINDOWS];
static int32_t g_nwin = 0;
static int32_t g_window = 0;      /* 0 = 自动（按每张图的大小自适应） */
static int32_t g_windows = 4;     /* 采样 execute 的个数 */

static void compute_window(int32_t* max_graph) {
    int32_t mx = 0;
    for (int32_t i = 1; i < g_nexec; ++i) {
        int64_t d = (int64_t)g_exec[i].ndesc_before - (int64_t)g_exec[i - 1].ndesc_before;
        if (d > mx) mx = (int32_t)d;
    }
    if (max_graph) *max_graph = mx;
    g_nwin = 0;

    int32_t k = g_windows;
    if (k > MAX_WINDOWS) k = MAX_WINDOWS;
    if (k > g_nexec) k = g_nexec;
    if (k <= 0) return;
    for (int32_t j = 0; j < k; ++j) {
        int32_t pos = (k == 1) ? 0 : (int32_t)((int64_t)j * (g_nexec - 1) / (k - 1));
        int32_t hi = (int32_t)g_exec[pos].ndesc_before;
        int32_t lo = (pos > 0) ? (int32_t)g_exec[pos - 1].ndesc_before : 0;
        int32_t span = hi - lo;
        int32_t margin = g_window > 0 ? g_window : 64;
        int32_t s = hi - (span + margin);
        if (s < 0) s = 0;
        if (s > lo) s = lo;          /* 不要越过上一张图的起点太多 */
        g_win_lo[g_nwin] = s;
        g_win_hi[g_nwin] = hi;
        g_nwin++;
    }
}

static int in_window(int32_t idx) {
    for (int32_t i = 0; i < g_nwin; ++i) {
        if (idx >= g_win_lo[i] && idx < g_win_hi[i]) return 1;
    }
    return 0;
}

static int dump_json(const char* path) {
    FILE* f = fopen(path, "w");
    if (!f) return 2;

    pthread_mutex_lock(&g_lock);

    int32_t max_graph = 0;
    compute_window(&max_graph);

    time_t now = time(NULL);
    struct tm tmv;
    gmtime_r(&now, &tmv);
    char iso[64];
    strftime(iso, sizeof(iso), "%Y-%m-%dT%H:%M:%SZ", &tmv);

    fprintf(f, "{\n");
    fprintf(f, "  \"schema\": \"opencuda.cudnn_profile/1\",\n");
    fprintf(f, "  \"generated_at\": \"%s\",\n", iso);
    fprintf(f, "  \"pid\": %d,\n", (int)getpid());
    fprintf(f, "  \"cudnn_lib_dir\": ");
    json_str(f, CUDNN_LIB_DIR);
    fprintf(f, ",\n");

    /* 解析来源 */
    fprintf(f, "  \"resolution\": {\n");
    for (int i = 0; i < IDX_COUNT; ++i) {
        fprintf(f, "    ");
        json_str(f, k_names[i]);
        fprintf(f, ": {\"source\": ");
        json_str(f, g_resolve_src[i]);
        fprintf(f, ", \"path\": ");
        json_str(f, g_resolve_path[i]);
        fprintf(f, "}%s\n", (i + 1 < IDX_COUNT) ? "," : "");
    }
    fprintf(f, "  },\n");

    /* 入口计数 */
    fprintf(f, "  \"totals\": {\n");
    for (int i = 0; i < IDX_COUNT; ++i) {
        fprintf(f, "    ");
        json_str(f, k_names[i]);
        fprintf(f, ": %llu%s\n", (unsigned long long)g_calls[i],
                (i + 1 < IDX_COUNT) ? "," : "");
    }
    fprintf(f, "  },\n");

    /* 返回码 */
    fprintf(f, "  \"status\": {\n");
    for (int i = 0; i < IDX_COUNT; ++i) {
        fprintf(f, "    ");
        json_str(f, k_names[i]);
        fprintf(f, ": {\"ok\": %llu, \"fail\": %llu, \"codes\": {",
                (unsigned long long)(g_calls[i] - g_fail[i]),
                (unsigned long long)g_fail[i]);
        int first = 1;
        for (int c = 0; c < 8; ++c) {
            if (!g_status_code[i][c]) continue;
            fprintf(f, "%s\"%d\": %llu", first ? "" : ", ", c,
                    (unsigned long long)g_status_code[i][c]);
            first = 0;
        }
        fprintf(f, "}}%s\n", (i + 1 < IDX_COUNT) ? "," : "");
    }
    fprintf(f, "  },\n");

    /* 描述符类型直方图 */
    fprintf(f, "  \"descriptor_types\": {\n");
    for (int32_t i = 0; i < g_ntype_hist; ++i) {
        fprintf(f, "    \"%d\": %llu%s\n", g_type_hist[i].type,
                (unsigned long long)g_type_hist[i].count,
                (i + 1 < g_ntype_hist) ? "," : "");
    }
    fprintf(f, "  },\n");

    /* 属性使用直方图（Set）：key = "descType|attr|type|count" */
    fprintf(f, "  \"attribute_usage\": {\n");
    for (int32_t i = 0; i < g_nattr_hist; ++i) {
        AttrHist* h = &g_attr_hist[i];
        fprintf(f, "    \"%d|%d|%d|%lld\": %llu%s\n", h->desc_type, h->attr, h->type,
                (long long)h->count, (unsigned long long)h->n,
                (i + 1 < g_nattr_hist) ? "," : "");
    }
    fprintf(f, "  },\n");

    /* 属性使用直方图（Get）：key = "descType|attr|type|count" */
    fprintf(f, "  \"attribute_usage_get\": {\n");
    for (int32_t i = 0; i < g_nattr_hist_get; ++i) {
        AttrHist* h = &g_attr_hist_get[i];
        fprintf(f, "    \"%d|%d|%d|%lld\": %llu%s\n", h->desc_type, h->attr, h->type,
                (long long)h->count, (unsigned long long)h->n,
                (i + 1 < g_nattr_hist_get) ? "," : "");
    }
    fprintf(f, "  },\n");

    /* execute 事件 */
    fprintf(f, "  \"executes\": [\n");
    for (int32_t i = 0; i < g_nexec; ++i) {
        fprintf(f, "    {\"seq\": %llu, \"plan\": %llu, \"variant_pack\": %llu, "
                   "\"status\": %d, \"ndesc_before\": %llu}%s\n",
                (unsigned long long)g_exec[i].seq,
                (unsigned long long)g_exec[i].plan,
                (unsigned long long)g_exec[i].variant_pack,
                g_exec[i].status,
                (unsigned long long)g_exec[i].ndesc_before,
                (i + 1 < g_nexec) ? "," : "");
    }
    fprintf(f, "  ],\n");

    /* 描述符明细（只导导出窗口内的） */
    fprintf(f, "  \"descriptor_window\": {\"total_descriptors\": %d, "
               "\"max_graph_descriptors\": %d, \"windows\": [",
            g_ndesc, max_graph);
    for (int32_t i = 0; i < g_nwin; ++i) {
        fprintf(f, "%s[%d, %d]", i ? ", " : "", g_win_lo[i], g_win_hi[i]);
    }
    fprintf(f, "]},\n");
    fprintf(f, "  \"descriptors\": [\n");
    int first_desc = 1;
    /* ⚠️ 属性 / 引用是**全局追加**的，不同描述符的记录会**交错** ——
     *    所以不能靠「起始下标 + 个数」切片，必须**按 owner 重新分组**。
     *    用计数排序（O(n)）把全局数组重排成「每个描述符一段」。 */
    int32_t* acnt = (int32_t*)calloc((size_t)g_ndesc + 1, sizeof(int32_t));
    int32_t* rcnt = (int32_t*)calloc((size_t)g_ndesc + 1, sizeof(int32_t));
    int32_t* aoff = (int32_t*)malloc(((size_t)g_ndesc + 1) * sizeof(int32_t));
    int32_t* roff = (int32_t*)malloc(((size_t)g_ndesc + 1) * sizeof(int32_t));
    int32_t* apos = (int32_t*)malloc(((size_t)g_ndesc + 1) * sizeof(int32_t));
    int32_t* rpos = (int32_t*)malloc(((size_t)g_ndesc + 1) * sizeof(int32_t));
    int32_t* aidx = (int32_t*)malloc((size_t)(g_nattr ? g_nattr : 1) * sizeof(int32_t));
    int32_t* ridx = (int32_t*)malloc((size_t)(g_nref ? g_nref : 1) * sizeof(int32_t));
    if (acnt && rcnt && aoff && roff && apos && rpos && aidx && ridx) {
        for (int32_t i = 0; i < g_nattr; ++i) acnt[g_attr[i].owner]++;
        for (int32_t i = 0; i < g_nref; ++i) rcnt[g_ref[i].owner]++;
        aoff[0] = 0; roff[0] = 0;
        for (int32_t d = 0; d < g_ndesc; ++d) {
            aoff[d + 1] = aoff[d] + acnt[d];
            roff[d + 1] = roff[d] + rcnt[d];
        }
        memcpy(apos, aoff, ((size_t)g_ndesc + 1) * sizeof(int32_t));
        memcpy(rpos, roff, ((size_t)g_ndesc + 1) * sizeof(int32_t));
        for (int32_t i = 0; i < g_nattr; ++i) aidx[apos[g_attr[i].owner]++] = i;
        for (int32_t i = 0; i < g_nref; ++i) ridx[rpos[g_ref[i].owner]++] = i;
    }
    for (int32_t i = 0; i < g_ndesc; ++i) {
        if (!in_window(i)) continue;
        DescRec* d = &g_desc[i];
        if (!first_desc) fprintf(f, ",\n");
        first_desc = 0;
        fprintf(f, "    {\"id\": %llu, \"type\": %d, \"finalized\": %d, "
                   "\"destroyed\": %d, \"cseq\": %llu, \"fseq\": %llu, \"attrs\": [",
                (unsigned long long)d->id, d->type, d->finalized, d->destroyed,
                (unsigned long long)d->cseq, (unsigned long long)d->fseq);
        for (int32_t k = aoff[i]; k < aoff[i + 1]; ++k) {
            AttrRec* a = &g_attr[aidx[k]];
            if (k > aoff[i]) fputs(", ", f);
            fprintf(f, "{\"attr\": %d, \"type\": %d, \"count\": %lld, \"seq\": %lld",
                    a->attr, a->type, (long long)a->count, (long long)a->seq);
            if (a->nval > 0) {
                fputs(", \"val\": ", f);
                json_i64_array(f, a->val, a->nval);
            }
            fputc('}', f);
        }
        fputs("], \"refs\": [", f);
        for (int32_t k = roff[i]; k < roff[i + 1]; ++k) {
            RefRec* r = &g_ref[ridx[k]];
            if (k > roff[i]) fputs(", ", f);
            fprintf(f, "{\"attr\": %d, \"target\": %llu}", r->attr,
                    (unsigned long long)r->target);
        }
        fputs("]}", f);
    }
    fprintf(f, "\n  ],\n");
    free(acnt); free(rcnt); free(aoff); free(roff); free(apos); free(rpos);
    free(aidx); free(ridx);

    /* 与 merge_callgraph.py 兼容的 symbols 数组（便于交叉验证计数） */
    fprintf(f, "  \"symbols\": [\n");
    for (int i = 0; i < IDX_COUNT; ++i) {
        fprintf(f, "    {\"library\": \"cudnn\", \"soname\": \"libcudnn.so.9\", "
                   "\"symbol\": \"%s\", \"calls\": %llu, \"fails\": %llu, "
                   "\"resolved\": %s, \"resolved_path\": \"%s\"}%s\n",
                k_names[i], (unsigned long long)g_calls[i],
                (unsigned long long)g_fail[i],
                g_resolve_src[i][0] && strcmp(g_resolve_src[i], "unresolved") ? "true" : "false",
                g_resolve_path[i], (i + 1 < IDX_COUNT) ? "," : "");
    }
    fprintf(f, "  ]\n");
    fprintf(f, "}\n");
    fclose(f);
    pthread_mutex_unlock(&g_lock);
    return 0;
}

/* -------------------------------------------------------------------------- */
/* 拦截实现                                                                    */
/* -------------------------------------------------------------------------- */
/* 计数在**调用前**记（保证「调用次数」不受真实实现失败影响），
 * 返回码在**调用后**记（此时才知道真实结果）。 */
static void count_call(int idx) {
    g_calls[idx]++;
}

static void record_status(int idx, cudnnStatus_t st) {
    if (st != CUDNN_STATUS_SUCCESS) {
        g_fail[idx]++;
        int c = (int)st;
        if (c < 0) c = 0;
        if (c > 7) c = 7;
        g_status_code[idx][c]++;
    } else {
        g_status_code[idx][0]++;
    }
}

cudnnStatus_t cudnnBackendCreateDescriptor(cudnnBackendDescriptorType_t descriptorType,
                                            cudnnBackendDescriptor_t* descriptor) {
    /* 递归重入（官方壳库内部又调了我们）：直接走子库兜底，不再记录 */
    if (g_in_trampoline) {
        void* raw = get_real(IDX_CREATE, k_names[IDX_CREATE]);
        if (!raw) return CUDNN_STATUS_INTERNAL_ERROR;
        return ((fn_create_t)raw)(descriptorType, descriptor);
    }
    g_in_trampoline = 1;

    void* raw = get_real(IDX_CREATE, k_names[IDX_CREATE]);
    cudnnStatus_t st = CUDNN_STATUS_INTERNAL_ERROR;
    if (raw) {
        pthread_mutex_lock(&g_lock);
        count_call(IDX_CREATE);
        pthread_mutex_unlock(&g_lock);
        g_inside_real = 1;
        st = ((fn_create_t)raw)(descriptorType, descriptor);
        g_inside_real = 0;
        pthread_mutex_lock(&g_lock);
        record_status(IDX_CREATE, st);
        if (st == CUDNN_STATUS_SUCCESS && descriptor && *descriptor) {
            type_hist_add((int32_t)descriptorType);
            /* 句柄会被官方复用 → 每一次 Create 都是**新一代**描述符 → 永远新建记录 */
            desc_register(*descriptor, (int32_t)descriptorType);
        }
        pthread_mutex_unlock(&g_lock);
    } else {
        pthread_mutex_lock(&g_lock);
        count_call(IDX_CREATE);
        record_status(IDX_CREATE, CUDNN_STATUS_INTERNAL_ERROR);
        pthread_mutex_unlock(&g_lock);
    }
    g_in_trampoline = 0;
    return st;
}

cudnnStatus_t cudnnBackendDestroyDescriptor(cudnnBackendDescriptor_t descriptor) {
    if (g_in_trampoline) {
        void* raw = get_real(IDX_DESTROY, k_names[IDX_DESTROY]);
        if (!raw) return CUDNN_STATUS_INTERNAL_ERROR;
        return ((fn_destroy_t)raw)(descriptor);
    }
    g_in_trampoline = 1;
    void* raw = get_real(IDX_DESTROY, k_names[IDX_DESTROY]);
    cudnnStatus_t st = CUDNN_STATUS_INTERNAL_ERROR;
    if (raw) {
        pthread_mutex_lock(&g_lock);
        count_call(IDX_DESTROY);
        pthread_mutex_unlock(&g_lock);
        g_inside_real = 1;
        st = ((fn_destroy_t)raw)(descriptor);
        g_inside_real = 0;
        pthread_mutex_lock(&g_lock);
        record_status(IDX_DESTROY, st);
        DescRec* d = desc_find(descriptor);
        if (d) d->destroyed = 1;
        pthread_mutex_unlock(&g_lock);
    } else {
        pthread_mutex_lock(&g_lock);
        count_call(IDX_DESTROY);
        record_status(IDX_DESTROY, CUDNN_STATUS_INTERNAL_ERROR);
        pthread_mutex_unlock(&g_lock);
    }
    g_in_trampoline = 0;
    return st;
}

cudnnStatus_t cudnnBackendFinalize(cudnnBackendDescriptor_t descriptor) {
    if (g_in_trampoline) {
        void* raw = get_real(IDX_FINALIZE, k_names[IDX_FINALIZE]);
        if (!raw) return CUDNN_STATUS_INTERNAL_ERROR;
        return ((fn_finalize_t)raw)(descriptor);
    }
    g_in_trampoline = 1;
    void* raw = get_real(IDX_FINALIZE, k_names[IDX_FINALIZE]);
    cudnnStatus_t st = CUDNN_STATUS_INTERNAL_ERROR;
    if (raw) {
        pthread_mutex_lock(&g_lock);
        count_call(IDX_FINALIZE);
        pthread_mutex_unlock(&g_lock);
        g_inside_real = 1;
        st = ((fn_finalize_t)raw)(descriptor);
        g_inside_real = 0;
        pthread_mutex_lock(&g_lock);
        record_status(IDX_FINALIZE, st);
        if (st == CUDNN_STATUS_SUCCESS) {
            DescRec* d = desc_find(descriptor);
            if (d && !d->finalized) { d->finalized = 1; d->fseq = ++g_seq; }
        }
        pthread_mutex_unlock(&g_lock);
    } else {
        pthread_mutex_lock(&g_lock);
        count_call(IDX_FINALIZE);
        record_status(IDX_FINALIZE, CUDNN_STATUS_INTERNAL_ERROR);
        pthread_mutex_unlock(&g_lock);
    }
    g_in_trampoline = 0;
    return st;
}

cudnnStatus_t cudnnBackendSetAttribute(cudnnBackendDescriptor_t descriptor,
                                        cudnnBackendAttributeName_t attributeName,
                                        cudnnBackendAttributeType_t attributeType,
                                        int64_t elementCount,
                                        const void* arrayOfElements) {
    if (g_in_trampoline) {
        void* raw = get_real(IDX_SET, k_names[IDX_SET]);
        if (!raw) return CUDNN_STATUS_INTERNAL_ERROR;
        return ((fn_set_t)raw)(descriptor, attributeName, attributeType, elementCount,
                               arrayOfElements);
    }
    g_in_trampoline = 1;
    void* raw = get_real(IDX_SET, k_names[IDX_SET]);
    cudnnStatus_t st = CUDNN_STATUS_INTERNAL_ERROR;
    if (raw) {
        pthread_mutex_lock(&g_lock);
        count_call(IDX_SET);
        pthread_mutex_unlock(&g_lock);
        g_inside_real = 1;
        st = ((fn_set_t)raw)(descriptor, attributeName, attributeType, elementCount,
                             arrayOfElements);
        g_inside_real = 0;
        /* 记录放在真实调用**之后**：调用方的缓冲在调用返回前一直有效，
         * 这样拿到的返回码才是真实结果。 */
        pthread_mutex_lock(&g_lock);
        record_status(IDX_SET, st);
        DescRec* d = desc_find(descriptor);
        if (d) {
            attr_hist_add(d->type, (int32_t)attributeName, (int32_t)attributeType,
                          elementCount);
            /* KNOB_CHOICE / KNOB_INFO 只是「引擎调优旋钮」的记账本，
             * 数量巨大（TF 一次运行 43688 个）且与「卷积要算什么」无关
             * → 只进直方图，不进逐描述符明细（省内存）。 */
            if (d->type != CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR
                && d->type != CUDNN_BACKEND_KNOB_INFO_DESCRIPTOR
                && g_nattr < MAX_ATTRS) {
                AttrRec* a = &g_attr[g_nattr++];
                a->attr = (int32_t)attributeName;
                a->type = (int32_t)attributeType;
                a->count = elementCount;
                a->nval = 0;
                a->owner = (int32_t)(d - g_desc);
                a->seq = ++g_seq;
                d->attr_count++;
                if (attributeType == CUDNN_TYPE_BACKEND_DESCRIPTOR && arrayOfElements
                    && elementCount > 0 && elementCount <= MAX_REFS_PER_ATTR) {
                    const void* const* hs = (const void* const*)arrayOfElements;
                    for (int64_t i = 0; i < elementCount; ++i) {
                        DescRec* t = desc_find((void*)hs[i]);
                        if (t) add_ref(d, (int32_t)attributeName, t->id);
                    }
                } else {
                    capture_values(a, arrayOfElements);
                }
            }
        }
        pthread_mutex_unlock(&g_lock);
    } else {
        pthread_mutex_lock(&g_lock);
        count_call(IDX_SET);
        record_status(IDX_SET, CUDNN_STATUS_INTERNAL_ERROR);
        pthread_mutex_unlock(&g_lock);
    }
    g_in_trampoline = 0;
    return st;
}

cudnnStatus_t cudnnBackendGetAttribute(cudnnBackendDescriptor_t const descriptor,
                                       cudnnBackendAttributeName_t attributeName,
                                       cudnnBackendAttributeType_t attributeType,
                                       int64_t requestedElementCount,
                                       int64_t* elementCount,
                                       void* arrayOfElements) {
    if (g_in_trampoline) {
        void* raw = get_real(IDX_GET, k_names[IDX_GET]);
        if (!raw) return CUDNN_STATUS_INTERNAL_ERROR;
        return ((fn_get_t)raw)(descriptor, attributeName, attributeType,
                               requestedElementCount, elementCount, arrayOfElements);
    }
    g_in_trampoline = 1;
    void* raw = get_real(IDX_GET, k_names[IDX_GET]);
    cudnnStatus_t st = CUDNN_STATUS_INTERNAL_ERROR;
    if (raw) {
        pthread_mutex_lock(&g_lock);
        count_call(IDX_GET);
        pthread_mutex_unlock(&g_lock);
        g_inside_real = 1;
        st = ((fn_get_t)raw)(descriptor, attributeName, attributeType,
                             requestedElementCount, elementCount, arrayOfElements);
        g_inside_real = 0;
        pthread_mutex_lock(&g_lock);
        record_status(IDX_GET, st);
        DescRec* d = desc_find(descriptor);
        if (d) {
            attr_hist_add_get(d->type, (int32_t)attributeName, (int32_t)attributeType,
                              requestedElementCount);
            if (d->type != CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR
                && d->type != CUDNN_BACKEND_KNOB_INFO_DESCRIPTOR
                && g_nattr < MAX_ATTRS) {
                AttrRec* a = &g_attr[g_nattr++];
                a->attr = (int32_t)attributeName;
                a->type = (int32_t)attributeType;
                a->count = requestedElementCount;
                a->nval = 0;
                a->owner = (int32_t)(d - g_desc);
                a->seq = ++g_seq;
                d->attr_count++;
                if (st == CUDNN_STATUS_SUCCESS && attributeType == CUDNN_TYPE_BACKEND_DESCRIPTOR
                    && arrayOfElements && elementCount && *elementCount > 0
                    && *elementCount <= MAX_REFS_PER_ATTR) {
                    const void* const* hs = (const void* const*)arrayOfElements;
                    for (int64_t i = 0; i < *elementCount; ++i) {
                        DescRec* t = desc_find((void*)hs[i]);
                        if (t) add_ref(d, (int32_t)attributeName, t->id);
                    }
                } else if (st == CUDNN_STATUS_SUCCESS) {
                    int64_t got = elementCount ? *elementCount : requestedElementCount;
                    if (got > requestedElementCount) got = requestedElementCount;
                    a->count = got;
                    capture_values(a, arrayOfElements);
                }
            }
        }
        pthread_mutex_unlock(&g_lock);
    } else {
        pthread_mutex_lock(&g_lock);
        count_call(IDX_GET);
        record_status(IDX_GET, CUDNN_STATUS_INTERNAL_ERROR);
        pthread_mutex_unlock(&g_lock);
    }
    g_in_trampoline = 0;
    return st;
}

cudnnStatus_t cudnnBackendExecute(cudnnHandle_t handle,
                                   cudnnBackendDescriptor_t executionPlan,
                                   cudnnBackendDescriptor_t variantPack) {
    if (g_in_trampoline) {
        void* raw = get_real(IDX_EXECUTE, k_names[IDX_EXECUTE]);
        if (!raw) return CUDNN_STATUS_INTERNAL_ERROR;
        return ((fn_execute_t)raw)(handle, executionPlan, variantPack);
    }
    g_in_trampoline = 1;
    void* raw = get_real(IDX_EXECUTE, k_names[IDX_EXECUTE]);
    cudnnStatus_t st = CUDNN_STATUS_INTERNAL_ERROR;
    if (raw) {
        pthread_mutex_lock(&g_lock);
        count_call(IDX_EXECUTE);
        pthread_mutex_unlock(&g_lock);
        g_inside_real = 1;
        st = ((fn_execute_t)raw)(handle, executionPlan, variantPack);
        g_inside_real = 0;
        pthread_mutex_lock(&g_lock);
        record_status(IDX_EXECUTE, st);
        if (g_nexec < MAX_EXECUTES) {
            ExecRec* e = &g_exec[g_nexec++];
            e->seq = ++g_seq;
            e->plan = 0;
            e->variant_pack = 0;
            e->ndesc_before = (uint64_t)g_ndesc;
            e->status = (int32_t)st;
            DescRec* p = desc_find(executionPlan);
            if (p) e->plan = p->id;
            DescRec* v = desc_find(variantPack);
            if (v) e->variant_pack = v->id;
        }
        pthread_mutex_unlock(&g_lock);
    } else {
        pthread_mutex_lock(&g_lock);
        count_call(IDX_EXECUTE);
        record_status(IDX_EXECUTE, CUDNN_STATUS_INTERNAL_ERROR);
        pthread_mutex_unlock(&g_lock);
    }
    g_in_trampoline = 0;
    return st;
}

/* -------------------------------------------------------------------------- */
/* dlsym 拦截（TF / JAX(XLA) 走 dlopen+dlsym 取 CUDA/cuDNN 入口）                 */
/*                                                                            */
/* PyTorch 走的是 NEEDED 链接路径（不需要 dlsym 拦截）；                        */
/* 用 -DPROBE_NO_DLSYM 可以在编译期关掉它（用于对照实验）。                      */
/* -------------------------------------------------------------------------- */
#ifndef PROBE_NO_DLSYM
void* dlsym(void* handle, const char* name) {
    ensure_real_dlsym();
    if (!g_real_dlsym) return NULL;
    /* 解析真实实现时、或正在调用官方真实实现时 → 一律放行（防递归） */
    const char* nm = name;   /* 局部副本：glibc 把 name 标成 nonnull，直接比会告警 */
    if (nm && !g_in_resolver && !g_inside_real && !g_in_trampoline) {
        for (int i = 0; i < IDX_COUNT; ++i) {
            if (strcmp(nm, k_names[i]) == 0) {
                g_caller_handle[i] = handle;
                g_caller_gen[i]++;
                g_caller_seen[i] = 1;
                switch (i) {
                    case IDX_CREATE:   return (void*)&cudnnBackendCreateDescriptor;
                    case IDX_DESTROY:  return (void*)&cudnnBackendDestroyDescriptor;
                    case IDX_FINALIZE: return (void*)&cudnnBackendFinalize;
                    case IDX_SET:      return (void*)&cudnnBackendSetAttribute;
                    case IDX_GET:      return (void*)&cudnnBackendGetAttribute;
                    case IDX_EXECUTE:  return (void*)&cudnnBackendExecute;
                    default: break;
                }
            }
        }
    }
    return g_real_dlsym(handle, name);
}
#endif /* PROBE_NO_DLSYM */

/* -------------------------------------------------------------------------- */
/* 对外接口（与 tools/callgraph 拦截器同名 → 现有 model_runner 可直接复用）      */
/* -------------------------------------------------------------------------- */
int opencuda_callgraph_dump(const char* path) {
    if (!path || !*path) return 1;
    return dump_json(path);
}

void opencuda_callgraph_reset(void) {
    /* 计数清零（与 tools/callgraph 拦截器同名，语义一致） */
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < IDX_COUNT; ++i) {
        g_calls[i] = 0; g_fail[i] = 0;
        for (int c = 0; c < 8; ++c) g_status_code[i][c] = 0;
    }
    pthread_mutex_unlock(&g_lock);
}

static void probe_init(void) {
    pthread_mutexattr_init(&g_lock_attr);
    pthread_mutexattr_settype(&g_lock_attr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&g_lock, &g_lock_attr);
    hash_init();
    const char* w = getenv("OPENCUDA_CUDNN_WINDOW");
    if (w && *w) { int v = atoi(w); if (v > 0) g_window = v; }
    const char* n = getenv("OPENCUDA_CUDNN_WINDOWS");
    if (n && *n) { int v = atoi(n); if (v > 0) g_windows = v; }
}

__attribute__((constructor)) static void probe_ctor(void) {
    probe_init();
}

__attribute__((destructor)) static void probe_dtor(void) {
    const char* p = getenv("OPENCUDA_CALLGRAPH_OUT");
    if (p && *p) dump_json(p);
}
