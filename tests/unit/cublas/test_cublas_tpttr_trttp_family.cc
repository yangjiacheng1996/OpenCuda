// OpenCuda · 单元测试 · tpttr/trttp 三角 packed↔full 转换族（SA-0136）
//
// 任务：T-cublas-v1-l3-smallconv · SA-0136（阶段 3 批 12：{S,D,C,Z}tpttr +
// {S,D,C,Z}trttp 8 符号）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   SA-0136 给 8 个 W 符号加强定义（本地 = 新内核 tpttr_trttp_kernel.cu：
//   H0 packed 布局纯搬运）：
//   → **逐位**（转换族 = 纯搬运，探针证实 → SA-0135 标杆水位线）：
//     4 类型 × 2 uplo × n{1,2,5} × lda{n,n+2} × tpttr/trttp：
//     产物 vs 官方**逐位**（整缓冲，含非三角/padding sentinel 区）+
//     产物 vs CPU 参照**逐位** + 跨运行逐位自洽 + 钩子 Δ。
//   → **写域纪律**：tpttr 只写 uplo 三角；非 uplo 三角与 lda padding 原样保留
//     （sentinel 0xA5 探针）；trttp 只读 uplo 三角。
//   → **round-trip 互逆**：trttp(tpttr(A)) uplo 三角 ≡ A；tpttr(trttp(p)) ≡ p
//     （4 类型 × 2 uplo 逐位）。
//   → **in-place（hybrid）**：官方支持 A==AP；本内核不表达混叠 → overlap 拒绝
//     转发 → 产物（转发官方）vs 官方（独立缓冲 in-place）逐位一致 + 计数。
//   → 退化路由（官方健康 → 转发 + 计数 + rc 一致 + local 不动）：
//     n0（rc=0）/nNeg（rc=7）/uploFull+uplo7（rc=7）/ldaSmall（rc=7）。
//   → NULL handle：rc=1 不崩不毒化（null_handle 探针）。
//   → **NULL 数据指针不进本文件**（官方 rc=0 但毒化 create —— null_* 探针
//     reclean=1；§9.2.1#3 + 红线 D；隔离探针承担）。
//   → binding：8 符号在产物 .dynsym 全部 STB_GLOBAL + defined（W→T 证明）；
//     4 个 bdmm 维持 STB_WEAK 名称级蹦床（EP 出口，证据链见 SA-0136 报告）。
//   → 计数行为：reset 全清零（两操作用一套清）；9 条枚举名字 + 顺序钉死（含越界）。
//
// ── 硬规矩对照（§9.2.1 + 历批坑）──────────────────────────────────────────────
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁；
//   * BLAS 向量永远设备缓冲；读回缓冲 ≤ 分配宽度（坑#3）；
//   * **产物/官方装置各自独立缓冲**（SA-0133 坑#5/#6）；
//   * 自洽重跑前**显式重传输入/输出 sentinel**（SA-0134 坑#1）；
//   * **测试用本批符号**（坑#4）；dlsym name = 真符号名（坑#9/SA-0118 坑#8）；
//   * 函数指针 typedef 宏 `(*)args` 不带外层括号（SA-0119 坑#5）；
//   * 纯搬运 → 字节级比较（NaN 陷阱免疫 —— 转换族无算术，但 sentinel/未定义区
//     判定仍字节级，红线 E）。

#include <cublas_api.h>
#include <cuda.h>

#include <dlfcn.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "common/common_path.h"
#include "cublaslt/cublas_test_support.h"
#include "kernels/cuda_driver_test_support.h"
#include "libcudart/cublas/cublas_tpttr_trttp_stats.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::kCublasSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::cublas_test::OpenRenamedCopy;
using opencuda::cublas_test::QueryDynamicSymbol;
using opencuda::cublas_test::SymbolBinding;
using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;

constexpr int kTTReasonCount = opencuda::cublas::kTpttrTrttpRejectReasonCount;
using opencuda::cublas::kTpttrTrttpRejectNullHandle;
using opencuda::cublas::kTpttrTrttpRejectNullPointer;
using opencuda::cublas::kTpttrTrttpRejectUploInvalid;
using opencuda::cublas::kTpttrTrttpRejectShapeNonPositive;
using opencuda::cublas::kTpttrTrttpRejectLeadingDim;
using opencuda::cublas::kTpttrTrttpRejectDimTooLarge;
using opencuda::cublas::kTpttrTrttpRejectOverlap;
using opencuda::cublas::kTpttrTrttpRejectStream;
using opencuda::cublas::kTpttrTrttpRejectDriverLaunch;

// ── 产物 / 官方裸符号 ─────────────────────────────────────────────────────────
std::string ExecutableDir() {
  char buffer[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
  if (n <= 0) return std::string();
  buffer[n] = '\0';
  const std::string path(buffer);
  const size_t slash = path.find_last_of('/');
  if (slash == std::string::npos) return std::string();
  return path.substr(0, slash);
}
std::string ProductPath() {
  const std::string dir = ExecutableDir();
  return dir.empty() ? std::string() : dir + "/libcublas.so.13";
}
void* ProductHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    const std::string path = ProductPath();
    if (!path.empty() && opencuda::common::FileExists(path))
      handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}
void* ProdSym(const char* name) {
  void* h = ProductHandle();
  return h ? dlsym(h, name) : nullptr;
}
void* OffSym(const char* name) {
  void* h = OpenRenamedCopy(kCublasSoname);
  return h ? dlsym(h, name) : nullptr;
}

// ── handle 管理 ────────────────────────────────────────────────────────────────
using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);
CreateFn OffCreate() { return OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2"); }
DestroyFn OffDestroy() { return OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2"); }

// ── 钩子 + 快照（两操作各自一套 —— 惯例申报见 cublas_tpttr_trttp_stats.h）──────
using CountFn = unsigned long long (*)(int);
using TotalFn = unsigned long long (*)(void);
using ResetFn = void (*)(void);

struct TpttrTrttpHooks {
  CountFn tpttr_reject = nullptr;
  CountFn trttp_reject = nullptr;
  TotalFn tpttr_local = nullptr;
  TotalFn tpttr_s = nullptr, tpttr_d = nullptr, tpttr_c = nullptr, tpttr_z = nullptr;
  TotalFn trttp_local = nullptr;
  TotalFn trttp_s = nullptr, trttp_d = nullptr, trttp_c = nullptr, trttp_z = nullptr;
  ResetFn tpttr_reset = nullptr;
  ResetFn trttp_reset = nullptr;
};
struct TpttrTrttpSnapshot {
  unsigned long long tpttr_local = 0;
  unsigned long long tpttr_s = 0, tpttr_d = 0, tpttr_c = 0, tpttr_z = 0;
  unsigned long long trttp_local = 0;
  unsigned long long trttp_s = 0, trttp_d = 0, trttp_c = 0, trttp_z = 0;
  std::vector<unsigned long long> reject;
};

bool ResolveTpttrTrttpHooks(TpttrTrttpHooks* h, std::string* err) {
  h->tpttr_reject = (CountFn)ProdSym("opencuda_cublas_tpttr_reject_count");
  h->trttp_reject = (CountFn)ProdSym("opencuda_cublas_trttp_reject_count");
  h->tpttr_local = (TotalFn)ProdSym("opencuda_cublas_tpttr_local_count");
  h->tpttr_s = (TotalFn)ProdSym("opencuda_cublas_tpttr_s_local_count");
  h->tpttr_d = (TotalFn)ProdSym("opencuda_cublas_tpttr_d_local_count");
  h->tpttr_c = (TotalFn)ProdSym("opencuda_cublas_tpttr_c_local_count");
  h->tpttr_z = (TotalFn)ProdSym("opencuda_cublas_tpttr_z_local_count");
  h->trttp_local = (TotalFn)ProdSym("opencuda_cublas_trttp_local_count");
  h->trttp_s = (TotalFn)ProdSym("opencuda_cublas_trttp_s_local_count");
  h->trttp_d = (TotalFn)ProdSym("opencuda_cublas_trttp_d_local_count");
  h->trttp_c = (TotalFn)ProdSym("opencuda_cublas_trttp_c_local_count");
  h->trttp_z = (TotalFn)ProdSym("opencuda_cublas_trttp_z_local_count");
  h->tpttr_reset = (ResetFn)ProdSym("opencuda_cublas_tpttr_admit_reset_stats");
  h->trttp_reset = (ResetFn)ProdSym("opencuda_cublas_trttp_admit_reset_stats");
  if (!h->tpttr_reject || !h->trttp_reject || !h->tpttr_local || !h->tpttr_s || !h->tpttr_d ||
      !h->tpttr_c || !h->tpttr_z || !h->trttp_local || !h->trttp_s || !h->trttp_d ||
      !h->trttp_c || !h->trttp_z || !h->tpttr_reset || !h->trttp_reset) {
    *err = "产物里缺少 tpttr/trttp 族强定义或钩子";
    return false;
  }
  return true;
}

TpttrTrttpSnapshot SnapshotHooks(const TpttrTrttpHooks& h) {
  TpttrTrttpSnapshot snap;
  snap.tpttr_local = h.tpttr_local();
  snap.tpttr_s = h.tpttr_s();
  snap.tpttr_d = h.tpttr_d();
  snap.tpttr_c = h.tpttr_c();
  snap.tpttr_z = h.tpttr_z();
  snap.trttp_local = h.trttp_local();
  snap.trttp_s = h.trttp_s();
  snap.trttp_d = h.trttp_d();
  snap.trttp_c = h.trttp_c();
  snap.trttp_z = h.trttp_z();
  snap.reject.resize(static_cast<size_t>(kTTReasonCount), 0);
  for (int i = 0; i < kTTReasonCount; ++i) {
    snap.reject[static_cast<size_t>(i)] = h.tpttr_reject(i);
  }
  return snap;
}

// 场景 A/B 双验的 guard：产物 / 改名副本 / 上下文 / 钩子任一缺失 → SKIP（不 FAIL）。
bool GpuPrerequisites(TpttrTrttpHooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveTpttrTrttpHooks(h, err);
}

// ── 设备缓冲 RAII（DriverApi；Get 拒绝超量读回 —— 坑#3）──────────────────────────
struct DevBuf {
  CUdeviceptr ptr = 0;
  size_t bytes = 0;
  bool Put(const void* host, size_t n) {
    Free();
    const DriverApi& api = GetDriver();
    if (api.mem_alloc_v2(&ptr, n) != CUDA_SUCCESS) return false;
    bytes = n;
    return api.memcpy_htod_v2(ptr, host, n) == CUDA_SUCCESS;
  }
  bool Upload(const void* host, size_t n) {
    return n <= bytes && GetDriver().memcpy_htod_v2(ptr, host, n) == CUDA_SUCCESS;
  }
  bool Get(void* host, size_t n) const {
    return n <= bytes && GetDriver().memcpy_dtoh_v2(host, ptr, n) == CUDA_SUCCESS;
  }
  void Free() {
    if (ptr) { GetDriver().mem_free_v2(ptr); ptr = 0; }
    bytes = 0;
  }
  ~DevBuf() { Free(); }
};

void SyncDefault() { GetDriver().stream_synchronize(nullptr); }

inline const void* DPc(CUdeviceptr p) {
  return reinterpret_cast<const void*>(static_cast<uintptr_t>(p));
}
inline void* DPw(CUdeviceptr p) { return reinterpret_cast<void*>(static_cast<uintptr_t>(p)); }

// ── 类型标签（0=S / 1=D / 2=C / 3=Z）─────────────────────────────────────────────
enum ConvType { kST = 0, kDT = 1, kCT = 2, kZT = 3 };
inline int TypeElemSize(ConvType t) { return t == kST ? 4 : t == kDT ? 8 : t == kCT ? 8 : 16; }
inline const char* TypeName(ConvType t) {
  return t == kST ? "S" : t == kDT ? "D" : t == kCT ? "C" : "Z";
}

// 把「元素编号 code」编码成该类型的可判别字节（不同 code 字节不同；复数 = 两个
// 有限分量）。纯搬运族 → 全程字节级比较（NaN 陷阱免疫，但 sentinel 判定仍字节级）。
inline std::vector<char> Encode(ConvType t, int code) {
  std::vector<char> out((size_t)TypeElemSize(t), 0);
  const double c = static_cast<double>(code);
  if (t == kST) {
    const float v = static_cast<float>(1.25 + 0.125 * c);
    std::memcpy(out.data(), &v, 4);
  } else if (t == kDT) {
    const double v = 1.25 + 0.125 * c;
    std::memcpy(out.data(), &v, 8);
  } else if (t == kCT) {
    cuComplex v;
    v.x = static_cast<float>(1.25 + 0.125 * c);
    v.y = static_cast<float>(-0.375 - 0.0625 * c);
    std::memcpy(out.data(), &v, 8);
  } else {
    cuDoubleComplex v;
    v.x = 1.25 + 0.125 * c;
    v.y = -0.375 - 0.0625 * c;
    std::memcpy(out.data(), &v, 16);
  }
  return out;
}

// ── packed 布局 H0（SA-0134/0135 同款；本批 layout 探针独立重验）──────────────────
inline int SlotH0(int i, int j, int n, int uplo) {
  if (uplo == 0) {  // L：存 i>=j
    if (i < j) return -1;
    return i + j * (2 * n - j - 1) / 2;
  }
  if (i > j) return -1;  // U：存 i<=j
  return j * (j + 1) / 2 + i;
}

inline std::vector<char> MakePacked(ConvType t, int n, int uplo, int code0) {
  const int slots = n * (n + 1) / 2;
  const int es = TypeElemSize(t);
  std::vector<char> out((size_t)slots * es, 0);
  int code = code0;
  for (int j = 0; j < n; ++j) {
    for (int i = (uplo == 0 ? j : 0); i < (uplo == 0 ? n : j + 1); ++i) {
      const int slot = SlotH0(i, j, n, uplo);
      const std::vector<char> e = Encode(t, code++);
      std::memcpy(out.data() + (size_t)slot * es, e.data(), e.size());
    }
  }
  return out;
}

// 完整列主序矩阵：n 列 × lda 行存储；每列前 n 行有效，rows n..lda-1 是 padding。
// padding 也填可判别模式（审计官方/内核是否越界读/写）。
inline std::vector<char> MakeFull(ConvType t, int n, int lda, int code0) {
  const int es = TypeElemSize(t);
  std::vector<char> out((size_t)n * lda * es, 0);
  int code = code0;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < lda; ++i) {
      const std::vector<char> e = Encode(t, code++);
      std::memcpy(out.data() + ((size_t)i + (size_t)j * lda) * es, e.data(), e.size());
    }
  }
  return out;
}

inline std::vector<char> MakeSentinel(ConvType t, size_t elems, unsigned char byte) {
  return std::vector<char>((size_t)elems * TypeElemSize(t), static_cast<char>(byte));
}

// ── 被测符号函数指针 typedef（⚠ `(*)args` 不带外层括号 —— SA-0119 坑#5）──────────
using StpttrFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const float*, float*, int);
using DtpttrFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const double*, double*, int);
using CtpttrFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuComplex*, cuComplex*, int);
using ZtpttrFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuDoubleComplex*, cuDoubleComplex*, int);
using StrttpFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const float*, int, float*);
using DtrttpFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const double*, int, double*);
using CtrttpFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuComplex*, int, cuComplex*);
using ZtrttpFn = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t, int, const cuDoubleComplex*, int, cuDoubleComplex*);

inline cublasFillMode_t UploOf(int u) {
  return u == 0 ? CUBLAS_FILL_MODE_LOWER : CUBLAS_FILL_MODE_UPPER;
}

inline std::string TpttrSymbolName(ConvType t) {
  return std::string("cublas") + TypeName(t) + "tpttr";
}
inline std::string TrttpSymbolName(ConvType t) {
  return std::string("cublas") + TypeName(t) + "trttp";
}

// ── 调用分派（fn = ProdSym/OffSym 的 void*；按类型 cast 成对应签名）───────────────
inline cublasStatus_t CallTpttr(ConvType t, void* fn, cublasHandle_t h, int uplo, int n,
                                const void* AP, void* A, int lda) {
  if (t == kST)
    return ((StpttrFn)fn)(h, UploOf(uplo), n, (const float*)AP, (float*)A, lda);
  if (t == kDT)
    return ((DtpttrFn)fn)(h, UploOf(uplo), n, (const double*)AP, (double*)A, lda);
  if (t == kCT)
    return ((CtpttrFn)fn)(h, UploOf(uplo), n, (const cuComplex*)AP, (cuComplex*)A, lda);
  return ((ZtpttrFn)fn)(h, UploOf(uplo), n, (const cuDoubleComplex*)AP, (cuDoubleComplex*)A, lda);
}
inline cublasStatus_t CallTrttp(ConvType t, void* fn, cublasHandle_t h, int uplo, int n,
                                const void* A, int lda, void* AP) {
  if (t == kST)
    return ((StrttpFn)fn)(h, UploOf(uplo), n, (const float*)A, lda, (float*)AP);
  if (t == kDT)
    return ((DtrttpFn)fn)(h, UploOf(uplo), n, (const double*)A, lda, (double*)AP);
  if (t == kCT)
    return ((CtrttpFn)fn)(h, UploOf(uplo), n, (const cuComplex*)A, lda, (cuComplex*)AP);
  return ((ZtrttpFn)fn)(h, UploOf(uplo), n, (const cuDoubleComplex*)A, lda, (cuDoubleComplex*)AP);
}

// ── tpttr 逐位 runner（返回产物调用次数 = 2：数值 + 自洽）─────────────────────────
// packed 输入 + full 输出预填 sentinel。产物 vs 官方逐位（整缓冲）+ vs CPU 参照
// 逐位 + 跨运行逐位自洽（重传输入 + sentinel 输出）。产物/官方输出各自独立缓冲。
int RunTpttrCase(cublasHandle_t h, ConvType t, int uplo, int n, int lda, int code0,
                 int* failures) {
  const int es = TypeElemSize(t);
  const int full_elems = n * lda;
  const std::vector<char> packed = MakePacked(t, n, uplo, code0);
  const std::vector<char> sentinel = MakeSentinel(t, full_elems, 0xA5);
  // CPU 参照：sentinel 之上，uplo 三角 = packed[slot]。
  std::vector<char> ref = sentinel;
  for (int j = 0; j < n; ++j)
    for (int i = (uplo == 0 ? j : 0); i < (uplo == 0 ? n : j + 1); ++i) {
      const int slot = SlotH0(i, j, n, uplo);
      const int dst = i + j * lda;
      std::memcpy(ref.data() + (size_t)dst * es, packed.data() + (size_t)slot * es, es);
    }
  DevBuf pb, pp, po;
  if (!pb.Put(packed.data(), packed.size()) || !pp.Put(sentinel.data(), sentinel.size()) ||
      !po.Put(sentinel.data(), sentinel.size())) {
    ++*failures;
    std::fprintf(stderr, "    [tpttr %s] 设备缓冲建败\n", TypeName(t));
    return 0;
  }
  const std::string sname = TpttrSymbolName(t);
  void* prod_fn = ProdSym(sname.c_str());
  void* off_fn = OffSym(sname.c_str());
  if (prod_fn == nullptr || off_fn == nullptr) {
    ++*failures;
    std::fprintf(stderr, "    [tpttr %s] 符号缺失 prod=%p off=%p\n", TypeName(t), prod_fn, off_fn);
    return 0;
  }
  const cublasStatus_t rc_p = CallTpttr(t, prod_fn, h, uplo, n, DPc(pb.ptr), DPw(pp.ptr), lda);
  SyncDefault();
  const cublasStatus_t rc_o = CallTpttr(t, off_fn, h, uplo, n, DPc(pb.ptr), DPw(po.ptr), lda);
  SyncDefault();
  std::vector<char> got((size_t)full_elems * es, 0), got_o((size_t)full_elems * es, 0);
  pp.Get(got.data(), got.size());
  po.Get(got_o.data(), got_o.size());
  const bool off_bitwise = (got == got_o);
  const bool ref_bitwise = (got == ref);
  if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS || !off_bitwise ||
      !ref_bitwise) {
    ++*failures;
    std::fprintf(stderr,
                 "    [tpttr %s u%d n%d lda%d] rc_p=%d rc_o=%d off_bitwise=%d ref_bitwise=%d\n",
                 TypeName(t), uplo, n, lda, (int)rc_p, (int)rc_o, (int)off_bitwise,
                 (int)ref_bitwise);
  }
  // 跨运行逐位自洽（重传输入 + sentinel 输出）。
  pp.Upload(sentinel.data(), sentinel.size());
  CallTpttr(t, prod_fn, h, uplo, n, DPc(pb.ptr), DPw(pp.ptr), lda);
  SyncDefault();
  std::vector<char> got2((size_t)full_elems * es, 0);
  pp.Get(got2.data(), got2.size());
  if (got != got2) {
    ++*failures;
    std::fprintf(stderr, "    [tpttr %s] 自洽失败\n", TypeName(t));
  }
  return 2;
}

// ── trttp 逐位 runner ───────────────────────────────────────────────────────────
// full 输入 + packed 输出预填 sentinel。产物 vs 官方逐位 + vs CPU 参照逐位 +
// 跨运行逐位自洽（重传输入；输出 AP 每轮全写，但自洽仍重传 sentinel 以排除
// 输入污染 —— 坑#1）。
int RunTrttpCase(cublasHandle_t h, ConvType t, int uplo, int n, int lda, int code0,
                 int* failures) {
  const int es = TypeElemSize(t);
  const int slots = n * (n + 1) / 2;
  const std::vector<char> full = MakeFull(t, n, lda, code0);
  const std::vector<char> sentinel = MakeSentinel(t, slots, 0xA5);
  // CPU 参照：packed[slot] = full[i + j*lda]（uplo 三角）。
  std::vector<char> ref = sentinel;
  for (int j = 0; j < n; ++j)
    for (int i = (uplo == 0 ? j : 0); i < (uplo == 0 ? n : j + 1); ++i) {
      const int slot = SlotH0(i, j, n, uplo);
      std::memcpy(ref.data() + (size_t)slot * es,
                  full.data() + ((size_t)i + (size_t)j * lda) * es, es);
    }
  DevBuf fb, pp, po;
  if (!fb.Put(full.data(), full.size()) || !pp.Put(sentinel.data(), sentinel.size()) ||
      !po.Put(sentinel.data(), sentinel.size())) {
    ++*failures;
    std::fprintf(stderr, "    [trttp %s] 设备缓冲建败\n", TypeName(t));
    return 0;
  }
  const std::string sname = TrttpSymbolName(t);
  void* prod_fn = ProdSym(sname.c_str());
  void* off_fn = OffSym(sname.c_str());
  if (prod_fn == nullptr || off_fn == nullptr) {
    ++*failures;
    std::fprintf(stderr, "    [trttp %s] 符号缺失 prod=%p off=%p\n", TypeName(t), prod_fn, off_fn);
    return 0;
  }
  const cublasStatus_t rc_p = CallTrttp(t, prod_fn, h, uplo, n, DPc(fb.ptr), lda, DPw(pp.ptr));
  SyncDefault();
  const cublasStatus_t rc_o = CallTrttp(t, off_fn, h, uplo, n, DPc(fb.ptr), lda, DPw(po.ptr));
  SyncDefault();
  std::vector<char> got((size_t)slots * es, 0), got_o((size_t)slots * es, 0);
  pp.Get(got.data(), got.size());
  po.Get(got_o.data(), got_o.size());
  const bool off_bitwise = (got == got_o);
  const bool ref_bitwise = (got == ref);
  if (rc_p != CUBLAS_STATUS_SUCCESS || rc_o != CUBLAS_STATUS_SUCCESS || !off_bitwise ||
      !ref_bitwise) {
    ++*failures;
    std::fprintf(stderr,
                 "    [trttp %s u%d n%d lda%d] rc_p=%d rc_o=%d off_bitwise=%d ref_bitwise=%d\n",
                 TypeName(t), uplo, n, lda, (int)rc_p, (int)rc_o, (int)off_bitwise,
                 (int)ref_bitwise);
  }
  // 跨运行逐位自洽（重传输入；AP 重传 sentinel）。
  pp.Upload(sentinel.data(), sentinel.size());
  CallTrttp(t, prod_fn, h, uplo, n, DPc(fb.ptr), lda, DPw(pp.ptr));
  SyncDefault();
  std::vector<char> got2((size_t)slots * es, 0);
  pp.Get(got2.data(), got2.size());
  if (got != got2) {
    ++*failures;
    std::fprintf(stderr, "    [trttp %s] 自洽失败\n", TypeName(t));
  }
  return 2;
}

// ── 退化路由小工具：产物/官方同输入 → rc 一致 + 指定原因计数 +1 + 两 local 不动 ────
void RunRouteTT(const TpttrTrttpHooks& hooks, const char* name, int reason,
                const std::function<cublasStatus_t()>& prod_call,
                const std::function<cublasStatus_t()>& off_call, int* failures) {
  const TpttrTrttpSnapshot before = SnapshotHooks(hooks);
  const cublasStatus_t rc_p = prod_call();
  const cublasStatus_t rc_o = off_call();
  const TpttrTrttpSnapshot after = SnapshotHooks(hooks);
  if (rc_p != rc_o) {
    ++*failures;
    std::fprintf(stderr, "    [route %s] rc 不一致：产物=%d 官方=%d\n", name, (int)rc_p, (int)rc_o);
  }
  const unsigned long long d_reject =
      after.reject[static_cast<size_t>(reason)] - before.reject[static_cast<size_t>(reason)];
  if (d_reject != 1) {
    ++*failures;
    std::fprintf(stderr, "    [route %s] reason=%d 计数 Δ=%llu（期望 1）\n", name, reason,
                 d_reject);
  }
  if (after.tpttr_local != before.tpttr_local || after.trttp_local != before.trttp_local) {
    ++*failures;
    std::fprintf(stderr, "    [route %s] local 动了（tpttr %llu→%llu / trttp %llu→%llu）\n", name,
                 before.tpttr_local, after.tpttr_local, before.trttp_local, after.trttp_local);
  }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 用例 1：tpttr 逐位（4 类型 × 2 uplo × n{1,2,5} × lda{n,n+2}）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTpttrTrttpFamily, TpttrBitwise) {
  TpttrTrttpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.tpttr_reset();
  hooks.trttp_reset();
  int failures = 0;
  int calls = 0;

  int code = 100;
  for (int t = 0; t < 4; ++t)
    for (int uplo = 0; uplo < 2; ++uplo)
      for (int n : {1, 2, 5})
        for (int extra : {0, 2}) {
          calls += RunTpttrCase(h, (ConvType)t, uplo, n, n + extra, code, &failures);
          code += 17;
        }

  // 钩子 Δ：4 类型 × 2 uplo × 3 n × 2 lda = 48 case × 2（数值 + 自洽）= 96。
  const TpttrTrttpSnapshot snap = SnapshotHooks(hooks);
  if (snap.tpttr_local != 96 || snap.trttp_local != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks tpttr] local=%llu（期望 96）trttp=%llu（期望 0）\n",
                 snap.tpttr_local, snap.trttp_local);
  }
  const unsigned long long expect_type[4] = {
      (unsigned long long)(2 * 3 * 2 * 2),  // S：2 uplo × 3 n × 2 lda × 2 call = 24
      (unsigned long long)(2 * 3 * 2 * 2),  // D
      (unsigned long long)(2 * 3 * 2 * 2),  // C
      (unsigned long long)(2 * 3 * 2 * 2),  // Z
  };
  const unsigned long long got_type[4] = {snap.tpttr_s, snap.tpttr_d, snap.tpttr_c, snap.tpttr_z};
  for (int t = 0; t < 4; ++t)
    if (got_type[t] != expect_type[t]) {
      ++failures;
      std::fprintf(stderr, "    [hooks tpttr] type%d=%llu（期望 %llu）\n", t, got_type[t],
                   expect_type[t]);
    }
  (void)calls;
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 2：trttp 逐位（同矩阵）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTpttrTrttpFamily, TrttpBitwise) {
  TpttrTrttpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.tpttr_reset();
  hooks.trttp_reset();
  int failures = 0;

  int code = 5000;
  for (int t = 0; t < 4; ++t)
    for (int uplo = 0; uplo < 2; ++uplo)
      for (int n : {1, 2, 5})
        for (int extra : {0, 2}) {
          RunTrttpCase(h, (ConvType)t, uplo, n, n + extra, code, &failures);
          code += 17;
        }

  const TpttrTrttpSnapshot snap = SnapshotHooks(hooks);
  if (snap.trttp_local != 96 || snap.tpttr_local != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks trttp] local=%llu（期望 96）tpttr=%llu（期望 0）\n",
                 snap.trttp_local, snap.tpttr_local);
  }
  const unsigned long long expect_type[4] = {24, 24, 24, 24};
  const unsigned long long got_type[4] = {snap.trttp_s, snap.trttp_d, snap.trttp_c, snap.trttp_z};
  for (int t = 0; t < 4; ++t)
    if (got_type[t] != expect_type[t]) {
      ++failures;
      std::fprintf(stderr, "    [hooks trttp] type%d=%llu（期望 %llu）\n", t, got_type[t],
                   expect_type[t]);
    }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 3：round-trip 互逆（4 类型 × 2 uplo；trttp→tpttr 与 tpttr→trttp 双向）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTpttrTrttpFamily, RoundTripBitwise) {
  TpttrTrttpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.tpttr_reset();
  hooks.trttp_reset();
  int failures = 0;

  for (int t = 0; t < 4; ++t)
    for (int uplo = 0; uplo < 2; ++uplo) {
      const ConvType ct = (ConvType)t;
      const int n = 5, lda = n + 1, es = TypeElemSize(ct), slots = n * (n + 1) / 2;
      const std::vector<char> a0 = MakeFull(ct, n, lda, 9000 + 100 * t);
      const std::vector<char> sentinel = MakeSentinel(ct, n * lda, 0xA5);
      DevBuf ab, pb, a1b;
      if (!ab.Put(a0.data(), a0.size()) || !pb.Put(sentinel.data(), sentinel.size()) ||
          !a1b.Put(sentinel.data(), sentinel.size())) {
        ++failures;
        continue;
      }
      void* tpttr_p = ProdSym(TpttrSymbolName(ct).c_str());
      void* trttp_p = ProdSym(TrttpSymbolName(ct).c_str());
      if (!tpttr_p || !trttp_p) { ++failures; continue; }
      // 正向：full → trttp → p；p → tpttr → full2（sentinel 承接）。
      CallTrttp(ct, trttp_p, h, uplo, n, DPc(ab.ptr), lda, DPw(pb.ptr));
      SyncDefault();
      CallTpttr(ct, tpttr_p, h, uplo, n, DPc(pb.ptr), DPw(a1b.ptr), lda);
      SyncDefault();
      std::vector<char> p1((size_t)slots * es, 0), a1((size_t)n * lda * es, 0);
      pb.Get(p1.data(), p1.size());
      a1b.Get(a1.data(), a1.size());
      // uplo 三角 ≡ 原 full；非三角/padding ≡ sentinel。
      bool tri_ok = true, other_ok = true;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < lda; ++i) {
          const int dst = i + j * lda;
          const std::vector<char> av(a1.begin() + (size_t)dst * es,
                                     a1.begin() + (size_t)(dst + 1) * es);
          const std::vector<char> sv(a0.begin() + (size_t)dst * es,
                                     a0.begin() + (size_t)(dst + 1) * es);
          const std::vector<char> ev(sentinel.begin() + (size_t)dst * es,
                                     sentinel.begin() + (size_t)(dst + 1) * es);
          const bool in_tri = (i < n) && ((uplo == 0) ? (i >= j) : (i <= j));
          if (in_tri) {
            if (av != sv) tri_ok = false;
          } else {
            if (av != ev) other_ok = false;
          }
        }
      if (!tri_ok || !other_ok) {
        ++failures;
        std::fprintf(stderr, "    [roundtrip %s u%d] tri_ok=%d other_ok=%d\n", TypeName(ct), uplo,
                     (int)tri_ok, (int)other_ok);
      }
      // 反向：p1 → tpttr → fullA（独立 sentinel 缓冲）→ trttp → p2 ≡ p1。
      DevBuf a2b, p2b;
      if (!a2b.Put(sentinel.data(), sentinel.size()) || !p2b.Put(sentinel.data(), sentinel.size())) {
        ++failures;
        continue;
      }
      CallTpttr(ct, tpttr_p, h, uplo, n, DPc(pb.ptr), DPw(a2b.ptr), lda);
      SyncDefault();
      CallTrttp(ct, trttp_p, h, uplo, n, DPc(a2b.ptr), lda, DPw(p2b.ptr));
      SyncDefault();
      std::vector<char> p2((size_t)slots * es, 0);
      p2b.Get(p2.data(), p2.size());
      if (p1 != p2) {
        ++failures;
        std::fprintf(stderr, "    [roundtrip %s u%d] p2 != p1\n", TypeName(ct), uplo);
      }
    }

  // 钩子 Δ：4 类型 × 2 uplo ×（正向 2 + 反向 2）= 32 次本地。
  const TpttrTrttpSnapshot snap = SnapshotHooks(hooks);
  if (snap.tpttr_local != 16 || snap.trttp_local != 16) {
    ++failures;
    std::fprintf(stderr, "    [hooks roundtrip] tpttr=%llu trttp=%llu（期望 16/16）\n",
                 snap.tpttr_local, snap.trttp_local);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 4：in-place（hybrid：官方支持 A==AP；本内核 overlap 拒绝转发 → 行为一致）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTpttrTrttpFamily, InplaceForwardMatchesOfficial) {
  TpttrTrttpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.tpttr_reset();
  hooks.trttp_reset();
  int failures = 0;

  for (int t = 0; t < 4; ++t) {
    const ConvType ct = (ConvType)t;
    const int n = 4, lda = n + 1, es = TypeElemSize(ct);
    // tpttr in-place：packed 数据放缓冲前部，A==AP 同指针。
    {
      const std::vector<char> packed = MakePacked(ct, n, 0, 7000 + t);
      std::vector<char> aliased((size_t)n * lda * es, 0);
      std::memcpy(aliased.data(), packed.data(), packed.size());
      DevBuf xp, xo;
      if (!xp.Put(aliased.data(), aliased.size()) || !xo.Put(aliased.data(), aliased.size())) {
        ++failures;
        continue;
      }
      void* p = ProdSym(TpttrSymbolName(ct).c_str());
      void* o = OffSym(TpttrSymbolName(ct).c_str());
      if (!p || !o) { ++failures; continue; }
      const cublasStatus_t rc_p = CallTpttr(ct, p, h, 0, n, DPc(xp.ptr), DPw(xp.ptr), lda);
      SyncDefault();
      const cublasStatus_t rc_o = CallTpttr(ct, o, h, 0, n, DPc(xo.ptr), DPw(xo.ptr), lda);
      SyncDefault();
      std::vector<char> gp((size_t)n * lda * es, 0), go((size_t)n * lda * es, 0);
      xp.Get(gp.data(), gp.size());
      xo.Get(go.data(), go.size());
      if (rc_p != rc_o || gp != go) {
        ++failures;
        std::fprintf(stderr, "    [inplace tpttr %s] rc_p=%d rc_o=%d bitwise=%d\n", TypeName(ct),
                     (int)rc_p, (int)rc_o, (int)(gp == go));
      }
    }
    // trttp in-place：A==AP 同指针。
    {
      const std::vector<char> full = MakeFull(ct, n, lda, 8000 + t);
      DevBuf xp, xo;
      if (!xp.Put(full.data(), full.size()) || !xo.Put(full.data(), full.size())) {
        ++failures;
        continue;
      }
      void* p = ProdSym(TrttpSymbolName(ct).c_str());
      void* o = OffSym(TrttpSymbolName(ct).c_str());
      if (!p || !o) { ++failures; continue; }
      const cublasStatus_t rc_p = CallTrttp(ct, p, h, 0, n, DPc(xp.ptr), lda, DPw(xp.ptr));
      SyncDefault();
      const cublasStatus_t rc_o = CallTrttp(ct, o, h, 0, n, DPc(xo.ptr), lda, DPw(xo.ptr));
      SyncDefault();
      std::vector<char> gp((size_t)n * lda * es, 0), go((size_t)n * lda * es, 0);
      xp.Get(gp.data(), gp.size());
      xo.Get(go.data(), go.size());
      if (rc_p != rc_o || gp != go) {
        ++failures;
        std::fprintf(stderr, "    [inplace trttp %s] rc_p=%d rc_o=%d bitwise=%d\n", TypeName(ct),
                     (int)rc_p, (int)rc_o, (int)(gp == go));
      }
    }
  }

  // 钩子 Δ：4 类型 × 2 操作 = 8 次 overlap 拒绝；local 不动（in-place 全转发）。
  const TpttrTrttpSnapshot snap = SnapshotHooks(hooks);
  if (snap.reject[kTpttrTrttpRejectOverlap] != 8 || snap.tpttr_local != 0 ||
      snap.trttp_local != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks inplace] overlap=%llu tpttr_local=%llu trttp_local=%llu"
                         "（期望 8/0/0）\n",
                 snap.reject[kTpttrTrttpRejectOverlap], snap.tpttr_local, snap.trttp_local);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 5：退化路由（官方健康路径 → 转发 + 计数 + rc 一致 + local 不动）
//   ⚠ NULL 数据指针（官方 rc=0 但毒化 create）不进本用例 —— 隔离探针承担。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTpttrTrttpFamily, ForwardDegenerateRouting) {
  TpttrTrttpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.tpttr_reset();
  hooks.trttp_reset();
  int failures = 0;

  const int n = 4;
  std::vector<char> hP(64, 1), hA(64, 1);
  DevBuf pb, ab, po, ao;
  ASSERT_TRUE(pb.Put(hP.data(), hP.size()));
  ASSERT_TRUE(ab.Put(hA.data(), hA.size()));
  ASSERT_TRUE(po.Put(hP.data(), hP.size()));
  ASSERT_TRUE(ao.Put(hA.data(), hA.size()));
  void* Tp = ProdSym("cublasStpttr");
  void* To = OffSym("cublasStpttr");
  void* Rp = ProdSym("cublasStrttp");
  void* Ro = OffSym("cublasStrttp");
  ASSERT_TRUE(Tp && To && Rp && Ro);
  const float* AP = (const float*)DPc(pb.ptr);
  float* A = (float*)DPw(ab.ptr);
  const float* AO = (const float*)DPc(po.ptr);
  float* AOO = (float*)DPw(ao.ptr);

  // tpttr 路由（4 case）
  RunRouteTT(hooks, "tpttr_n0", kTpttrTrttpRejectShapeNonPositive,
             [&] { return ((StpttrFn)Tp)(h, CUBLAS_FILL_MODE_LOWER, 0, AP, A, n); },
             [&] { return ((StpttrFn)To)(h, CUBLAS_FILL_MODE_LOWER, 0, AO, AOO, n); },
             &failures);
  RunRouteTT(hooks, "tpttr_nNeg", kTpttrTrttpRejectShapeNonPositive,
             [&] { return ((StpttrFn)Tp)(h, CUBLAS_FILL_MODE_LOWER, -1, AP, A, n); },
             [&] { return ((StpttrFn)To)(h, CUBLAS_FILL_MODE_LOWER, -1, AO, AOO, n); },
             &failures);
  RunRouteTT(hooks, "tpttr_uploFull", kTpttrTrttpRejectUploInvalid,
             [&] { return ((StpttrFn)Tp)(h, CUBLAS_FILL_MODE_FULL, n, AP, A, n); },
             [&] { return ((StpttrFn)To)(h, CUBLAS_FILL_MODE_FULL, n, AO, AOO, n); },
             &failures);
  RunRouteTT(hooks, "tpttr_uplo7", kTpttrTrttpRejectUploInvalid,
             [&] { return ((StpttrFn)Tp)(h, (cublasFillMode_t)7, n, AP, A, n); },
             [&] { return ((StpttrFn)To)(h, (cublasFillMode_t)7, n, AO, AOO, n); },
             &failures);
  RunRouteTT(hooks, "tpttr_ldaSmall", kTpttrTrttpRejectLeadingDim,
             [&] { return ((StpttrFn)Tp)(h, CUBLAS_FILL_MODE_LOWER, n, AP, A, n - 1); },
             [&] { return ((StpttrFn)To)(h, CUBLAS_FILL_MODE_LOWER, n, AO, AOO, n - 1); },
             &failures);
  // trttp 路由（4 case）：产物 A=ab/AP=pb；官方 A=ao/AP=po（独立缓冲）。
  const float* TIN = (const float*)DPc(ab.ptr);
  float* TOUT = (float*)DPw(pb.ptr);
  const float* OIN = (const float*)DPc(ao.ptr);
  float* OOUT = (float*)DPw(po.ptr);
  RunRouteTT(hooks, "trttp_n0", kTpttrTrttpRejectShapeNonPositive,
             [&] { return ((StrttpFn)Rp)(h, CUBLAS_FILL_MODE_LOWER, 0, TIN, n, TOUT); },
             [&] { return ((StrttpFn)Ro)(h, CUBLAS_FILL_MODE_LOWER, 0, OIN, n, OOUT); },
             &failures);
  RunRouteTT(hooks, "trttp_nNeg", kTpttrTrttpRejectShapeNonPositive,
             [&] { return ((StrttpFn)Rp)(h, CUBLAS_FILL_MODE_LOWER, -1, TIN, n, TOUT); },
             [&] { return ((StrttpFn)Ro)(h, CUBLAS_FILL_MODE_LOWER, -1, OIN, n, OOUT); },
             &failures);
  RunRouteTT(hooks, "trttp_uploFull", kTpttrTrttpRejectUploInvalid,
             [&] { return ((StrttpFn)Rp)(h, CUBLAS_FILL_MODE_FULL, n, TIN, n, TOUT); },
             [&] { return ((StrttpFn)Ro)(h, CUBLAS_FILL_MODE_FULL, n, OIN, n, OOUT); },
             &failures);
  RunRouteTT(hooks, "trttp_ldaSmall", kTpttrTrttpRejectLeadingDim,
             [&] { return ((StrttpFn)Rp)(h, CUBLAS_FILL_MODE_LOWER, n, TIN, n - 1, TOUT); },
             [&] { return ((StrttpFn)Ro)(h, CUBLAS_FILL_MODE_LOWER, n, OIN, n - 1, OOUT); },
             &failures);

  // 钩子 Δ：local 全不动；shape×4 + uplo×3 + leading×2 = 9。
  const TpttrTrttpSnapshot snap = SnapshotHooks(hooks);
  if (snap.tpttr_local != 0 || snap.trttp_local != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local tpttr=%llu trttp=%llu（期望全 0）\n",
                 snap.tpttr_local, snap.trttp_local);
  }
  const unsigned long long expect_reject[kTTReasonCount] = {
      0,  // null_handle（用例 6 单独）
      0,  // null_pointer（毒化 —— 探针承担，不进共享套件）
      3,  // uplo_invalid（tpttr×2 + trttp×1）
      4,  // shape_nonpositive（tpttr×2 + trttp×2）
      2,  // leading_dim（tpttr×1 + trttp×1）
      0,  // dim_too_large
      0,  // overlap（用例 4 单独）
      0,  // stream
      0,  // driver_launch
  };
  for (int i = 0; i < kTTReasonCount; ++i) {
    if (snap.reject[static_cast<size_t>(i)] != expect_reject[i]) {
      ++failures;
      std::fprintf(stderr, "    [hooks] reject[%s]=%llu（期望 %llu）\n",
                   opencuda::cublas::TpttrTrttpRejectReasonName(i),
                   snap.reject[static_cast<size_t>(i)], expect_reject[i]);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 6：NULL handle（rc=1 不崩不毒化 —— null_handle 探针；两操作）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTpttrTrttpFamily, NullHandleForward) {
  TpttrTrttpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.tpttr_reset();
  hooks.trttp_reset();
  int failures = 0;

  const int n = 3;
  std::vector<char> hP(32, 1), hA(32, 1);
  DevBuf pb, ab, po, ao;
  ASSERT_TRUE(pb.Put(hP.data(), hP.size()));
  ASSERT_TRUE(ab.Put(hA.data(), hA.size()));
  ASSERT_TRUE(po.Put(hP.data(), hP.size()));
  ASSERT_TRUE(ao.Put(hA.data(), hA.size()));
  void* Tp = ProdSym("cublasStpttr");
  void* To = OffSym("cublasStpttr");
  void* Rp = ProdSym("cublasStrttp");
  void* Ro = OffSym("cublasStrttp");
  ASSERT_TRUE(Tp && To && Rp && Ro);

  RunRouteTT(hooks, "tpttr_nullhandle", kTpttrTrttpRejectNullHandle,
             [&] { return ((StpttrFn)Tp)(nullptr, CUBLAS_FILL_MODE_LOWER, n,
                                         (const float*)DPc(pb.ptr), (float*)DPw(ab.ptr), n); },
             [&] { return ((StpttrFn)To)(nullptr, CUBLAS_FILL_MODE_LOWER, n,
                                         (const float*)DPc(po.ptr), (float*)DPw(ao.ptr), n); },
             &failures);
  RunRouteTT(hooks, "trttp_nullhandle", kTpttrTrttpRejectNullHandle,
             [&] { return ((StrttpFn)Rp)(nullptr, CUBLAS_FILL_MODE_LOWER, n,
                                         (const float*)DPc(ab.ptr), n, (float*)DPw(pb.ptr)); },
             [&] { return ((StrttpFn)Ro)(nullptr, CUBLAS_FILL_MODE_LOWER, n,
                                         (const float*)DPc(ao.ptr), n, (float*)DPw(po.ptr)); },
             &failures);
  const TpttrTrttpSnapshot snap = SnapshotHooks(hooks);
  if (snap.tpttr_local != 0 || snap.trttp_local != 0 ||
      snap.reject[kTpttrTrttpRejectNullHandle] != 2) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu/%llu null_handle=%llu（期望 0/0/2）\n",
                 snap.tpttr_local, snap.trttp_local, snap.reject[kTpttrTrttpRejectNullHandle]);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 7：binding（8 符号 STB_GLOBAL + defined —— W→T 证明；4 bdmm 维持 STB_WEAK
//        名称级蹦床 = EP 出口，证据链见 docs/reports/surface/SA-0136.md）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTpttrTrttpFamily, BindingConvAreGlobalBdmmStayWeak) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  const std::string path = ProductPath();
  static const char* const kConv[8] = {
      "cublasStpttr", "cublasDtpttr", "cublasCtpttr", "cublasZtpttr",
      "cublasStrttp", "cublasDtrttp", "cublasCtrttp", "cublasZtrttp",
  };
  int global_defined = 0;
  for (const char* name : kConv) {
    const auto info = QueryDynamicSymbol(path, name);
    if (info.binding == SymbolBinding::kGlobal && info.defined) ++global_defined;
  }
  EXPECT_EQ(global_defined, 8);

  static const char* const kBdmm[4] = {
      "cublasSbdmm", "cublasDbdmm", "cublasCbdmm", "cublasZbdmm",
  };
  int weak_defined = 0;
  for (const char* name : kBdmm) {
    const auto info = QueryDynamicSymbol(path, name);
    if (info.binding == SymbolBinding::kWeak && info.defined) ++weak_defined;
  }
  EXPECT_EQ(weak_defined, 4);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 8：reset 全清零（两操作用一套清 —— 共享计数体惯例）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTpttrTrttpFamily, ResetZeroesAllCounters) {
  TpttrTrttpHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.tpttr_reset();
  hooks.trttp_reset();
  int failures = 0;

  // 制造计数：1 次 tpttr local（S 合法）+ 1 次 trttp 拒绝（n=0）。
  const int n = 3;
  std::vector<char> hP(32, 1), hA(32, 1);
  DevBuf pb, ab;
  ASSERT_TRUE(pb.Put(hP.data(), hP.size()));
  ASSERT_TRUE(ab.Put(hA.data(), hA.size()));
  void* Tp = ProdSym("cublasStpttr");
  void* Rp = ProdSym("cublasStrttp");
  ASSERT_TRUE(Tp && Rp);
  ((StpttrFn)Tp)(h, CUBLAS_FILL_MODE_LOWER, n, (const float*)DPc(pb.ptr),
                 (float*)DPw(ab.ptr), n);
  SyncDefault();
  ((StrttpFn)Rp)(h, CUBLAS_FILL_MODE_LOWER, 0, (const float*)DPc(ab.ptr), n,
                 (float*)DPw(pb.ptr));
  SyncDefault();
  TpttrTrttpSnapshot snap = SnapshotHooks(hooks);
  if (snap.tpttr_local != 1 || snap.tpttr_s != 1 || snap.trttp_local != 0 ||
      snap.reject[kTpttrTrttpRejectShapeNonPositive] != 1) {
    ++failures;
    std::fprintf(stderr, "    [reset 前] tpttr=%llu/%llu shape=%llu（期望 1/1/1）\n",
                 snap.tpttr_local, snap.tpttr_s, snap.reject[kTpttrTrttpRejectShapeNonPositive]);
  }

  // 用 **trttp 套** reset（验证「任一套清两套」）。
  hooks.trttp_reset();
  snap = SnapshotHooks(hooks);
  bool all_zero = (snap.tpttr_local == 0 && snap.tpttr_s == 0 && snap.tpttr_d == 0 &&
                   snap.tpttr_c == 0 && snap.tpttr_z == 0 && snap.trttp_local == 0 &&
                   snap.trttp_s == 0 && snap.trttp_d == 0 && snap.trttp_c == 0 &&
                   snap.trttp_z == 0);
  for (int i = 0; i < kTTReasonCount; ++i) {
    if (snap.reject[static_cast<size_t>(i)] != 0) all_zero = false;
  }
  if (!all_zero) {
    ++failures;
    std::fprintf(stderr, "    [reset 后] 有计数未清零\n");
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 9：枚举契约（9 条名字 + 顺序钉死；越界防御）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasTpttrTrttpFamily, ReasonEnumLayoutIsStable) {
  TpttrTrttpHooks hooks;
  std::string err;
  if (!ResolveTpttrTrttpHooks(&hooks, &err)) SKIP_TEST(err);
  static const char* const kExpect[kTTReasonCount] = {
      "null_handle",
      "null_pointer",
      "uplo_invalid",
      "shape_nonpositive",
      "leading_dim",
      "dim_too_large",
      "overlap",
      "stream",
      "driver_launch",
  };
  int failures = 0;
  for (int i = 0; i < kTTReasonCount; ++i) {
    if (std::strcmp(opencuda::cublas::TpttrTrttpRejectReasonName(i), kExpect[i]) != 0) {
      ++failures;
      std::fprintf(stderr, "    [enum] #%d = %s（期望 %s）\n", i,
                   opencuda::cublas::TpttrTrttpRejectReasonName(i), kExpect[i]);
    }
  }
  if (hooks.tpttr_reject(-1) != 0 || hooks.tpttr_reject(kTTReasonCount) != 0 ||
      hooks.trttp_reject(-1) != 0 || hooks.trttp_reject(kTTReasonCount) != 0) {
    ++failures;
    std::fprintf(stderr, "    [enum] 越界计数非 0\n");
  }
  EXPECT_EQ(failures, 0);
}
