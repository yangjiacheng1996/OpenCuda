// OpenCuda · 单元测试 · 混合精度 GEMV 族（SA-0119）
//
// 任务：T-cublas-mixed-gemv-family · SA-0119（类 (iii) 爬坡第十 batch · 混合精度族 opening）
//
// ── 这个文件测什么（验证矩阵 #2 路由 + #3 数值差分 + #4 申报）───────────────────
//   SA-0119 给 16 个 W 符号加强定义（{HSH,HSS,TSS,TST} × {Batched, Batched_64,
//   StridedBatched, StridedBatched_64}；本地 = 新内核 gemv_mixed_kernel.cu，fp32
//   累加 + gemv 状态机；A/x ∈ {fp16,bf16}、y ∈ {fp16,bf16,fp32} 解耦）：
//   → 数值容差：4 模式 × {batched, strided} × {N, T} + _64 代表 + stride=0：
//     产物 vs CPU 高精度参考（容差）+ 产物 vs 官方（容差）+ 跨运行逐位自洽 +
//     钩子 Δ。容差分档（探针 tol_* 实测裕量）：fp32 输出（HSS/TSS）rtol=1e-5
//     （裕量 ≤1e-7）；half 输出（HSH）rtol=1e-2、bf16 输出（TST）rtol=4e-2
//     （地板 = 输出类型量化 half ulp ~5e-4 / bf16 ulp ~4e-3，非累加噪声）。
//   → alpha/beta 短状态机复刻：4 模式 × 关键 5 格（a0b0_anan→y:=0 / a0b1_anan→
//     beta·y / a1b0_ynan→alpha·acc 不读 y / a1b1_anan→全读 NaN / a1b1_none）——
//     产物 observable == 官方 observable（clean 逐位 / NaN 两侧一致）。官方状态机
//     = gemv 约定（探针钉死，与 SA-0118 gemv 相同、与 hpmv 不同）；新内核同约定。
//   → 退化路由（探针实证官方健康 → 转发 + 计数 + rc 一致 + local 不动）：m=0/n=0
//     （rc=0）/incx=2（rc=0）/trans=C（rc=0）/trans=7（rc=7 —— 混合 gemv 官方**校验**
//     trans，与 SA-0118 gemv 不同）/lda<m（rc=7）/batch0（rc=0）/batchNeg（NULL 数组
//     rc=7；有效数组 rc=13 反常 —— SA-0118 坑#6，避开）。
//   → DEVICE 指针模式：**设备标量缓冲**（SA-0117 坑#2）→ 转发 + device_mode 计数 +
//     恢复 HOST + HOST sanity（local 恢复）。
//   → binding：16 符号在产物 .dynsym 全部 STB_GLOBAL + defined（W→T 证明）。
//   → 计数行为：reset 全清零；13 条枚举名字 + 顺序钉死（含越界防御）。
//
// ── 排除出共享套件的路径（§9.2.1#3 + 红线 D；探针证据在 ~/sa0119/out/）────────
//   * NULL handle（官方**段错误** exit=139 —— 混合 gemv 不做空检查，与 SA-0118
//     gemv 的 rc=1 不同！崩溃路径不进套件）；
//   * NULL 数据指针（官方 rc=7 但沿 SA-0117 纪律不进套件）；
//   * incx<0 / incy<0 / stride<0（官方越界读/写 UB）；
//   * batched 数组含 NULL 条目（官方 rc=0 但毒化后续 cublasCreate —— 坑#5）；
//   * batchCount=-1 + 有效数组（官方 rc=13 反常 —— 坑#6）；
//   * trans=7 的 y 值断言（官方 rc=7，只断言 rc + 计数）。
//
// ── 硬规矩对照（§9.2.1 + SA-0118 八坑）────────────────────────────────────────
//   * 计数断言一律用前后差值；句柄/缓冲用完即销毁；DEVICE 模式跑完**恢复 HOST**；
//     官方与产物独立缓冲同输入；
//   * BLAS 向量永远设备缓冲（坑#4）；DEVICE 标量永远设备缓冲（坑#2）；
//   * 读回缓冲 ≤ 分配宽度（DevBuf::Get 拒绝超量 —— 坑#3 空洞通过假绿）；
//   * **测试用本批符号**（坑#4：cublasSgemv_v2 是 SA-0021 的 T，用它会测别人家）；
//   * 参考缓冲拷贝在 Gen 之后（坑#7）；dlsym name = 真符号名（坑#8）。

#include <cublas_api.h>
#include <cuda.h>

#include <dlfcn.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "common/common_path.h"
#include "cublaslt/cublas_test_support.h"
#include "kernels/cuda_driver_test_support.h"
#include "libcudart/cublas/cublas_mgemv_stats.h"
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

constexpr int kMgemvReasonCount = opencuda::cublas::kMgemvRejectReasonCount;
using opencuda::cublas::kMgemvRejectNullHandle;
using opencuda::cublas::kMgemvRejectNullPointer;
using opencuda::cublas::kMgemvRejectTransUnsupported;
using opencuda::cublas::kMgemvRejectShapeNonPositive;
using opencuda::cublas::kMgemvRejectIncNotOne;
using opencuda::cublas::kMgemvRejectLeadingDim;
using opencuda::cublas::kMgemvRejectDimTooLarge;
using opencuda::cublas::kMgemvRejectBatchCount;
using opencuda::cublas::kMgemvRejectStride;
using opencuda::cublas::kMgemvRejectDeviceMode;
using opencuda::cublas::kMgemvRejectStream;
using opencuda::cublas::kMgemvRejectDeviceArray;
using opencuda::cublas::kMgemvRejectDriverLaunch;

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

// ── handle 管理 ───────────────────────────────────────────────────────────────
using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);
using SetPointerModeFn = decltype(&::cublasSetPointerMode_v2);
CreateFn OffCreate() { return OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2"); }
DestroyFn OffDestroy() { return OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2"); }
SetPointerModeFn OffSetPointerMode() {
  return OfficialSymbol<SetPointerModeFn>(kCublasSoname, "cublasSetPointerMode_v2");
}

// ── 钩子 + 快照 ───────────────────────────────────────────────────────────────
using CountFn = unsigned long long (*)(int);
using TotalFn = unsigned long long (*)(void);
using ResetFn = void (*)(void);

struct MgemvHooks {
  CountFn reject = nullptr;
  TotalFn local = nullptr, hsh = nullptr, hss = nullptr, tss = nullptr, tst = nullptr;
  ResetFn reset = nullptr;
};
struct MgemvSnapshot {
  unsigned long long local = 0, hsh = 0, hss = 0, tss = 0, tst = 0;
  std::vector<unsigned long long> reject;
};

bool ResolveMgemvHooks(MgemvHooks* h, std::string* err) {
  h->reject = (CountFn)ProdSym("opencuda_cublas_mgemv_reject_count");
  h->local = (TotalFn)ProdSym("opencuda_cublas_mgemv_local_count");
  h->hsh = (TotalFn)ProdSym("opencuda_cublas_mgemv_hsh_local_count");
  h->hss = (TotalFn)ProdSym("opencuda_cublas_mgemv_hss_local_count");
  h->tss = (TotalFn)ProdSym("opencuda_cublas_mgemv_tss_local_count");
  h->tst = (TotalFn)ProdSym("opencuda_cublas_mgemv_tst_local_count");
  h->reset = (ResetFn)ProdSym("opencuda_cublas_mgemv_admit_reset_stats");
  if (!h->reject || !h->local || !h->hsh || !h->hss || !h->tss || !h->tst || !h->reset) {
    *err = "产物里缺少混合精度 gemv 强定义或钩子";
    return false;
  }
  return true;
}

MgemvSnapshot SnapshotHooks(const MgemvHooks& h) {
  MgemvSnapshot snap;
  snap.local = h.local();
  snap.hsh = h.hsh();
  snap.hss = h.hss();
  snap.tss = h.tss();
  snap.tst = h.tst();
  snap.reject.resize(static_cast<size_t>(kMgemvReasonCount), 0);
  for (int i = 0; i < kMgemvReasonCount; ++i) {
    snap.reject[static_cast<size_t>(i)] = h.reject(i);
  }
  return snap;
}

bool GpuPrerequisites(MgemvHooks* h, std::string* err) {
  if (ProductHandle() == nullptr) { *err = "找不到产物 libcublas.so.13"; return false; }
  if (OffCreate() == nullptr || OffDestroy() == nullptr) { *err = "cuBLAS 改名副本未准备"; return false; }
  if (!EnsureCurrentContext()) { *err = "建不出 CUDA 上下文"; return false; }
  return ResolveMgemvHooks(h, err);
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
  bool Upload(const void* host, size_t n) {  // 重传（自洽用例重置 y）
    return n <= bytes && GetDriver().memcpy_htod_v2(ptr, host, n) == CUDA_SUCCESS;
  }
  bool Get(void* host, size_t n) const {
    const DriverApi& api = GetDriver();
    return n <= bytes && api.memcpy_dtoh_v2(host, ptr, n) == CUDA_SUCCESS;
  }
  void Free() {
    if (ptr) { GetDriver().mem_free_v2(ptr); ptr = 0; }
    bytes = 0;
  }
  ~DevBuf() { Free(); }
};

void SyncDefault() { GetDriver().stream_synchronize(nullptr); }

// CUdeviceptr → 指针（cublas 参数是指针）。
inline const void* DPc(CUdeviceptr p) {
  return reinterpret_cast<const void*>(static_cast<uintptr_t>(p));
}
inline void* DPw(CUdeviceptr p) { return reinterpret_cast<void*>(static_cast<uintptr_t>(p)); }

// ── FP 工具（全尾数熵；SA-0117/0118 同款）+ half/bf16 转换 ────────────────────────
float GenF32(uint32_t h) {
  const uint32_t sign = (h & 1u) << 31;
  const uint32_t exp = 100u + ((h >> 1) % 31u);
  const uint32_t mant = (h >> 6) & 0x7FFFFFu;
  float f;
  const uint32_t b = sign | (exp << 23) | mant;
  std::memcpy(&f, &b, 4);
  return f;
}
// 全正 distinct（避消长 → 累加/量化判别干净；几何判别靠 distinct）。
float GenPos(uint32_t h) {
  float f = GenF32(h);
  uint32_t b;
  std::memcpy(&b, &f, 4);
  b &= 0x7fffffffu;
  float r;
  std::memcpy(&r, &b, 4);
  return r;
}
float NanF() { float x = 0.0f; uint32_t b = 0x7fc00000u; std::memcpy(&x, &b, 4); return x; }
__half F2H(float v) { return __float2half(v); }
float H2F(__half v) { return __half2float(v); }
__nv_bfloat16 F2B(float v) { return __float2bfloat16_rn(v); }
float B2F(__nv_bfloat16 v) { return __bfloat162float(v); }
// ⚠ 不用 memcpy 写 __half/__nv_bfloat16（有 protected 成员 → -Wclass-memaccess）；
//   经转换函数构造 NaN（payload 不钉，状态机只判「是否 NaN」）。
__half NanH() { return __float2half(NanF()); }
__nv_bfloat16 NanB() { return __float2bfloat16_rn(NanF()); }

// ── 模式 traits：三字母 = (A, x, y) 类型。H=fp16 / S=fp32 / T=bf16。──────────────
enum MMode { kHSH = 0, kHSS = 1, kTSS = 2, kTST = 3 };
inline bool ModeAisBf16(MMode m) { return m == kTSS || m == kTST; }
inline bool ModeYisF32(MMode m) { return m == kHSS || m == kTSS; }
inline int YElemSize(MMode m) { return ModeYisF32(m) ? 4 : 2; }
inline int OutLen(int trans, int m, int n) { return trans == 0 ? m : n; }
inline int RedLen(int trans, int m, int n) { return trans == 0 ? n : m; }
// 容差分档（探针 tol_* 实测裕量 ×≥10 倍）：fp32 输出 1e-5；half 输出 1e-2；
// bf16 输出 4e-2（地板 = 输出类型量化）。
inline double ModeRtol(MMode m) {
  switch (m) {
    case kHSH: return 1e-2;
    case kTST: return 4e-2;
    default: return 1e-5;  // HSS / TSS（fp32 输出）
  }
}
inline const char* ModeName(MMode m) {
  switch (m) { case kHSH: return "HSH"; case kHSS: return "HSS";
               case kTSS: return "TSS"; case kTST: return "TST"; }
  return "?";
}
inline int ModeFamily(MMode m) {
  switch (m) { case kHSH: return opencuda::cublas::kMgemvFamHSH;
               case kHSS: return opencuda::cublas::kMgemvFamHSS;
               case kTSS: return opencuda::cublas::kMgemvFamTSS;
               case kTST: return opencuda::cublas::kMgemvFamTST; }
  return -1;
}

// ── 存储打包 / 解包（float 源 ↔ half/bf16/float 字节）────────────────────────────
template <typename T> std::vector<char> PackT(const std::vector<float>& src, bool nan_poison);
template <> std::vector<char> PackT<__half>(const std::vector<float>& src, bool np) {
  std::vector<__half> v(src.size());
  for (size_t q = 0; q < src.size(); ++q) v[q] = np ? NanH() : F2H(src[q]);
  const char* b = reinterpret_cast<const char*>(v.data());
  return std::vector<char>(b, b + v.size() * sizeof(__half));
}
template <> std::vector<char> PackT<__nv_bfloat16>(const std::vector<float>& src, bool np) {
  std::vector<__nv_bfloat16> v(src.size());
  for (size_t q = 0; q < src.size(); ++q) v[q] = np ? NanB() : F2B(src[q]);
  const char* b = reinterpret_cast<const char*>(v.data());
  return std::vector<char>(b, b + v.size() * sizeof(__nv_bfloat16));
}
template <> std::vector<char> PackT<float>(const std::vector<float>& src, bool np) {
  std::vector<float> v(src.size());
  for (size_t q = 0; q < src.size(); ++q) v[q] = np ? NanF() : src[q];
  const char* b = reinterpret_cast<const char*>(v.data());
  return std::vector<char>(b, b + v.size() * sizeof(float));
}
template <typename T> std::vector<float> UnpackT(const std::vector<char>& bytes);
template <> std::vector<float> UnpackT<__half>(const std::vector<char>& bytes) {
  const __half* p = reinterpret_cast<const __half*>(bytes.data());
  std::vector<float> out(bytes.size() / sizeof(__half));
  for (size_t i = 0; i < out.size(); ++i) out[i] = H2F(p[i]);
  return out;
}
template <> std::vector<float> UnpackT<__nv_bfloat16>(const std::vector<char>& bytes) {
  const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(bytes.data());
  std::vector<float> out(bytes.size() / sizeof(__nv_bfloat16));
  for (size_t i = 0; i < out.size(); ++i) out[i] = B2F(p[i]);
  return out;
}
template <> std::vector<float> UnpackT<float>(const std::vector<char>& bytes) {
  const float* p = reinterpret_cast<const float*>(bytes.data());
  return std::vector<float>(p, p + bytes.size() / sizeof(float));
}
// 按模式打包 A/x（half 或 bf16）/ y（half/bf16/float）。
inline std::vector<char> PackA(MMode m, const std::vector<float>& src, bool np) {
  return ModeAisBf16(m) ? PackT<__nv_bfloat16>(src, np) : PackT<__half>(src, np);
}
inline std::vector<char> PackY(MMode m, const std::vector<float>& src, bool np) {
  if (ModeYisF32(m)) return PackT<float>(src, np);
  return ModeAisBf16(m) ? PackT<__nv_bfloat16>(src, np) : PackT<__half>(src, np);
}
inline std::vector<float> UnpackY(MMode m, const std::vector<char>& bytes) {
  if (ModeYisF32(m)) return UnpackT<float>(bytes);
  return ModeAisBf16(m) ? UnpackT<__nv_bfloat16>(bytes) : UnpackT<__half>(bytes);
}

// ── CPU 参考（double 累加；A 列主序 m×n lda，值已是存储精度）──────────────────────
//   N：y[i] = alpha·Σ_p A[i + p*lda]·x[p] + beta·y[i]，i∈[0,m)
//   T：y[j] = alpha·Σ_p A[j*lda + p]·x[p] + beta·y[j]，j∈[0,n)
inline std::vector<double> RefMgemv(int m, int n, const std::vector<float>& A, int lda, int trans,
                                    const std::vector<float>& x, float alpha,
                                    const std::vector<float>& y0, float beta) {
  std::vector<double> ref;
  const int out = OutLen(trans, m, n);
  const int k = RedLen(trans, m, n);
  ref.reserve(out);
  for (int t = 0; t < out; ++t) {
    double acc = 0;
    for (int p = 0; p < k; ++p) {
      const float a = (trans == 0) ? A[(size_t)p * lda + t] : A[(size_t)t * lda + p];
      acc += (double)a * x[(size_t)p];
    }
    ref.push_back((double)alpha * acc + (double)beta * y0[(size_t)t]);
  }
  return ref;
}

// 向量范数相对误差（||got-ref||₂/||ref||₂；抗单元素消长）。
double RelErrF(const std::vector<float>& a, const std::vector<double>& b) {
  double num = 0, den = 0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    num += (double)((a[i] - b[i]) * (a[i] - b[i]));
    den += b[i] * b[i];
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}
double RelErrFF(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0, den = 0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    num += (double)((a[i] - b[i]) * (a[i] - b[i]));
    den += (double)(b[i] * b[i]);
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}
// 状态机等价：两侧皆 NaN 即一致；否则逐位（clean 值）。
bool SmEqualF(float p, float o) {
  if (std::isnan(p) && std::isnan(o)) return true;
  return p == o;
}

// ── 16 符号函数指针 typedef（逐字对齐 cublas_api.h）+ 模式分派 ─────────────────────
#define MGEMV_FN_LIST(FN)                                                          \
  FN(HSHgemvBatched, cublasStatus_t, (cublasHandle_t, cublasOperation_t, int, int, const float*, const __half* const*, int, const __half* const*, int, const float*, __half* const*, int, int)) \
  FN(HSSgemvBatched, cublasStatus_t, (cublasHandle_t, cublasOperation_t, int, int, const float*, const __half* const*, int, const __half* const*, int, const float*, float* const*, int, int)) \
  FN(TSSgemvBatched, cublasStatus_t, (cublasHandle_t, cublasOperation_t, int, int, const float*, const __nv_bfloat16* const*, int, const __nv_bfloat16* const*, int, const float*, float* const*, int, int)) \
  FN(TSTgemvBatched, cublasStatus_t, (cublasHandle_t, cublasOperation_t, int, int, const float*, const __nv_bfloat16* const*, int, const __nv_bfloat16* const*, int, const float*, __nv_bfloat16* const*, int, int)) \
  FN(HSHgemvBatched_64, cublasStatus_t, (cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const __half* const*, int64_t, const __half* const*, int64_t, const float*, __half* const*, int64_t, int64_t)) \
  FN(HSSgemvBatched_64, cublasStatus_t, (cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const __half* const*, int64_t, const __half* const*, int64_t, const float*, float* const*, int64_t, int64_t)) \
  FN(TSSgemvBatched_64, cublasStatus_t, (cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const __nv_bfloat16* const*, int64_t, const __nv_bfloat16* const*, int64_t, const float*, float* const*, int64_t, int64_t)) \
  FN(TSTgemvBatched_64, cublasStatus_t, (cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const __nv_bfloat16* const*, int64_t, const __nv_bfloat16* const*, int64_t, const float*, __nv_bfloat16* const*, int64_t, int64_t)) \
  FN(HSHgemvStridedBatched, cublasStatus_t, (cublasHandle_t, cublasOperation_t, int, int, const float*, const __half*, int, long long, const __half*, int, long long, const float*, __half*, int, long long, int)) \
  FN(HSSgemvStridedBatched, cublasStatus_t, (cublasHandle_t, cublasOperation_t, int, int, const float*, const __half*, int, long long, const __half*, int, long long, const float*, float*, int, long long, int)) \
  FN(TSSgemvStridedBatched, cublasStatus_t, (cublasHandle_t, cublasOperation_t, int, int, const float*, const __nv_bfloat16*, int, long long, const __nv_bfloat16*, int, long long, const float*, float*, int, long long, int)) \
  FN(TSTgemvStridedBatched, cublasStatus_t, (cublasHandle_t, cublasOperation_t, int, int, const float*, const __nv_bfloat16*, int, long long, const __nv_bfloat16*, int, long long, const float*, __nv_bfloat16*, int, long long, int)) \
  FN(HSHgemvStridedBatched_64, cublasStatus_t, (cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const __half*, int64_t, long long, const __half*, int64_t, long long, const float*, __half*, int64_t, long long, int64_t)) \
  FN(HSSgemvStridedBatched_64, cublasStatus_t, (cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const __half*, int64_t, long long, const __half*, int64_t, long long, const float*, float*, int64_t, long long, int64_t)) \
  FN(TSSgemvStridedBatched_64, cublasStatus_t, (cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const __nv_bfloat16*, int64_t, long long, const __nv_bfloat16*, int64_t, long long, const float*, float*, int64_t, long long, int64_t)) \
  FN(TSTgemvStridedBatched_64, cublasStatus_t, (cublasHandle_t, cublasOperation_t, int64_t, int64_t, const float*, const __nv_bfloat16*, int64_t, long long, const __nv_bfloat16*, int64_t, long long, const float*, __nv_bfloat16*, int64_t, long long, int64_t))

// ⚠ args 在 FN 调用里**已带外层括号**（保护逗号）→ 这里用 `(*)args` 而非 `(*)(args)`，
//   否则双括号 `(*(...))` → 「expected ';' before '('」（实测踩过）。
#define MGEMV_TYPEDEF(name, ret, args) using name##Fn = ret (*)args;
MGEMV_FN_LIST(MGEMV_TYPEDEF)
#undef MGEMV_TYPEDEF

cublasOperation_t OpOf(int trans) { return trans == 0 ? CUBLAS_OP_N : CUBLAS_OP_T; }

// 模式分派调用（fn = ProdSym/OffSym 的 void*；按模式 cast 到正确 typedef）。
cublasStatus_t CallBatched(MMode mode, void* fn, cublasHandle_t h, int trans, int m, int n,
                           const float* alpha, const void* Aarray, int lda, const void* xarray,
                           int incx, const float* beta, void* yarray, int incy, int batch) {
  switch (mode) {
    case kHSH: return ((HSHgemvBatchedFn)fn)(h, OpOf(trans), m, n, alpha, (const __half* const*)Aarray, lda, (const __half* const*)xarray, incx, beta, (__half* const*)yarray, incy, batch);
    case kHSS: return ((HSSgemvBatchedFn)fn)(h, OpOf(trans), m, n, alpha, (const __half* const*)Aarray, lda, (const __half* const*)xarray, incx, beta, (float* const*)yarray, incy, batch);
    case kTSS: return ((TSSgemvBatchedFn)fn)(h, OpOf(trans), m, n, alpha, (const __nv_bfloat16* const*)Aarray, lda, (const __nv_bfloat16* const*)xarray, incx, beta, (float* const*)yarray, incy, batch);
    case kTST: return ((TSTgemvBatchedFn)fn)(h, OpOf(trans), m, n, alpha, (const __nv_bfloat16* const*)Aarray, lda, (const __nv_bfloat16* const*)xarray, incx, beta, (__nv_bfloat16* const*)yarray, incy, batch);
  }
  return CUBLAS_STATUS_NOT_SUPPORTED;
}
cublasStatus_t CallBatched64(MMode mode, void* fn, cublasHandle_t h, int trans, int64_t m, int64_t n,
                             const float* alpha, const void* Aarray, int64_t lda, const void* xarray,
                             int64_t incx, const float* beta, void* yarray, int64_t incy, int64_t batch) {
  switch (mode) {
    case kHSH: return ((HSHgemvBatched_64Fn)fn)(h, OpOf(trans), m, n, alpha, (const __half* const*)Aarray, lda, (const __half* const*)xarray, incx, beta, (__half* const*)yarray, incy, batch);
    case kHSS: return ((HSSgemvBatched_64Fn)fn)(h, OpOf(trans), m, n, alpha, (const __half* const*)Aarray, lda, (const __half* const*)xarray, incx, beta, (float* const*)yarray, incy, batch);
    case kTSS: return ((TSSgemvBatched_64Fn)fn)(h, OpOf(trans), m, n, alpha, (const __nv_bfloat16* const*)Aarray, lda, (const __nv_bfloat16* const*)xarray, incx, beta, (float* const*)yarray, incy, batch);
    case kTST: return ((TSTgemvBatched_64Fn)fn)(h, OpOf(trans), m, n, alpha, (const __nv_bfloat16* const*)Aarray, lda, (const __nv_bfloat16* const*)xarray, incx, beta, (__nv_bfloat16* const*)yarray, incy, batch);
  }
  return CUBLAS_STATUS_NOT_SUPPORTED;
}
cublasStatus_t CallStrided(MMode mode, void* fn, cublasHandle_t h, int trans, int m, int n,
                           const float* alpha, const void* A, int lda, long long sA, const void* x,
                           int incx, long long sx, const float* beta, void* y, int incy, long long sy,
                           int batch) {
  switch (mode) {
    case kHSH: return ((HSHgemvStridedBatchedFn)fn)(h, OpOf(trans), m, n, alpha, (const __half*)A, lda, sA, (const __half*)x, incx, sx, beta, (__half*)y, incy, sy, batch);
    case kHSS: return ((HSSgemvStridedBatchedFn)fn)(h, OpOf(trans), m, n, alpha, (const __half*)A, lda, sA, (const __half*)x, incx, sx, beta, (float*)y, incy, sy, batch);
    case kTSS: return ((TSSgemvStridedBatchedFn)fn)(h, OpOf(trans), m, n, alpha, (const __nv_bfloat16*)A, lda, sA, (const __nv_bfloat16*)x, incx, sx, beta, (float*)y, incy, sy, batch);
    case kTST: return ((TSTgemvStridedBatchedFn)fn)(h, OpOf(trans), m, n, alpha, (const __nv_bfloat16*)A, lda, sA, (const __nv_bfloat16*)x, incx, sx, beta, (__nv_bfloat16*)y, incy, sy, batch);
  }
  return CUBLAS_STATUS_NOT_SUPPORTED;
}
cublasStatus_t CallStrided64(MMode mode, void* fn, cublasHandle_t h, int trans, int64_t m, int64_t n,
                             const float* alpha, const void* A, int64_t lda, long long sA, const void* x,
                             int64_t incx, long long sx, const float* beta, void* y, int64_t incy,
                             long long sy, int64_t batch) {
  switch (mode) {
    case kHSH: return ((HSHgemvStridedBatched_64Fn)fn)(h, OpOf(trans), m, n, alpha, (const __half*)A, lda, sA, (const __half*)x, incx, sx, beta, (__half*)y, incy, sy, batch);
    case kHSS: return ((HSSgemvStridedBatched_64Fn)fn)(h, OpOf(trans), m, n, alpha, (const __half*)A, lda, sA, (const __half*)x, incx, sx, beta, (float*)y, incy, sy, batch);
    case kTSS: return ((TSSgemvStridedBatched_64Fn)fn)(h, OpOf(trans), m, n, alpha, (const __nv_bfloat16*)A, lda, sA, (const __nv_bfloat16*)x, incx, sx, beta, (float*)y, incy, sy, batch);
    case kTST: return ((TSTgemvStridedBatched_64Fn)fn)(h, OpOf(trans), m, n, alpha, (const __nv_bfloat16*)A, lda, sA, (const __nv_bfloat16*)x, incx, sx, beta, (__nv_bfloat16*)y, incy, sy, batch);
  }
  return CUBLAS_STATUS_NOT_SUPPORTED;
}

// 符号名（产物 / 官方 dlsym 用；name = 真符号名 —— 坑#8）。
std::string BatchedName(MMode m) { return std::string("cublas") + ModeName(m) + "gemvBatched"; }
std::string Batched64Name(MMode m) { return std::string("cublas") + ModeName(m) + "gemvBatched_64"; }
std::string StridedName(MMode m) { return std::string("cublas") + ModeName(m) + "gemvStridedBatched"; }
std::string Strided64Name(MMode m) { return std::string("cublas") + ModeName(m) + "gemvStridedBatched_64"; }

// ════════════════════════════════════════════════════════════════════════════
// 数值 runner：StridedBatched（基址 + stride 元素数；contiguous stride）。
// 产物 vs CPU 参考（容差）+ 产物 vs 官方（容差）+ 跨运行逐位自洽。
// 返回产物调用次数（数值 1 + 自洽 1 = 2；官方调用不计钩子）。
// ════════════════════════════════════════════════════════════════════════════
int RunStridedMgemv(MMode mode, cublasHandle_t h, int trans, int m, int n, int lda,
                    long long sA, long long sx, long long sy, int batch, uint64_t seed,
                    int* failures, bool use64 = false) {
  const char* tag = ModeName(mode);  // 消息用模式名；变体（int/_64）由符号名体现。
  const int xlen = RedLen(trans, m, n);
  const int ylen = OutLen(trans, m, n);
  const int ye = YElemSize(mode);
  const size_t a_per = (size_t)lda * n;             // 每批 A 元素数
  const size_t a_n = (size_t)(batch > 1 ? (batch - 1) * (sA > 0 ? sA : 0) : 0) + a_per + 8;
  const size_t x_n = (size_t)((batch - 1) * (sx > 0 ? sx : 0)) + (size_t)xlen + 8;
  const size_t y_n = (size_t)((batch - 1) * (sy > 0 ? sy : 0)) + (size_t)ylen + 8;

  // float 源（全正 distinct）→ 打包存储 → 解码（存储精度，参考用）。
  std::vector<float> A_src(a_n, 0.0f), x_src(x_n, 0.0f), y0_src(y_n, 0.0f);
  for (size_t q = 0; q < A_src.size(); ++q) A_src[q] = GenPos((uint32_t)(q * 2654435761u + seed));
  for (size_t q = 0; q < x_src.size(); ++q) x_src[q] = GenPos((uint32_t)(q * 40503u + seed + 7u));
  for (size_t q = 0; q < y0_src.size(); ++q) y0_src[q] = GenPos((uint32_t)(q * 31337u + seed + 9u));
  const float alpha = GenF32((uint32_t)(seed * 1103515245u + 12345u));
  const float beta = GenF32((uint32_t)(seed * 69069u + 54321u));
  const std::vector<char> A_bytes = PackA(mode, A_src, false);
  const std::vector<char> x_bytes = PackA(mode, x_src, false);
  const std::vector<char> y_bytes = PackY(mode, y0_src, false);
  const std::vector<float> A_dec = ModeAisBf16(mode) ? UnpackT<__nv_bfloat16>(A_bytes)
                                                       : UnpackT<__half>(A_bytes);
  const std::vector<float> x_dec = ModeAisBf16(mode) ? UnpackT<__nv_bfloat16>(x_bytes)
                                                       : UnpackT<__half>(x_bytes);
  const std::vector<float> y_dec = UnpackY(mode, y_bytes);

  // 设备缓冲（产物 / 官方各一套 y，独立缓冲同输入）。
  DevBuf ab, xb, ypb, yob;
  if (!ab.Put(A_bytes.data(), A_bytes.size()) || !xb.Put(x_bytes.data(), x_bytes.size()) ||
      !ypb.Put(y_bytes.data(), y_bytes.size()) || !yob.Put(y_bytes.data(), y_bytes.size())) {
    ++*failures;
    std::fprintf(stderr, "    [strided %s] 设备缓冲建败\n", tag);
    return 0;
  }
  const std::string sname = use64 ? Strided64Name(mode) : StridedName(mode);
  void* prod_fn = ProdSym(sname.c_str());
  void* off_fn = OffSym(sname.c_str());
  if (prod_fn == nullptr || off_fn == nullptr) {
    ++*failures;
    std::fprintf(stderr, "    [strided %s] 符号缺失 prod=%p off=%p\n", tag, prod_fn, off_fn);
    return 0;
  }
  // use64 分派（int64 维度 vs int）—— 同一准入核 TryLocalMgemvStrided。
  // ⚠ ybuf 已是 void*（调用方传 DPw(ypb.ptr)）→ 直接传，不再过 DPw。
  auto do_call = [&](void* fn, void* ybuf) -> cublasStatus_t {
    if (use64) {
      return CallStrided64(mode, fn, h, trans, (int64_t)m, (int64_t)n, &alpha, DPc(ab.ptr),
                           (int64_t)lda, sA, DPc(xb.ptr), 1, sx, &beta, ybuf, 1, sy,
                           (int64_t)batch);
    }
    return CallStrided(mode, fn, h, trans, m, n, &alpha, DPc(ab.ptr), lda, sA, DPc(xb.ptr), 1, sx,
                       &beta, ybuf, 1, sy, batch);
  };
  const cublasStatus_t rc_p = do_call(prod_fn, DPw(ypb.ptr));
  SyncDefault();
  std::vector<char> yback(y_n * ye, 0);
  if (!ypb.Get(yback.data(), y_n * ye)) {
    ++*failures;
    std::fprintf(stderr, "    [strided %s] 产物读回失败\n", tag);
    return 1;
  }
  const std::vector<float> got_p = UnpackY(mode, yback);

  const cublasStatus_t rc_o = do_call(off_fn, DPw(yob.ptr));
  SyncDefault();
  std::vector<char> yback_o(y_n * ye, 0);
  yob.Get(yback_o.data(), y_n * ye);
  const std::vector<float> got_o = UnpackY(mode, yback_o);

  // 逐批对照（第 b 批：A/x 偏移 b*stride 元素；y 偏移 b*sy 元素）。
  const double rtol = ModeRtol(mode);
  for (int b = 0; b < batch; ++b) {
    const size_t a_off = (size_t)(b * sA);
    const size_t x_off = (size_t)(b * sx);
    const size_t y_off = (size_t)(b * sy);
    const std::vector<double> ref = RefMgemv(
        m, n, std::vector<float>(A_dec.begin() + a_off, A_dec.begin() + a_off + a_per), lda, trans,
        std::vector<float>(x_dec.begin() + x_off, x_dec.begin() + x_off + xlen), alpha,
        std::vector<float>(y_dec.begin() + y_off, y_dec.begin() + y_off + ylen), beta);
    std::vector<float> gp(got_p.begin() + y_off, got_p.begin() + y_off + ylen);
    std::vector<float> go(got_o.begin() + y_off, got_o.begin() + y_off + ylen);
    const double e_ref = RelErrF(gp, ref);
    const double e_off = RelErrFF(gp, go);
    if (rc_p != CUBLAS_STATUS_SUCCESS || !(e_ref <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [strided %s b=%d vs ref] rc=%d e=%.3e rtol=%.0e\n", tag, b,
                   (int)rc_p, e_ref, rtol);
    }
    if (rc_o != CUBLAS_STATUS_SUCCESS || !(e_off <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [strided %s b=%d vs off] rc_o=%d e=%.3e\n", tag, b, (int)rc_o,
                   e_off);
    }
  }
  // 跨运行逐位自洽（重传 y0 → 再调产物 → 逐位一致；NaN 两侧一致）。
  ypb.Upload(y_bytes.data(), y_bytes.size());
  do_call(prod_fn, DPw(ypb.ptr));
  SyncDefault();
  std::vector<char> yback2(y_n * ye, 0);
  ypb.Get(yback2.data(), y_n * ye);
  const std::vector<float> got_p2 = UnpackY(mode, yback2);
  for (size_t i = 0; i < got_p.size() && i < got_p2.size(); ++i) {
    if (!SmEqualF(got_p[i], got_p2[i])) {
      ++*failures;
      std::fprintf(stderr, "    [strided %s] 自洽失败 y[%zu]\n", tag, i);
      break;
    }
  }
  return 2;  // 数值 1 + 自洽 1。
}

// ════════════════════════════════════════════════════════════════════════════
// 数值 runner：Batched（设备指针数组）。use64 → Batched_64（int64 维度）。
// ════════════════════════════════════════════════════════════════════════════
int RunBatchedMgemv(MMode mode, cublasHandle_t h, int trans, int m, int n, int lda, int batch,
                    uint64_t seed, bool use64, int* failures) {
  const char* tag = use64 ? "batched64" : "batched";
  const char* mn = ModeName(mode);
  const int xlen = RedLen(trans, m, n);
  const int ylen = OutLen(trans, m, n);
  const int ye = YElemSize(mode);
  const size_t a_per = (size_t)lda * n;

  std::vector<float> A_src(a_per * batch), x_src((size_t)xlen * batch), y0_src((size_t)ylen * batch);
  for (size_t q = 0; q < A_src.size(); ++q) A_src[q] = GenPos((uint32_t)(q * 2654435761u + seed));
  for (size_t q = 0; q < x_src.size(); ++q) x_src[q] = GenPos((uint32_t)(q * 40503u + seed + 7u));
  for (size_t q = 0; q < y0_src.size(); ++q) y0_src[q] = GenPos((uint32_t)(q * 31337u + seed + 9u));
  const float alpha = GenF32((uint32_t)(seed * 1103515245u + 12345u));
  const float beta = GenF32((uint32_t)(seed * 69069u + 54321u));

  // 逐批打包 + 设备缓冲 + 指针数组（产物 / 官方各一套 y）。
  std::vector<DevBuf> adb(batch), xdb(batch), ypb(batch), yob(batch);
  std::vector<uint64_t> hA(batch, 0), hX(batch, 0), hYp(batch, 0), hYo(batch, 0);
  std::vector<std::vector<float>> A_dec(batch), x_dec(batch), y_dec(batch);
  std::vector<std::vector<double>> ref(batch);
  for (int b = 0; b < batch; ++b) {
    std::vector<float> As(A_src.begin() + (size_t)b * a_per, A_src.begin() + (size_t)(b + 1) * a_per);
    std::vector<float> xs(x_src.begin() + (size_t)b * xlen, x_src.begin() + (size_t)(b + 1) * xlen);
    std::vector<float> ys(y0_src.begin() + (size_t)b * ylen, y0_src.begin() + (size_t)(b + 1) * ylen);
    const std::vector<char> Ab = PackA(mode, As, false);
    const std::vector<char> xb = PackA(mode, xs, false);
    const std::vector<char> yb = PackY(mode, ys, false);
    A_dec[b] = ModeAisBf16(mode) ? UnpackT<__nv_bfloat16>(Ab) : UnpackT<__half>(Ab);
    x_dec[b] = ModeAisBf16(mode) ? UnpackT<__nv_bfloat16>(xb) : UnpackT<__half>(xb);
    y_dec[b] = UnpackY(mode, yb);
    ref[b] = RefMgemv(m, n, A_dec[b], lda, trans, x_dec[b], alpha, y_dec[b], beta);
    if (!adb[b].Put(Ab.data(), Ab.size()) || !xdb[b].Put(xb.data(), xb.size()) ||
        !ypb[b].Put(yb.data(), yb.size()) || !yob[b].Put(yb.data(), yb.size())) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s b=%d] 设备缓冲建败\n", tag, mn, b);
      return 0;
    }
    hA[b] = adb[b].ptr; hX[b] = xdb[b].ptr; hYp[b] = ypb[b].ptr; hYo[b] = yob[b].ptr;
  }
  DevBuf aar, xar, yar, yaroff;
  if (!aar.Put(hA.data(), batch * sizeof(uint64_t)) || !xar.Put(hX.data(), batch * sizeof(uint64_t)) ||
      !yar.Put(hYp.data(), batch * sizeof(uint64_t)) ||
      !yaroff.Put(hYo.data(), batch * sizeof(uint64_t))) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 指针数组上传败\n", tag, mn);
    return 0;
  }
  const std::string pname = use64 ? Batched64Name(mode) : BatchedName(mode);
  void* prod_fn = ProdSym(pname.c_str());
  void* off_fn = OffSym(pname.c_str());
  if (prod_fn == nullptr || off_fn == nullptr) {
    ++*failures;
    std::fprintf(stderr, "    [%s %s] 符号缺失\n", tag, mn);
    return 0;
  }
  const cublasStatus_t rc_p = use64
      ? CallBatched64(mode, prod_fn, h, trans, m, n, &alpha, DPc(aar.ptr), lda, DPc(xar.ptr), 1,
                      &beta, DPw(yar.ptr), 1, batch)
      : CallBatched(mode, prod_fn, h, trans, m, n, &alpha, DPc(aar.ptr), lda, DPc(xar.ptr), 1,
                    &beta, DPw(yar.ptr), 1, batch);
  SyncDefault();
  const cublasStatus_t rc_o = use64
      ? CallBatched64(mode, off_fn, h, trans, m, n, &alpha, DPc(aar.ptr), lda, DPc(xar.ptr), 1,
                      &beta, DPw(yaroff.ptr), 1, batch)
      : CallBatched(mode, off_fn, h, trans, m, n, &alpha, DPc(aar.ptr), lda, DPc(xar.ptr), 1,
                    &beta, DPw(yaroff.ptr), 1, batch);
  SyncDefault();

  const double rtol = ModeRtol(mode);
  std::vector<float> got_p((size_t)ylen), got_p2((size_t)ylen);
  for (int b = 0; b < batch; ++b) {
    std::vector<char> yb((size_t)ylen * ye, 0), ybo((size_t)ylen * ye, 0);
    ypb[b].Get(yb.data(), yb.size());
    yob[b].Get(ybo.data(), ybo.size());
    const std::vector<float> gp = UnpackY(mode, yb);
    const std::vector<float> go = UnpackY(mode, ybo);
    const double e_ref = RelErrF(gp, ref[b]);
    const double e_off = RelErrFF(gp, go);
    if (rc_p != CUBLAS_STATUS_SUCCESS || !(e_ref <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s b=%d vs ref] rc=%d e=%.3e rtol=%.0e\n", tag, mn, b,
                   (int)rc_p, e_ref, rtol);
    }
    if (rc_o != CUBLAS_STATUS_SUCCESS || !(e_off <= rtol)) {
      ++*failures;
      std::fprintf(stderr, "    [%s %s b=%d vs off] rc_o=%d e=%.3e\n", tag, mn, b, (int)rc_o,
                   e_off);
    }
    if (b == 0) got_p = gp;
  }
  // 跨运行逐位自洽（重传 batch0 y0 → 再调产物 → 逐位一致）。
  {
    std::vector<float> ys(y0_src.begin(), y0_src.begin() + ylen);
    const std::vector<char> yb = PackY(mode, ys, false);
    ypb[0].Upload(yb.data(), yb.size());
    use64 ? CallBatched64(mode, prod_fn, h, trans, m, n, &alpha, DPc(aar.ptr), lda, DPc(xar.ptr),
                          1, &beta, DPw(yar.ptr), 1, batch)
          : CallBatched(mode, prod_fn, h, trans, m, n, &alpha, DPc(aar.ptr), lda, DPc(xar.ptr), 1,
                        &beta, DPw(yar.ptr), 1, batch);
    SyncDefault();
    std::vector<char> yback2((size_t)ylen * ye, 0);
    ypb[0].Get(yback2.data(), yback2.size());
    got_p2 = UnpackY(mode, yback2);
    for (size_t i = 0; i < got_p.size() && i < got_p2.size(); ++i) {
      if (!SmEqualF(got_p[i], got_p2[i])) {
        ++*failures;
        std::fprintf(stderr, "    [%s %s] 自洽失败 y[%zu]\n", tag, mn, i);
        break;
      }
    }
  }
  return 2;
}

// ════════════════════════════════════════════════════════════════════════════
// 状态机 runner：产物 vs 官方 observable 逐组合（clean 逐位 / NaN 两侧一致）。
// strided batch=1（m=2 n=2 lda=2；A=[1,2,3,4] 列主序，x=[1,1]，y0=[7,7]）。
// ════════════════════════════════════════════════════════════════════════════
void RunSmMgemv(MMode mode, cublasHandle_t h, int ai, int bi, const char* poison, int* failures) {
  const int m = 2, n = 2, lda = 2;
  const int ye = YElemSize(mode);
  std::vector<float> A = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> x = {1.0f, 1.0f};
  std::vector<float> y0 = {7.0f, 7.0f};
  const bool a_nan = std::strcmp(poison, "anan") == 0;
  const bool x_nan = std::strcmp(poison, "xnan") == 0;
  const bool y_nan = std::strcmp(poison, "ynan") == 0;
  if (a_nan) { A[0] = NanF(); A[2] = NanF(); }
  if (x_nan) { x[0] = NanF(); }
  if (y_nan) { y0[0] = NanF(); y0[1] = NanF(); }
  const float alpha = ai ? 1.0f : 0.0f;
  const float beta = bi ? 1.0f : 0.0f;

  const std::vector<char> Ab = PackA(mode, A, a_nan);
  const std::vector<char> xb = PackA(mode, x, x_nan);
  const std::vector<char> yb = PackY(mode, y0, y_nan);
  DevBuf ab, xb_, ypb, yob;
  if (!ab.Put(Ab.data(), Ab.size()) || !xb_.Put(xb.data(), xb.size()) ||
      !ypb.Put(yb.data(), yb.size()) || !yob.Put(yb.data(), yb.size())) {
    ++*failures;
    std::fprintf(stderr, "    [sm %s] 设备缓冲建败\n", ModeName(mode));
    return;
  }
  void* prod_fn = ProdSym(StridedName(mode).c_str());
  void* off_fn = OffSym(StridedName(mode).c_str());
  if (prod_fn == nullptr || off_fn == nullptr) {
    ++*failures;
    std::fprintf(stderr, "    [sm %s] 符号缺失\n", ModeName(mode));
    return;
  }
  CallStrided(mode, prod_fn, h, 0, m, n, &alpha, DPc(ab.ptr), lda, 0, DPc(xb_.ptr), 1, 0, &beta,
              DPw(ypb.ptr), 1, 0, 1);
  CallStrided(mode, off_fn, h, 0, m, n, &alpha, DPc(ab.ptr), lda, 0, DPc(xb_.ptr), 1, 0, &beta,
              DPw(yob.ptr), 1, 0, 1);
  SyncDefault();
  // ⚠ 读回宽度 = 分配宽度（m 元素；Get 拒绝超量 —— 坑#3 空洞通过假绿）。
  std::vector<char> ybp((size_t)m * ye, 0), ybo((size_t)m * ye, 0);
  const bool ok_p = ypb.Get(ybp.data(), ybp.size());
  const bool ok_o = yob.Get(ybo.data(), ybo.size());
  if (!ok_p || !ok_o) {
    ++*failures;
    std::fprintf(stderr, "    [sm %s] 读回失败\n", ModeName(mode));
    return;
  }
  const std::vector<float> gp = UnpackY(mode, ybp);
  const std::vector<float> go = UnpackY(mode, ybo);
  for (int i = 0; i < m; ++i) {
    if (!SmEqualF(gp[(size_t)i], go[(size_t)i])) {
      ++*failures;
      std::fprintf(stderr, "    [sm %s a%db%d_%s] observable 不一致 y[%d]（产物 %g != 官方 %g）\n",
                   ModeName(mode), ai, bi, poison, i, gp[(size_t)i], go[(size_t)i]);
    }
  }
}

}  // namespace

// ── 退化路由小工具：产物/官方同输入 → rc 一致 + 指定原因计数 +1 + local 不动 ────
void RunRouteMgemv(const MgemvHooks& hooks, const char* name, int reason,
                   const std::function<cublasStatus_t()>& prod_call,
                   const std::function<cublasStatus_t()>& off_call, int* failures) {
  const MgemvSnapshot before = SnapshotHooks(hooks);
  const cublasStatus_t rc_p = prod_call();
  const cublasStatus_t rc_o = off_call();
  const MgemvSnapshot after = SnapshotHooks(hooks);
  if (rc_p != rc_o) {
    ++*failures;
    std::fprintf(stderr, "    [route %s] rc 不一致：产物=%d 官方=%d\n", name, (int)rc_p, (int)rc_o);
  }
  const unsigned long long d_reject =
      after.reject[static_cast<size_t>(reason)] - before.reject[static_cast<size_t>(reason)];
  if (d_reject != 1) {
    ++*failures;
    std::fprintf(stderr, "    [route %s] reason=%d 计数 Δ=%llu（期望 1）\n", name, reason, d_reject);
  }
  if (after.local != before.local) {
    ++*failures;
    std::fprintf(stderr, "    [route %s] local 动了（%llu → %llu）\n", name, before.local,
                 after.local);
  }
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 1：StridedBatched 容差（4 模式 × N + HSH T + HSH stride=0 + TSS _64）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMgemvFamily, StridedTolerance) {
  MgemvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int m = 4, n = 6, lda = 5;
  const long long sA = (long long)lda * n;  // contiguous：每批 A = lda*n 元素
  uint64_t seed = 500;
  // 4 模式 × trans N（xlen=n, ylen=m）。
  for (int mi = 0; mi < 4; ++mi) {
    RunStridedMgemv((MMode)mi, h, 0, m, n, lda, sA, (long long)n, (long long)m, 3, seed++,
                    &failures);
  }
  // HSH × trans T（xlen=m, ylen=n）。
  RunStridedMgemv(kHSH, h, 1, m, n, lda, sA, (long long)m, (long long)n, 3, seed++, &failures);
  // HSH × stride=0（全批共享同一块 —— 探针 str_HSH_n_zero batch0 健康）。
  RunStridedMgemv(kHSH, h, 0, m, n, lda, 0, 0, 0, 3, seed++, &failures);
  // TSS × StridedBatched_64（int64 维度）。
  RunStridedMgemv(kTSS, h, 0, m, n, lda, sA, (long long)n, (long long)m, 3, seed++, &failures,
                  /*use64=*/true);

  // 钩子 Δ：7 case × 2 产物调用 = 14 local；hsh=6（N+T+zero）、hss=2、tss=4（N+64）、
  // tst=2（每次调用 +1，非每批）。
  const MgemvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 14 || snap.hsh != 6 || snap.hss != 2 || snap.tss != 4 || snap.tst != 2) {
    ++failures;
    std::fprintf(stderr,
                 "    [hooks] local=%llu hsh=%llu hss=%llu tss=%llu tst=%llu（期望 14/6/2/4/2）\n",
                 snap.local, snap.hsh, snap.hss, snap.tss, snap.tst);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 2：Batched 容差（4 模式 × N + HSH T + HSS _64；真设备指针数组）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMgemvFamily, BatchedTolerance) {
  MgemvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  const int m = 4, n = 6, lda = 5;
  uint64_t seed = 600;
  for (int mi = 0; mi < 4; ++mi) {
    RunBatchedMgemv((MMode)mi, h, 0, m, n, lda, 3, seed++, false, &failures);
  }
  RunBatchedMgemv(kHSH, h, 1, m, n, lda, 3, seed++, false, &failures);   // trans T
  RunBatchedMgemv(kHSS, h, 0, m, n, lda, 3, seed++, true, &failures);    // Batched_64

  // 钩子 Δ：6 case × 2 = 12 local；hsh=4（N+T）、hss=4（N+64）、tss=2、tst=2。
  const MgemvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 12 || snap.hsh != 4 || snap.hss != 4 || snap.tss != 2 || snap.tst != 2) {
    ++failures;
    std::fprintf(stderr,
                 "    [hooks] local=%llu hsh=%llu hss=%llu tss=%llu tst=%llu（期望 12/4/4/2/2）\n",
                 snap.local, snap.hsh, snap.hss, snap.tss, snap.tst);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 3：alpha/beta 短状态机复刻（4 模式 × 关键 5 格；产物 observable == 官方）
// 官方状态机 = gemv 约定（探针钉死）：a0b0→y:=0 不读 / a0b1→beta·y / a1b0→alpha·acc
// 不读 y / a1b1→全读 NaN / a1b1_none→clean。新内核同约定。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMgemvFamily, StateMachineReplication) {
  MgemvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  static const struct { int ai, bi; const char* poison; } kCases[5] = {
      {0, 0, "anan"},  // y:=0（A 毒化不读 → 无 NaN）
      {0, 1, "anan"},  // beta·y（A 不读 → clean）
      {1, 0, "ynan"},  // alpha·acc（y 不读 → clean）
      {1, 1, "anan"},  // 全读 → NaN
      {1, 1, "none"},  // 全读 clean
  };
  for (int mi = 0; mi < 4; ++mi) {
    for (const auto& cc : kCases) {
      RunSmMgemv((MMode)mi, h, cc.ai, cc.bi, cc.poison, &failures);
    }
  }

  // 钩子 Δ：20 次产物调用（官方不计数）→ local=20；四族各 5。
  const MgemvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 20 || snap.hsh != 5 || snap.hss != 5 || snap.tss != 5 || snap.tst != 5) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu hsh=%llu hss=%llu tss=%llu tst=%llu（期望 20/5/5/5/5）\n",
                 snap.local, snap.hsh, snap.hss, snap.tss, snap.tst);
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 4：退化路由（探针实证官方健康 → 转发 + 计数 + rc 一致 + local 不动）
// ⚠ 用本批符号（cublasHSHgemv*）—— 坑#4。官方退化行为（~/sa0119/out/ 探针实证）：
//   m0/n0→rc=0、incx2→rc=0、transC→rc=0、trans7→rc=7（混合 gemv **校验** trans，
//   与 SA-0118 gemv 不校验不同）、lda<m→rc=7、batch0→rc=0、batchNeg(NULL 数组)→rc=7。
//   batchNeg 走 NULL 数组（准入先撞 null_pointer）；有效数组 + batchCount=-1 官方
//   rc=13 反常（坑#6）—— 避开。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMgemvFamily, ForwardDegenerateRouting) {
  MgemvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  if (OffSym("cublasHSHgemvStridedBatched") == nullptr) SKIP_TEST("官方 HSHgemvStridedBatched 缺失");
  if (OffSym("cublasHSHgemvBatched") == nullptr) SKIP_TEST("官方 HSHgemvBatched 缺失");
  hooks.reset();
  int failures = 0;

  // HSH strided 缓冲（A half lda*n、x half n、y half m）。
  const int m = 3, n = 5, lda = 4;
  std::vector<float> hA((size_t)lda * n + 8, 1.0f), hx(n + 2, 1.0f), hy(m + 2, 0.0f);
  const std::vector<char> Ab = PackA(kHSH, hA, false);
  const std::vector<char> xb = PackA(kHSH, hx, false);
  const std::vector<char> yb = PackY(kHSH, hy, false);
  DevBuf ab, xb_, ypb, yob;
  ASSERT_TRUE(ab.Put(Ab.data(), Ab.size()));
  ASSERT_TRUE(xb_.Put(xb.data(), xb.size()));
  ASSERT_TRUE(ypb.Put(yb.data(), yb.size()));
  ASSERT_TRUE(yob.Put(yb.data(), yb.size()));
  const float alpha = 1.0f, beta = 0.0f;
  void* S = ProdSym("cublasHSHgemvStridedBatched");
  void* S_off = OffSym("cublasHSHgemvStridedBatched");
  void* B = ProdSym("cublasHSHgemvBatched");
  void* B_off = OffSym("cublasHSHgemvBatched");
  ASSERT_TRUE(S != nullptr && S_off != nullptr && B != nullptr && B_off != nullptr);
  const __half* A = reinterpret_cast<const __half*>(DPc(ab.ptr));
  const __half* X = reinterpret_cast<const __half*>(DPc(xb_.ptr));
  __half* YP = reinterpret_cast<__half*>(DPw(ypb.ptr));
  __half* YO = reinterpret_cast<__half*>(DPw(yob.ptr));

  // ① m=0（shape_nonpositive；官方 rc=0）。
  RunRouteMgemv(hooks, "m0", kMgemvRejectShapeNonPositive,
                [&] { return CallStrided(kHSH, S, h, 0, 0, n, &alpha, DPc(ab.ptr), lda, 0, DPc(xb_.ptr), 1, 0, &beta, YP, 1, 0, 1); },
                [&] { return CallStrided(kHSH, S_off, h, 0, 0, n, &alpha, DPc(ab.ptr), lda, 0, DPc(xb_.ptr), 1, 0, &beta, YO, 1, 0, 1); },
                &failures);
  // ② n=0（shape_nonpositive；官方 rc=0）。
  RunRouteMgemv(hooks, "n0", kMgemvRejectShapeNonPositive,
                [&] { return CallStrided(kHSH, S, h, 0, m, 0, &alpha, DPc(ab.ptr), lda, 0, DPc(xb_.ptr), 1, 0, &beta, YP, 1, 0, 1); },
                [&] { return CallStrided(kHSH, S_off, h, 0, m, 0, &alpha, DPc(ab.ptr), lda, 0, DPc(xb_.ptr), 1, 0, &beta, YO, 1, 0, 1); },
                &failures);
  // ③ incx=2（inc_not_one；官方 rc=0）。
  RunRouteMgemv(hooks, "incx2", kMgemvRejectIncNotOne,
                [&] { return CallStrided(kHSH, S, h, 0, m, n, &alpha, DPc(ab.ptr), lda, 0, DPc(xb_.ptr), 2, 0, &beta, YP, 1, 0, 1); },
                [&] { return CallStrided(kHSH, S_off, h, 0, m, n, &alpha, DPc(ab.ptr), lda, 0, DPc(xb_.ptr), 2, 0, &beta, YO, 1, 0, 1); },
                &failures);
  // ④ trans=C（trans_unsupported；官方 rc=0 按 T）。CallStrided 只认 0/1 → 直调官方枚举。
  RunRouteMgemv(hooks, "transC", kMgemvRejectTransUnsupported,
                [&] { return ((HSHgemvStridedBatchedFn)S)(h, CUBLAS_OP_C, m, n, &alpha, A, lda, 0, X, 1, 0, &beta, YP, 1, 0, 1); },
                [&] { return ((HSHgemvStridedBatchedFn)S_off)(h, CUBLAS_OP_C, m, n, &alpha, A, lda, 0, X, 1, 0, &beta, YO, 1, 0, 1); },
                &failures);
  // ⑤ trans=7（非法枚举；trans_unsupported；官方 **rc=7** —— 混合 gemv 校验 trans）。
  RunRouteMgemv(hooks, "trans7", kMgemvRejectTransUnsupported,
                [&] { return ((HSHgemvStridedBatchedFn)S)(h, (cublasOperation_t)7, m, n, &alpha, A, lda, 0, X, 1, 0, &beta, YP, 1, 0, 1); },
                [&] { return ((HSHgemvStridedBatchedFn)S_off)(h, (cublasOperation_t)7, m, n, &alpha, A, lda, 0, X, 1, 0, &beta, YO, 1, 0, 1); },
                &failures);
  // ⑥ lda < m（leading_dim；官方 rc=7）。
  RunRouteMgemv(hooks, "lda_bad", kMgemvRejectLeadingDim,
                [&] { return CallStrided(kHSH, S, h, 0, 4, 3, &alpha, DPc(ab.ptr), 3, 0, DPc(xb_.ptr), 1, 0, &beta, YP, 1, 0, 1); },
                [&] { return CallStrided(kHSH, S_off, h, 0, 4, 3, &alpha, DPc(ab.ptr), 3, 0, DPc(xb_.ptr), 1, 0, &beta, YO, 1, 0, 1); },
                &failures);
  // ⑦ batchCount=0 + 有效 dummy 数组（batch_count；官方 rc=0 no-op）。
  std::vector<uint64_t> dummy_arr(1, 0);
  DevBuf dummy;
  ASSERT_TRUE(dummy.Put(dummy_arr.data(), dummy_arr.size() * 8));
  const void* dummy_ptr = DPc(dummy.ptr);
  RunRouteMgemv(hooks, "batch0", kMgemvRejectBatchCount,
                [&] { return CallBatched(kHSH, B, h, 0, m, n, &alpha, dummy_ptr, lda, dummy_ptr, 1, &beta, const_cast<void*>(dummy_ptr), 1, 0); },
                [&] { return CallBatched(kHSH, B_off, h, 0, m, n, &alpha, dummy_ptr, lda, dummy_ptr, 1, &beta, const_cast<void*>(dummy_ptr), 1, 0); },
                &failures);
  // ⑧ batchCount=-1 + NULL 数组（null_pointer 先撞；官方 rc=7）。
  RunRouteMgemv(hooks, "batchNeg", kMgemvRejectNullPointer,
                [&] { return CallBatched(kHSH, B, h, 0, m, n, &alpha, nullptr, lda, nullptr, 1, &beta, nullptr, 1, -1); },
                [&] { return CallBatched(kHSH, B_off, h, 0, m, n, &alpha, nullptr, lda, nullptr, 1, &beta, nullptr, 1, -1); },
                &failures);

  // 钩子 Δ：local 不动；null_pointer×1 + trans×2 + shape×2 + inc×1 + lda×1 + batch×1 = 8。
  const MgemvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 0) {
    ++failures;
    std::fprintf(stderr, "    [hooks] local=%llu（期望 0 —— 全部转发）\n", snap.local);
  }
  const unsigned long long expect_reject[kMgemvReasonCount] = {
      0, 1, 2, 2, 1, 1, 0, 1, 0, 0, 0, 0, 0};
  for (int i = 0; i < kMgemvReasonCount; ++i) {
    if (snap.reject[static_cast<size_t>(i)] != expect_reject[i]) {
      ++failures;
      std::fprintf(stderr, "    [hooks] reject[%s]=%llu（期望 %llu）\n",
                   opencuda::cublas::MgemvRejectReasonName(i), snap.reject[static_cast<size_t>(i)],
                   expect_reject[i]);
    }
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 5：DEVICE 指针模式（设备标量缓冲 —— SA-0117 坑#2）→ 转发 + 恢复 HOST
// ⚠ 官方 DEVICE 工作正确（devmode 探针 rc=0）→ d3 政策转发。走本批符号 HSH strided。
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMgemvFamily, DeviceModeForward) {
  MgemvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  if (OffSym("cublasHSHgemvStridedBatched") == nullptr) SKIP_TEST("官方 HSHgemvStridedBatched 缺失");
  hooks.reset();
  int failures = 0;

  const int m = 3, n = 5, lda = 4;
  std::vector<float> hA((size_t)lda * n + 8, 0.0f);
  for (size_t j = 0; j < (size_t)n; ++j)
    for (size_t i = 0; i < (size_t)m; ++i) hA[j * lda + i] = (float)(j * m + i + 1);
  std::vector<float> hx(n, 1.0f), hy0(m, 7.0f);
  const std::vector<char> Ab = PackA(kHSH, hA, false);
  const std::vector<char> xb = PackA(kHSH, hx, false);
  const std::vector<char> yb = PackY(kHSH, hy0, false);
  // 参考（fp64 累加；HSH 输出 half → 量化到 half 再比）。
  std::vector<float> A_dec = UnpackT<__half>(Ab), x_dec = UnpackT<__half>(xb);
  std::vector<double> href = RefMgemv(m, n, A_dec, lda, 0, x_dec, 2.0f,
                                      std::vector<float>(m, 7.0f), 3.0f);
  DevBuf ab, xb_, ypb, yob, al, be;
  ASSERT_TRUE(ab.Put(Ab.data(), Ab.size()));
  ASSERT_TRUE(xb_.Put(xb.data(), xb.size()));
  ASSERT_TRUE(ypb.Put(yb.data(), yb.size()));
  ASSERT_TRUE(yob.Put(yb.data(), yb.size()));
  // ⚠ DEVICE 标量**必须设备缓冲**（host stack 污染同进程后续 create —— 坑#2）。
  std::vector<float> halpha(1, 2.0f), hbeta(1, 3.0f);
  ASSERT_TRUE(al.Put(halpha.data(), 4));
  ASSERT_TRUE(be.Put(hbeta.data(), 4));
  void* S = ProdSym("cublasHSHgemvStridedBatched");
  void* S_off = OffSym("cublasHSHgemvStridedBatched");
  ASSERT_TRUE(S != nullptr && S_off != nullptr);
  const __half* A = reinterpret_cast<const __half*>(DPc(ab.ptr));
  const __half* X = reinterpret_cast<const __half*>(DPc(xb_.ptr));
  const float* aD = reinterpret_cast<const float*>(DPc(al.ptr));
  const float* bD = reinterpret_cast<const float*>(DPc(be.ptr));
  __half* YP = reinterpret_cast<__half*>(DPw(ypb.ptr));
  __half* YO = reinterpret_cast<__half*>(DPw(yob.ptr));

  ASSERT_EQ(OffSetPointerMode()(h, CUBLAS_POINTER_MODE_DEVICE), CUBLAS_STATUS_SUCCESS);
  const MgemvSnapshot before = SnapshotHooks(hooks);
  const cublasStatus_t rc_p =
      ((HSHgemvStridedBatchedFn)S)(h, CUBLAS_OP_N, m, n, aD, A, lda, 0, X, 1, 0, bD, YP, 1, 0, 1);
  SyncDefault();
  const cublasStatus_t rc_o =
      ((HSHgemvStridedBatchedFn)S_off)(h, CUBLAS_OP_N, m, n, aD, A, lda, 0, X, 1, 0, bD, YO, 1, 0, 1);
  SyncDefault();
  ASSERT_EQ(OffSetPointerMode()(h, CUBLAS_POINTER_MODE_HOST), CUBLAS_STATUS_SUCCESS);

  if (rc_p != rc_o || rc_p != CUBLAS_STATUS_SUCCESS) {
    ++failures;
    std::fprintf(stderr, "    [devmode] rc 产物=%d 官方=%d（期望都 0）\n", (int)rc_p, (int)rc_o);
  }
  const MgemvSnapshot after = SnapshotHooks(hooks);
  if (after.reject[kMgemvRejectDeviceMode] - before.reject[kMgemvRejectDeviceMode] != 1 ||
      after.local != before.local) {
    ++failures;
    std::fprintf(stderr, "    [devmode] device_mode Δ=%llu local Δ=%llu（期望 1/0）\n",
                 after.reject[kMgemvRejectDeviceMode] - before.reject[kMgemvRejectDeviceMode],
                 after.local - before.local);
  }
  // 恢复 HOST 后 sanity：local 路径恢复（重传 y0 —— in-place 自清理）。
  ASSERT_TRUE(ypb.Upload(yb.data(), yb.size()));
  const float alpha = 2.0f, beta = 3.0f;
  const cublasStatus_t rc_s =
      ((HSHgemvStridedBatchedFn)S)(h, CUBLAS_OP_N, m, n, &alpha, A, lda, 0, X, 1, 0, &beta, YP, 1, 0, 1);
  SyncDefault();
  std::vector<char> yback((size_t)m * 2, 0);
  ypb.Get(yback.data(), yback.size());
  const std::vector<float> got = UnpackT<__half>(yback);
  const double e = RelErrF(got, href);
  if (rc_s != CUBLAS_STATUS_SUCCESS || !(e <= 1e-2)) {  // HSH rtol=1e-2（half 输出量化）
    ++failures;
    std::fprintf(stderr, "    [devmode sanity] rc=%d e=%.3e\n", (int)rc_s, e);
  }
  const MgemvSnapshot final_snap = SnapshotHooks(hooks);
  if (final_snap.local != before.local + 1) {
    ++failures;
    std::fprintf(stderr, "    [devmode sanity] local 没动\n");
  }
  OffDestroy()(h);
  EXPECT_EQ(failures, 0);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 6：binding（16 符号 STB_GLOBAL + defined；W→T 证明）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMgemvFamily, BindingAll16AreGlobal) {
  if (ProductHandle() == nullptr) SKIP_TEST("找不到产物 libcublas.so.13");
  const std::string path = ProductPath();
  static const char* const kNames[16] = {
      "cublasHSHgemvBatched", "cublasHSSgemvBatched", "cublasTSSgemvBatched", "cublasTSTgemvBatched",
      "cublasHSHgemvBatched_64", "cublasHSSgemvBatched_64", "cublasTSSgemvBatched_64", "cublasTSTgemvBatched_64",
      "cublasHSHgemvStridedBatched", "cublasHSSgemvStridedBatched", "cublasTSSgemvStridedBatched", "cublasTSTgemvStridedBatched",
      "cublasHSHgemvStridedBatched_64", "cublasHSSgemvStridedBatched_64", "cublasTSSgemvStridedBatched_64", "cublasTSTgemvStridedBatched_64",
  };
  int global_defined = 0;
  for (const char* name : kNames) {
    const auto info = QueryDynamicSymbol(path, name);
    if (info.binding == SymbolBinding::kGlobal && info.defined) ++global_defined;
  }
  EXPECT_EQ(global_defined, 16);
}

// ════════════════════════════════════════════════════════════════════════════
// 用例 7：reset 全清零
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMgemvFamily, ResetZeroesAllCounters) {
  MgemvHooks hooks;
  std::string err;
  if (!GpuPrerequisites(&hooks, &err)) SKIP_TEST(err);
  cublasHandle_t h = nullptr;
  if (OffCreate()(&h) != CUBLAS_STATUS_SUCCESS) SKIP_TEST("create 失败");
  hooks.reset();
  int failures = 0;

  // 制造计数：1 次 local（HSH strided 合法调用）+ 1 次拒绝（m=0）。
  const int m = 3, n = 5, lda = 4;
  std::vector<float> hA((size_t)lda * n + 8, 1.0f), hx(n + 2, 1.0f), hy(m + 2, 0.0f);
  const std::vector<char> Ab = PackA(kHSH, hA, false), xb = PackA(kHSH, hx, false),
                        yb = PackY(kHSH, hy, false);
  DevBuf ab, xb_, yb_;
  ASSERT_TRUE(ab.Put(Ab.data(), Ab.size()));
  ASSERT_TRUE(xb_.Put(xb.data(), xb.size()));
  ASSERT_TRUE(yb_.Put(yb.data(), yb.size()));
  const float alpha = 1.0f, beta = 0.0f;
  void* S = ProdSym("cublasHSHgemvStridedBatched");
  ASSERT_TRUE(S != nullptr);
  CallStrided(kHSH, S, h, 0, m, n, &alpha, DPc(ab.ptr), lda, 0, DPc(xb_.ptr), 1, 0, &beta,
              DPw(yb_.ptr), 1, 0, 1);
  SyncDefault();
  CallStrided(kHSH, S, h, 0, 0, n, &alpha, DPc(ab.ptr), lda, 0, DPc(xb_.ptr), 1, 0, &beta,
              DPw(yb_.ptr), 1, 0, 1);
  SyncDefault();
  MgemvSnapshot snap = SnapshotHooks(hooks);
  if (snap.local != 1 || snap.hsh != 1 || snap.reject[kMgemvRejectShapeNonPositive] != 1) {
    ++failures;
    std::fprintf(stderr, "    [reset 前] local=%llu hsh=%llu shape=%llu（期望 1/1/1）\n", snap.local,
                 snap.hsh, snap.reject[kMgemvRejectShapeNonPositive]);
  }

  hooks.reset();
  snap = SnapshotHooks(hooks);
  bool all_zero =
      (snap.local == 0 && snap.hsh == 0 && snap.hss == 0 && snap.tss == 0 && snap.tst == 0);
  for (int i = 0; i < kMgemvReasonCount; ++i) {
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
// 用例 8：枚举契约（13 条名字 + 顺序钉死；越界防御）
// ════════════════════════════════════════════════════════════════════════════
TEST(CublasMgemvFamily, ReasonEnumLayoutIsStable) {
  MgemvHooks hooks;
  std::string err;
  if (!ResolveMgemvHooks(&hooks, &err)) SKIP_TEST(err);
  static const char* const kExpect[kMgemvReasonCount] = {
      "null_handle",      "null_pointer",     "trans_unsupported", "shape_nonpositive",
      "inc_not_one",      "leading_dim",      "dim_too_large",     "batch_count",
      "stride",           "device_mode",      "stream",            "device_array",
      "driver_launch",
  };
  int failures = 0;
  for (int i = 0; i < kMgemvReasonCount; ++i) {
    if (std::strcmp(opencuda::cublas::MgemvRejectReasonName(i), kExpect[i]) != 0) {
      ++failures;
      std::fprintf(stderr, "    [enum] #%d = %s（期望 %s）\n", i,
                   opencuda::cublas::MgemvRejectReasonName(i), kExpect[i]);
    }
  }
  if (hooks.reject(-1) != 0 || hooks.reject(kMgemvReasonCount) != 0) {
    ++failures;
    std::fprintf(stderr, "    [enum] 越界计数非 0\n");
  }
  EXPECT_EQ(failures, 0);
}