// OpenCuda · 单元测试 · cublasGemmEx 半精度本地准入的路由矩阵（SA-0097）
//
// 任务：T-cublas-gemmex-half-admit · SA-0097
//
// ── 这个文件测什么 ──────────────────────────────────────────────────────────
//
// SA-0097 给 cublasGemmEx 加强定义：把 torch 无 bias 的 fp16/bf16 GEMM 的真实
// 派发面（trace：(T,N) / R_16F×3 / COMPUTE_32F / algo∈{-1,99} / HOST /
// alpha=1·beta=0 / 紧 COL）准入到 LaunchGemmHalf/Bf16（bias=nullptr），其余转发。
// 本文件是**路由矩阵**的全覆盖（验证矩阵 #2）：
//
//   → local（本地内核真的启动 + C 真的被算成 k）：
//     1. fp16 (T,N) algo=99（torch 实发形态）→ half_launch +1，C≡k
//     2. fp16 (N,N) algo=-1（DEFAULT 哨兵也放行 —— PM 批准 {-1,99}）→ half +1
//     3. bf16 (T,N) algo=99 → bf16_launch +1（half 不动 —— 分核路由）
//     4. fp16 decode 形状 n=1 → gemv 计数 +1（SA-0096 GEMV 专用路径）
//   → forward（对应 reason 计数 +1，local 与 launch 都不动，rc 与官方一致）：
//     5. fp32 类型        → type
//     6. 混合类型         → type
//     7. computeType=16F  → compute_type
//     8. algo=ALGO0(钉死) → algo
//     9. alpha=2          → alpha_beta
//     10. beta=1          → alpha_beta
//     11. transa=C        → trans_a
//     12. transb=C        → trans_b
//     13. m=0             → shape_mnk
//     14. pointer=DEVICE  → pointer_mode
//     15. lda 过小        → leading_dim（官方实测回 INVALID_VALUE 不崩）
//     16. NULL handle     → null_handle（官方回 NOT_INITIALIZED，实测安全）
//     17. NULL 矩阵       → null_pointer（官方回 INVALID_VALUE，实测安全）
//   → 计数 reset 行为（18）+ 枚举契约（19，只追加不改动）。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 3 条：官方会段错误的路径不进用例 —— 错误路径（null handle / null 矩阵 /
//     invalid lda）全部经 ~/sa0097/probe/sa0097_error_path_probe.cc 实测安全
//     （官方回 1/7/7，ALL_CASES_SURVIVED，不崩）；
//   * 第 5 条：多出参 API 的出参原样透传 —— 本文件不涉及；
//   * 计数断言一律用**前后差值**（进程内累计值）；
//   * 句柄/设备缓冲用完即销毁（第 2 条自清理）。
//
// ── 为什么测的是「产物」而不是源文件 ────────────────────────────────────────
// 与 test_cublas_sgemm.cc / test_cublaslt_half_admit.cc 同一套路：dlopen 产物
// libcublas.so.13 → dlsym cublasGemmEx + opencuda_cublas_* 钩子；官方对象走改名副本。

#include <cublas_api.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <dlfcn.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "common/common_path.h"
#include "cublaslt/cublas_test_support.h"
#include "kernels/cuda_driver_test_support.h"
#include "libcudart/cublas/cublas_gemm_ex_admit_stats.h"
#include "test_framework.h"

namespace {

using opencuda::cublas_test::kCublasSoname;
using opencuda::cublas_test::OfficialSymbol;
using opencuda::kernel_test::DriverApi;
using opencuda::kernel_test::EnsureCurrentContext;
using opencuda::kernel_test::GetDriver;
using RejectReason = opencuda::cublas::GemmExRejectReason;
constexpr int kReasonCount = opencuda::cublas::kGemmExRejectReasonCount;

// ── 产物定位（libcublas.so.13 与本测试可执行文件同目录）───────────────────────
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
  if (dir.empty()) return std::string();
  const std::string path = dir + "/libcublas.so.13";
  return opencuda::common::FileExists(path) ? path : std::string();
}

void* ProductHandle() {
  static void* handle = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    const std::string path = ProductPath();
    if (!path.empty()) handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  }
  return handle;
}

// ── 产物侧符号（⚠️ cublasGemmEx 有 5 个 static inline 重载 → decltype 二义；
//    用显式 typedef，与 cublas_gemm_ex.cc 的兜底转发同款）──────────────────────
using GemmExFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType, int, const void*, cudaDataType,
    int, const void*, void*, cudaDataType, int, cublasComputeType_t, cublasGemmAlgo_t);
using RejectCountFn = unsigned long long (*)(int);
using LocalCountFn = unsigned long long (*)(void);
using ResetStatsFn = void (*)(void);
using LaunchCountFn = uint64_t (*)(void);

GemmExFn ProductGemmEx() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr : reinterpret_cast<GemmExFn>(dlsym(h, "cublasGemmEx"));
}
RejectCountFn ProductRejectCount() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<RejectCountFn>(
                            dlsym(h, "opencuda_cublas_gemmex_admit_reject_count"));
}
LocalCountFn ProductLocalCount() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<LocalCountFn>(
                            dlsym(h, "opencuda_cublas_gemmex_admit_local_count"));
}
ResetStatsFn ProductResetStats() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<ResetStatsFn>(
                            dlsym(h, "opencuda_cublas_gemmex_admit_reset_stats"));
}
LaunchCountFn ProductHalfLaunch() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<LaunchCountFn>(
                            dlsym(h, "opencuda_cublas_gemm_half_launch_count"));
}
LaunchCountFn ProductBf16Launch() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<LaunchCountFn>(
                            dlsym(h, "opencuda_cublas_gemm_bf16_launch_count"));
}
LaunchCountFn ProductGemvCount() {
  void* h = ProductHandle();
  return h == nullptr ? nullptr
                      : reinterpret_cast<LaunchCountFn>(
                            dlsym(h, "opencuda_cublas_gemm_half_gemv_count"));
}

// 官方那一份（改名副本）的裸函数指针。
using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);
using SetPointerModeFn = decltype(&::cublasSetPointerMode_v2);
GemmExFn OfficialGemmEx() { return OfficialSymbol<GemmExFn>(kCublasSoname, "cublasGemmEx"); }
CreateFn OfficialCreate() { return OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2"); }
DestroyFn OfficialDestroy() { return OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2"); }
SetPointerModeFn OfficialSetPointerMode() {
  return OfficialSymbol<SetPointerModeFn>(kCublasSoname, "cublasSetPointerMode_v2");
}

// ── 一个测试用例的配置 ──────────────────────────────────────────────────────
struct GemmExCase {
  cudaDataType elem = CUDA_R_16F;     // Atype
  cudaDataType b_elem = CUDA_R_16F;   // Btype（默认同 elem）
  cudaDataType c_elem = CUDA_R_16F;   // Ctype（默认同 elem）
  cublasComputeType_t compute = CUBLAS_COMPUTE_32F;
  cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;  // 99（torch 实发）
  cublasOperation_t transa = CUBLAS_OP_T;
  cublasOperation_t transb = CUBLAS_OP_N;
  float alpha = 1.0f;
  float beta = 0.0f;
  int m = 8, n = 6, k = 16;
  int lda_override = 0;               // 0 → 用需求值；否则用此值（leading_dim 用例）
  bool device_pointer_mode = false;   // true → pointer mode = DEVICE + 设备 alpha/beta
};

size_t ElemSize(cudaDataType t) {
  switch (t) {
    case CUDA_R_16F:
    case CUDA_R_16BF:
      return 2;
    case CUDA_R_32F:
      return 4;
    default:
      return 0;
  }
}

// 「1.0」的位模式（fp16/bf16；fp32 走 float）。local 用例的 C≡k 断言依赖 A/B 全 1。
uint16_t OneBits16(cudaDataType t) { return (t == CUDA_R_16BF) ? 0x3F80 : 0x3C00; }

void FillOnesHost(void* buf, size_t count, cudaDataType t) {
  const size_t es = ElemSize(t);
  if (t == CUDA_R_32F) {
    std::vector<float> ones(count, 1.0f);
    std::memcpy(buf, ones.data(), count * 4);
  } else {
    std::vector<uint16_t> ones(count, OneBits16(t));
    std::memcpy(buf, ones.data(), count * es);
  }
}

// 把 C 的位模式读回并转成 float（local 用例的 C≡k 断言）。
float BitsToFloat(uint16_t bits, cudaDataType t) {
  if (t == CUDA_R_16F) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(__half(raw));
  }
  if (t == CUDA_R_16BF) {
    uint32_t f32 = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &f32, 4);
    return f;
  }
  return 0.0f;  // fp32 的 C 断言不用本函数（local 面只 fp16/bf16）
}

// ── 计数快照（差值断言用）────────────────────────────────────────────────────
struct Snapshot {
  unsigned long long reject[kReasonCount] = {};
  unsigned long long local = 0;
  uint64_t half = 0, bf16 = 0, gemv = 0;
};

struct Hooks {
  GemmExFn gemm_ex = nullptr;
  RejectCountFn reject_count = nullptr;
  LocalCountFn local_count = nullptr;
  LaunchCountFn half_launch = nullptr, bf16_launch = nullptr, gemv = nullptr;
};

bool ResolveHooks(Hooks* h, std::string* err) {
  h->gemm_ex = ProductGemmEx();
  h->reject_count = ProductRejectCount();
  h->local_count = ProductLocalCount();
  h->half_launch = ProductHalfLaunch();
  h->bf16_launch = ProductBf16Launch();
  h->gemv = ProductGemvCount();
  if (!h->gemm_ex || !h->reject_count || !h->local_count || !h->half_launch ||
      !h->bf16_launch || !h->gemv) {
    *err = "产物里缺少 cublasGemmEx / 准入计数 / gemm launch 钩子";
    return false;
  }
  return true;
}

Snapshot TakeSnapshot(const Hooks& h) {
  Snapshot s;
  for (int r = 0; r < kReasonCount; ++r) s.reject[r] = h.reject_count(r);
  s.local = h.local_count();
  s.half = h.half_launch();
  s.bf16 = h.bf16_launch();
  s.gemv = h.gemv();
  return s;
}

// GPU 用例统一前置。
bool GpuPrerequisites(Hooks* h, std::string* err) {
  if (ProductHandle() == nullptr) {
    *err = "找不到（或 dlopen 失败）本项目的产物 libcublas.so.13";
    return false;
  }
  if (OfficialGemmEx() == nullptr || OfficialCreate() == nullptr ||
      OfficialDestroy() == nullptr) {
    *err = "cuBLAS 的改名副本未准备（先跑 tools/forward/prepare_real_libs.py）";
    return false;
  }
  if (!EnsureCurrentContext()) {
    *err = "建不出 CUDA 上下文（当前环境没有可用 GPU？）";
    return false;
  }
  return ResolveHooks(h, err);
}

// ── 跑一个用例：官方（参照 rc）+ 产物（被测路由），返回差值 + C_ours ──────────
struct CaseResult {
  bool ready = false;
  std::string skip_reason;
  cublasStatus_t official_rc = CUBLAS_STATUS_SUCCESS;
  cublasStatus_t product_rc = CUBLAS_STATUS_SUCCESS;
  Snapshot before, after;
  std::vector<uint16_t> c_ours_bits;  // local 用例读回 C_ours（C≡k 断言）
  cudaDataType c_elem = CUDA_R_16F;
  int k = 0;
};

// A 存储行数 / B 存储行数（列主序 ld 下限判定，与 cublas_gemm_ex.cc 同式）。
int ARows(const GemmExCase& c) { return (c.transa == CUBLAS_OP_N) ? c.m : c.k; }
int BRows(const GemmExCase& c) { return (c.transb == CUBLAS_OP_N) ? c.k : c.n; }

CaseResult RunCase(const Hooks& h, const GemmExCase& c) {
  CaseResult res;
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    res.skip_reason = "CUDA 驱动不可用";
    return res;
  }
  const size_t a_es = ElemSize(c.elem), b_es = ElemSize(c.b_elem),
               c_es = ElemSize(c.c_elem);
  if (a_es == 0 || b_es == 0 || c_es == 0) {
    res.skip_reason = "不支持的元素类型";
    return res;
  }
  // 存储尺寸：A 存 (transa=T? k×m : m×k) → 元素数 m*k；B 存 (transb=N? k×n : n×k)
  // → 元素数 k*n；C 存 m×n。ld 用「需求值」（leading_dim 用例单独 override 传入值）。
  const int a_count = c.m * c.k;
  const int b_count = c.k * c.n;
  const int c_count = c.m * c.n;
  const int lda = c.lda_override != 0 ? c.lda_override : ARows(c);
  const int ldb = BRows(c);
  const int ldc = c.m;

  cublasHandle_t handle = nullptr;
  if (OfficialCreate()(&handle) != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
    res.skip_reason = "cublasCreate_v2 失败";
    return res;
  }

  CUdeviceptr d_a = 0, d_b = 0, d_c_off = 0, d_c_ours = 0, d_alpha = 0, d_beta = 0;
  // ⚠️ 零维度用例（m=0 等 → a_count/c_count=0）：cuMemAlloc 不接受 0 字节 →
  //    按 max(count,1) 分配（零维度时官方/我方都不读缓冲，分配只为拿到有效指针；
  //    官方 m=0/n=0/k=0 实测回 rc=0 no-op 不崩 —— ~/sa0097/probe/zero_dim_probe.cc）。
  const size_t a_bytes = (a_count > 0 ? static_cast<size_t>(a_count) : 1) * a_es;
  const size_t b_bytes = (b_count > 0 ? static_cast<size_t>(b_count) : 1) * b_es;
  const size_t c_bytes = (c_count > 0 ? static_cast<size_t>(c_count) : 1) * c_es;
  bool ok = api.mem_alloc_v2(&d_a, a_bytes) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&d_b, b_bytes) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&d_c_off, c_bytes) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&d_c_ours, c_bytes) == CUDA_SUCCESS;
  if (!ok) {
    OfficialDestroy()(handle);
    res.skip_reason = "设备缓冲分配失败";
    return res;
  }
  // A/B 填 1.0（local 用例 C≡k 的确定性输入）；C 填 0。零维度时填 0 个（缓冲不用）。
  {
    std::vector<uint8_t> ab(a_bytes, 0);
    FillOnesHost(ab.data(), static_cast<size_t>(a_count), c.elem);
    api.memcpy_htod_v2(d_a, ab.data(), a_bytes);
    std::vector<uint8_t> bb(b_bytes, 0);
    FillOnesHost(bb.data(), static_cast<size_t>(b_count), c.b_elem);
    api.memcpy_htod_v2(d_b, bb.data(), b_bytes);
    std::vector<uint8_t> cc(c_bytes, 0);
    api.memcpy_htod_v2(d_c_off, cc.data(), c_bytes);
    api.memcpy_htod_v2(d_c_ours, cc.data(), c_bytes);
  }

  // alpha/beta：HOST（主机 float）或 DEVICE（设备 float）。
  float alpha_h = c.alpha, beta_h = c.beta;
  const void* alpha_ptr = &alpha_h;
  const void* beta_ptr = &beta_h;
  if (c.device_pointer_mode) {
    SetPointerModeFn set_pm = OfficialSetPointerMode();
    if (set_pm == nullptr ||
        set_pm(handle, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS ||
        api.mem_alloc_v2(&d_alpha, sizeof(float)) != CUDA_SUCCESS ||
        api.mem_alloc_v2(&d_beta, sizeof(float)) != CUDA_SUCCESS ||
        api.memcpy_htod_v2(d_alpha, &alpha_h, sizeof(float)) != CUDA_SUCCESS ||
        api.memcpy_htod_v2(d_beta, &beta_h, sizeof(float)) != CUDA_SUCCESS) {
      if (d_alpha) api.mem_free_v2(d_alpha);
      if (d_beta) api.mem_free_v2(d_beta);
      OfficialDestroy()(handle);
      res.skip_reason = "DEVICE pointer mode 设置失败";
      return res;
    }
    alpha_ptr = reinterpret_cast<const void*>(d_alpha);
    beta_ptr = reinterpret_cast<const void*>(d_beta);
  }

  auto cleanup = [&]() {
    if (d_a) api.mem_free_v2(d_a);
    if (d_b) api.mem_free_v2(d_b);
    if (d_c_off) api.mem_free_v2(d_c_off);
    if (d_c_ours) api.mem_free_v2(d_c_ours);
    if (d_alpha) api.mem_free_v2(d_alpha);
    if (d_beta) api.mem_free_v2(d_beta);
    if (handle) {
      if (c.device_pointer_mode) {
        SetPointerModeFn set_pm = OfficialSetPointerMode();
        if (set_pm) set_pm(handle, CUBLAS_POINTER_MODE_HOST);
      }
      OfficialDestroy()(handle);
    }
  };

  // 官方参照（转发目标；也验证 local 用例的 rc）。
  res.official_rc =
      OfficialGemmEx()(handle, c.transa, c.transb, c.m, c.n, c.k, alpha_ptr,
                       reinterpret_cast<const void*>(d_a), c.elem, lda,
                       reinterpret_cast<const void*>(d_b), c.b_elem, ldb, beta_ptr,
                       reinterpret_cast<void*>(d_c_off), c.c_elem, ldc, c.compute, c.algo);
  api.stream_synchronize(nullptr);

  // 产物（被测）。
  res.before = TakeSnapshot(h);
  res.product_rc =
      h.gemm_ex(handle, c.transa, c.transb, c.m, c.n, c.k, alpha_ptr,
                reinterpret_cast<const void*>(d_a), c.elem, lda,
                reinterpret_cast<const void*>(d_b), c.b_elem, ldb, beta_ptr,
                reinterpret_cast<void*>(d_c_ours), c.c_elem, ldc, c.compute, c.algo);
  api.stream_synchronize(nullptr);
  res.after = TakeSnapshot(h);

  // local 用例读回 C_ours（C≡k 断言）。
  if (c.c_elem != CUDA_R_32F) {
    res.c_ours_bits.assign(static_cast<size_t>(c_count), 0);
    api.memcpy_dtoh_v2(res.c_ours_bits.data(), d_c_ours,
                       static_cast<size_t>(c_count) * 2);
  }
  res.c_elem = c.c_elem;
  res.k = c.k;
  res.ready = true;
  cleanup();
  return res;
}

// C 是否全部 == k（local 用例的确定性证据：A/B 全 1 → C(i,j)=sum_p 1=k）。
bool CMatchesK(const CaseResult& r) {
  if (r.c_ours_bits.empty()) return false;
  for (const uint16_t bits : r.c_ours_bits) {
    const float v = BitsToFloat(bits, r.c_elem);
    // k 是小整数（16/512），fp16/bf16 精确表示 → 用严格相等（k 的 float 值）。
    if (v != static_cast<float>(r.k)) return false;
  }
  return true;
}

// 除 allowed 外哪些 reason 变了（失败消息用）。allowed=kGemmExRejectNone → 全不许变。
// include_local=false → 不把 local 计数的变化算进 diff（local 用例的 local 本就要 +1）。
std::string DiffRejectsExcept(const Snapshot& before, const Snapshot& after, int allowed,
                              bool include_local = true) {
  std::string out;
  for (int r = 0; r < kReasonCount; ++r) {
    if (r == allowed) continue;
    if (before.reject[r] != after.reject[r]) {
      out += opencuda::cublas::GemmExRejectReasonName(r);
      out += ": ";
      out += std::to_string(before.reject[r]);
      out += " -> ";
      out += std::to_string(after.reject[r]);
      out += "; ";
    }
  }
  if (include_local && before.local != after.local) {
    out += "local: ";
    out += std::to_string(before.local);
    out += " -> ";
    out += std::to_string(after.local);
  }
  return out;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1–4. 准入组合 → local（内核真的启动 + C≡k）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasGemmExAdmit, Fp16TransTNAlgo99RoutesToLocal) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GemmExCase c;  // 默认：fp16 (T,N) algo=99 alpha=1 beta=0 HOST，m=8 n=6 k=16
  const CaseResult r = RunCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  // 放行 → 拒绝计数一个都不动；local +1；half_launch +1（bf16/gemv 不动）。
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after,
                                opencuda::cublas::kGemmExRejectNone,
                                /*include_local=*/false)
                  .empty());
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.half - r.before.half, 1ULL);
  EXPECT_EQ(r.after.bf16 - r.before.bf16, 0ULL);
  EXPECT_EQ(r.after.gemv - r.before.gemv, 0ULL);  // m,n>1 → WMMA 路径，非 GEMV
  EXPECT_EQ(static_cast<int>(r.product_rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(static_cast<int>(r.product_rc), static_cast<int>(r.official_rc));
  EXPECT_TRUE(CMatchesK(r));  // 内核真的算了：C≡k=16
}

TEST(CublasGemmExAdmit, Fp16TransNNAlgoDefaultRoutesToLocal) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GemmExCase c;
  c.transa = CUBLAS_OP_N;                            // (N,N)
  c.algo = CUBLAS_GEMM_DEFAULT;                      // -1（DEFAULT 哨兵也放行）
  const CaseResult r = RunCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, opencuda::cublas::kGemmExRejectNone,
                                /*include_local=*/false)
                  .empty());
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.half - r.before.half, 1ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(CMatchesK(r));
}

TEST(CublasGemmExAdmit, Bf16TransTNAlgo99RoutesToBf16Kernel) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GemmExCase c;
  c.elem = CUDA_R_16BF;
  c.b_elem = CUDA_R_16BF;
  c.c_elem = CUDA_R_16BF;
  const CaseResult r = RunCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, opencuda::cublas::kGemmExRejectNone,
                                /*include_local=*/false)
                  .empty());
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.bf16 - r.before.bf16, 1ULL);   // bf16 → bf16 内核
  EXPECT_EQ(r.after.half - r.before.half, 0ULL);   // fp16 计数不动（分核路由）
  EXPECT_EQ(static_cast<int>(r.product_rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(CMatchesK(r));
}

TEST(CublasGemmExAdmit, DecodeShapeNGemvPathIncrementsGemvCount) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GemmExCase c;
  c.m = 256; c.n = 1; c.k = 512;   // decode 形状（n=1 → SA-0096 GEMV 专用路径）
  const CaseResult r = RunCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, opencuda::cublas::kGemmExRejectNone,
                                /*include_local=*/false)
                  .empty());
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.half - r.before.half, 1ULL);
  EXPECT_EQ(r.after.gemv - r.before.gemv, 1ULL);   // n=1 → GEMV 路径计数 +1
  EXPECT_EQ(static_cast<int>(r.product_rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(CMatchesK(r));  // C≡k=512
}

// ════════════════════════════════════════════════════════════════════════════
// 5–17. 未准入组合 → forward（对应 reason +1，local/launch 不动，rc==官方）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasGemmExAdmit, Fp32ForwardsWithTypeReason) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GemmExCase c;
  c.elem = CUDA_R_32F; c.b_elem = CUDA_R_32F; c.c_elem = CUDA_R_32F;  // fp32 → 非半精度面
  const CaseResult r = RunCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[RejectReason::kGemmExRejectType] -
                r.before.reject[RejectReason::kGemmExRejectType], 1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, RejectReason::kGemmExRejectType).empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
  EXPECT_EQ(r.after.half - r.before.half, 0ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc), static_cast<int>(r.official_rc));
}

TEST(CublasGemmExAdmit, MixedHalfFp32ForwardsWithTypeReason) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GemmExCase c;
  c.elem = CUDA_R_16F; c.b_elem = CUDA_R_16F; c.c_elem = CUDA_R_32F;  // 混合 → 转发
  const CaseResult r = RunCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[RejectReason::kGemmExRejectType] -
                r.before.reject[RejectReason::kGemmExRejectType], 1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, RejectReason::kGemmExRejectType).empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
}

TEST(CublasGemmExAdmit, Compute16FForwardsWithComputeTypeReason) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GemmExCase c;
  c.compute = CUBLAS_COMPUTE_16F;   // 非 COMPUTE_32F → 转发（红线 A：只放 fp32 累加）
  const CaseResult r = RunCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[RejectReason::kGemmExRejectComputeType] -
                r.before.reject[RejectReason::kGemmExRejectComputeType], 1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, RejectReason::kGemmExRejectComputeType).empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
}

TEST(CublasGemmExAdmit, PinnedAlgoForwardsWithAlgoReason) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GemmExCase c;
  c.algo = CUBLAS_GEMM_ALGO0;   // 钉死算法（0）→ 转发（PM 批准只放哨兵 -1/99）
  const CaseResult r = RunCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[RejectReason::kGemmExRejectAlgo] -
                r.before.reject[RejectReason::kGemmExRejectAlgo], 1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, RejectReason::kGemmExRejectAlgo).empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
}

TEST(CublasGemmExAdmit, AlphaTwoForwardsWithAlphaBetaReason) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GemmExCase c;
  c.alpha = 2.0f;   // 非 1.0 → 转发
  const CaseResult r = RunCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[RejectReason::kGemmExRejectAlphaBeta] -
                r.before.reject[RejectReason::kGemmExRejectAlphaBeta], 1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, RejectReason::kGemmExRejectAlphaBeta).empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
}

TEST(CublasGemmExAdmit, BetaOneForwardsWithAlphaBetaReason) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GemmExCase c;
  c.beta = 1.0f;   // 非 0.0 → 转发
  const CaseResult r = RunCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[RejectReason::kGemmExRejectAlphaBeta] -
                r.before.reject[RejectReason::kGemmExRejectAlphaBeta], 1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, RejectReason::kGemmExRejectAlphaBeta).empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
}

TEST(CublasGemmExAdmit, TransCAForwardsWithTransAReason) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GemmExCase c;
  c.transa = CUBLAS_OP_C;   // 非 {N,T} → 转发
  const CaseResult r = RunCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[RejectReason::kGemmExRejectTransA] -
                r.before.reject[RejectReason::kGemmExRejectTransA], 1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, RejectReason::kGemmExRejectTransA).empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
}

TEST(CublasGemmExAdmit, TransCForwardsWithTransBReason) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GemmExCase c;
  c.transb = CUBLAS_OP_C;   // 非 {N,T} → 转发
  const CaseResult r = RunCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[RejectReason::kGemmExRejectTransB] -
                r.before.reject[RejectReason::kGemmExRejectTransB], 1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, RejectReason::kGemmExRejectTransB).empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
}

TEST(CublasGemmExAdmit, ZeroMForwardsWithShapeReason) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GemmExCase c;
  c.m = 0;   // 零维度 → 转发（语义由官方定义）
  const CaseResult r = RunCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[RejectReason::kGemmExRejectShapeMnk] -
                r.before.reject[RejectReason::kGemmExRejectShapeMnk], 1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, RejectReason::kGemmExRejectShapeMnk).empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
}

TEST(CublasGemmExAdmit, DevicePointerModeForwardsWithPointerModeReason) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GemmExCase c;
  c.device_pointer_mode = true;   // pointer mode = DEVICE → 不能解引用 alpha/beta → 转发
  const CaseResult r = RunCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[RejectReason::kGemmExRejectPointerMode] -
                r.before.reject[RejectReason::kGemmExRejectPointerMode], 1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, RejectReason::kGemmExRejectPointerMode).empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
  EXPECT_EQ(r.after.half - r.before.half, 0ULL);
}

TEST(CublasGemmExAdmit, InvalidLdaForwardsWithLeadingDimReason) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GemmExCase c;
  // transa=T 需 lda>=k=16；给 lda=15（过小）→ 我方拒 + 官方实测回 INVALID_VALUE 不崩。
  c.lda_override = c.k - 1;
  const CaseResult r = RunCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[RejectReason::kGemmExRejectLeadingDim] -
                r.before.reject[RejectReason::kGemmExRejectLeadingDim], 1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, RejectReason::kGemmExRejectLeadingDim).empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc), static_cast<int>(r.official_rc));
}

TEST(CublasGemmExAdmit, NullHandleForwardsWithNullHandleReason) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  // NULL handle：官方回 NOT_INITIALIZED（实测安全）→ 我方拒 + 转发。
  // 直接调产物（不经 RunCase 的 handle 创建）。
  const float alpha = 1.0f, beta = 0.0f;
  const Snapshot before = TakeSnapshot(h);
  const cublasStatus_t product_rc =
      h.gemm_ex(nullptr, CUBLAS_OP_T, CUBLAS_OP_N, 4, 4, 4, &alpha, nullptr,
                CUDA_R_16F, 4, nullptr, CUDA_R_16F, 4, &beta, nullptr, CUDA_R_16F, 4,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  const Snapshot after = TakeSnapshot(h);
  EXPECT_EQ(after.reject[RejectReason::kGemmExRejectNullHandle] -
                before.reject[RejectReason::kGemmExRejectNullHandle], 1ULL);
  EXPECT_TRUE(DiffRejectsExcept(before, after, RejectReason::kGemmExRejectNullHandle).empty());
  EXPECT_EQ(after.local - before.local, 0ULL);
  EXPECT_EQ(after.half - before.half, 0ULL);
  EXPECT_NE(static_cast<int>(product_rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));
}

TEST(CublasGemmExAdmit, NullPointerForwardsWithNullPointerReason) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  // NULL 矩阵 A：官方回 INVALID_VALUE（实测安全）→ 我方拒 + 转发。
  // 需有效 handle + 有效 B/C；A=NULL。
  cublasHandle_t handle = nullptr;
  if (OfficialCreate()(&handle) != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
    SKIP_TEST("cublasCreate_v2 失败");
  }
  const DriverApi& api = GetDriver();
  CUdeviceptr d_b = 0, d_c = 0;
  if (api.mem_alloc_v2(&d_b, 4 * 4 * 2) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&d_c, 4 * 4 * 2) != CUDA_SUCCESS) {
    if (d_b) api.mem_free_v2(d_b);
    if (d_c) api.mem_free_v2(d_c);
    OfficialDestroy()(handle);
    SKIP_TEST("设备缓冲分配失败");
  }
  const float alpha = 1.0f, beta = 0.0f;
  const Snapshot before = TakeSnapshot(h);
  const cublasStatus_t product_rc =
      h.gemm_ex(handle, CUBLAS_OP_T, CUBLAS_OP_N, 4, 4, 4, &alpha, nullptr,
                CUDA_R_16F, 4, reinterpret_cast<const void*>(d_b), CUDA_R_16F, 4,
                &beta, reinterpret_cast<void*>(d_c), CUDA_R_16F, 4,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  const Snapshot after = TakeSnapshot(h);
  EXPECT_EQ(after.reject[RejectReason::kGemmExRejectNullPointer] -
                before.reject[RejectReason::kGemmExRejectNullPointer], 1ULL);
  EXPECT_TRUE(DiffRejectsExcept(before, after, RejectReason::kGemmExRejectNullPointer).empty());
  EXPECT_EQ(after.local - before.local, 0ULL);
  EXPECT_NE(static_cast<int>(product_rc), static_cast<int>(CUBLAS_STATUS_SUCCESS));
  api.mem_free_v2(d_b);
  api.mem_free_v2(d_c);
  OfficialDestroy()(handle);
}

// ════════════════════════════════════════════════════════════════════════════
// 18. 计数 reset 行为
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasGemmExAdmit, ResetStatsZeroesAllCounters) {
  Hooks h; std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  ResetStatsFn reset = ProductHandle() == nullptr
                            ? nullptr
                            : reinterpret_cast<ResetStatsFn>(
                                  dlsym(ProductHandle(), "opencuda_cublas_gemmex_admit_reset_stats"));
  if (reset == nullptr) SKIP_TEST("产物里没有 reset_stats 钩子");
  // 先制造一些计数（跑一个 forward 用例 → type reason +1）。
  GemmExCase c;
  c.elem = CUDA_R_32F; c.b_elem = CUDA_R_32F; c.c_elem = CUDA_R_32F;
  RunCase(h, c);
  const Snapshot mid = TakeSnapshot(h);
  bool any_nonzero = (mid.local != 0);
  for (int r = 0; r < kReasonCount; ++r) any_nonzero = any_nonzero || (mid.reject[r] != 0);
  // reset → 全清零。
  reset();
  const Snapshot after = TakeSnapshot(h);
  EXPECT_EQ(after.local, 0ULL);
  for (int r = 0; r < kReasonCount; ++r) {
    EXPECT_EQ(after.reject[r], 0ULL);
  }
  // 前置：reset 前确实有计数（否则这个用例没测到东西）。
  EXPECT_TRUE(any_nonzero);
}

// ════════════════════════════════════════════════════════════════════════════
// 19. 枚举契约：名字与顺序（只追加不改动 —— 与 cublaslt_admit_stats.h 同款契约）
//     ⚠ SA-0105 追加了 4 个家族原因（batch_count/stride/device_array/
//       group_shape，加在 launch_no_context 之后、哨兵之前）—— 前 13 个的
//       数值与名字**一字未动**（只追加契约成立）；本用例同步钉到 17。
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasGemmExAdmit, ReasonEnumLayoutIsStable) {
  static const char* const kNames[17] = {
      "null_handle",      "null_pointer",   "type",
      "compute_type",     "algo",           "trans_a",
      "trans_b",          "shape_mnk",      "pointer_mode",
      "alpha_beta",       "leading_dim",    "dim_too_large",
      "launch_no_context",
      // SA-0105 追加（只追加不改动）。
      "batch_count",      "stride",         "device_array",
      "group_shape",
  };
  for (int i = 0; i < 17; ++i) {
    EXPECT_STR_EQ(opencuda::cublas::GemmExRejectReasonName(i), kNames[i]);
  }
  EXPECT_EQ(kReasonCount, 17);
  EXPECT_STR_EQ(opencuda::cublas::GemmExRejectReasonName(-1), "unknown");
  EXPECT_STR_EQ(opencuda::cublas::GemmExRejectReasonName(17), "unknown");
}