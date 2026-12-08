// OpenCuda · 单元测试 · GEMM 批量/泛型家族 13 符号的路由矩阵（SA-0105）
//
// 任务：T-cublas-gemm-batched-family · SA-0105
//
// ── 这个文件测什么 ──────────────────────────────────────────────────────────
//
// SA-0105 给 13 个批量/泛型 GEMM 符号加强定义（cublas_gemm_batched_family.cc）：
// 准入面 = 保守缺省（照 SA-0097），本地路径 = 现有三颗内核（LaunchGemmHalf/
// Bf16/Fp32）的同 stream 循环启动。本文件是**路由矩阵**的覆盖（验证矩阵 #1）：
//
//   → local（钩子 Δ = 批次条目数；C≡k 证明内核真的算了）：
//     1.  Hgemm fp16 (T,N)                       → half+1
//     2.  Hgemm_64 同上（_64 范围检查通过侧）     → half+1
//     3.  HgemmStridedBatched batch=3            → half+3
//     4.  HgemmStridedBatched_64 batch=2         → half+2
//     5.  HgemmBatched batch=2（设备指针数组）    → half+2
//     6.  HgemmBatched_64 batch=2                → half+2
//     7.  GemmStridedBatchedEx fp16 batch=2      → half+2
//     8.  GemmStridedBatchedEx bf16 batch=2      → bf16+2
//     9.  GemmStridedBatchedEx fp32 batch=2      → fp32+2
//     10. GemmStridedBatchedEx_64 fp16 batch=2   → half+2
//     11. GemmBatchedEx fp16 batch=2             → half+2
//     12. GemmBatchedEx_64 bf16 batch=2          → bf16+2
//     13. GemmEx_64 fp16                         → half+1
//     14. GemmGroupedBatchedEx fp16 2 组 {1,2}   → half+3
//     15. GemmGroupedBatchedEx_64 fp32 2 组{2,1} → fp32+3
//   → forward（对应 reason +1，local 与 launch 都不动，rc 与官方一致）：
//     16. Hgemm alpha=2h              → alpha_beta
//     17. Hgemm transa=C              → trans_a
//     18. GemmStridedBatchedEx batchCount=0 → batch_count
//     19. GemmStridedBatchedEx 负 stride    → stride（大缓冲技巧：负偏移落在
//         分配界内 → 官方读在界内不崩 —— 缓冲布局见 RunStridedExCase）
//     20. GemmStridedBatchedEx algo=ALGO0   → algo
//     21. GemmStridedBatchedEx compute=16F  → compute_type
//     22. GemmStridedBatchedEx type=64F     → type
//     23. ~~GemmBatchedEx NULL alpha~~ → **已删除**：官方 batched 变体对
//         NULL alpha 段错误（2026-12-08 实测，§9.2.1 第 3 条）→ null_pointer
//         路径改由代码评审覆盖（详见该用例原位置的注释）
//     24. GemmBatchedEx NULL handle         → null_handle
//     25. GemmStridedBatchedEx pointer=DEVICE → pointer_mode
//     26. GemmStridedBatchedEx lda 过小     → leading_dim
//     27. GemmGroupedBatchedEx group_size[0]=0 → group_shape
//     28. GemmGroupedBatchedEx alpha[1]=2   → alpha_beta
//   → 计数 reset 行为（29）+ 枚举契约（30，SA-0105 追加 4 个原因后钉 17）。
//
// ⚠ **不进本文件的错误路径**（官方行为不安全 → §9.2.1 第 3 条；改由
//   ~/sa0105/probe 独立进程探针验证，SA-0105 报告记录）：
//   * device_array（设备指针数组读不回）：我方拒绝后**转发**会把非法数组交给
//     官方内核 → 异步 illegal address 可能污染上下文 → 只能独立进程；
//     流捕获守卫（capture 中 → device_array）同样在探针里验；
//   * dim_too_large 的**出界侧**（_64 维度 > INT32_MAX 且 ld 一致）：官方会
//     真去算 2^31 维 → 小缓冲 OOB → 同上。
//
// ── 硬规矩对照（§9.2.1）──────────────────────────────────────────────────────
//   * 第 1 条：期望值以官方实测为准（每个用例先跑官方拿参照 rc）；
//   * 第 2 条：句柄/设备缓冲用完即销毁（cleanup lambda）；
//   * 第 3 条：见上「不进本文件」清单；
//   * 第 5 条：本文件无多出参 API；
//   * 计数断言一律用**前后差值**；C≡k 用严格相等（k 是小整数，fp16/bf16/fp32
//     都精确表示 —— 与 test_cublas_gemm_ex_admit.cc 同款论证）。
//
// ── 为什么测的是「产物」而不是源文件 ────────────────────────────────────────
// 与 test_cublas_gemm_ex_admit.cc 同一套路：dlopen 产物 libcublas.so.13 →
// dlsym 家族符号 + opencuda_cublas_* 钩子；官方对象走改名副本。

#include <cublas_api.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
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

// 拒绝原因的短名（与 cublas_gemm_batched_family.cc 同款；枚举本体在
// cublas_gemm_ex_admit_stats.h）。
constexpr int kRNullHandle = opencuda::cublas::kGemmExRejectNullHandle;
constexpr int kRNullPointer = opencuda::cublas::kGemmExRejectNullPointer;
constexpr int kRType = opencuda::cublas::kGemmExRejectType;
constexpr int kRComputeType = opencuda::cublas::kGemmExRejectComputeType;
constexpr int kRAlgo = opencuda::cublas::kGemmExRejectAlgo;
constexpr int kRTransA = opencuda::cublas::kGemmExRejectTransA;
constexpr int kRTransB = opencuda::cublas::kGemmExRejectTransB;
constexpr int kRShapeMnk = opencuda::cublas::kGemmExRejectShapeMnk;
constexpr int kRPointerMode = opencuda::cublas::kGemmExRejectPointerMode;
constexpr int kRAlphaBeta = opencuda::cublas::kGemmExRejectAlphaBeta;
constexpr int kRLeadingDim = opencuda::cublas::kGemmExRejectLeadingDim;
constexpr int kRDimTooLarge = opencuda::cublas::kGemmExRejectDimTooLarge;
constexpr int kRLaunchNoContext = opencuda::cublas::kGemmExRejectLaunchNoContext;
constexpr int kRFamBatchCount = opencuda::cublas::kGemmFamRejectBatchCount;
constexpr int kRFamStride = opencuda::cublas::kGemmFamRejectStride;
constexpr int kRFamDeviceArray = opencuda::cublas::kGemmFamRejectDeviceArray;
constexpr int kRFamGroupShape = opencuda::cublas::kGemmFamRejectGroupShape;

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

// ── 13 个家族符号的显式 typedef（与 cublas_gemm_batched_family.cc 同款；
//    GemmBatchedEx / GemmStridedBatchedEx 有 static inline 重载 → 不用 decltype）──

using HgemmFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                   cublasOperation_t, int, int, int,
                                   const __half*, const __half*, int,
                                   const __half*, int, const __half*, __half*,
                                   int);
using Hgemm64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                     cublasOperation_t, int64_t, int64_t,
                                     int64_t, const __half*, const __half*,
                                     int64_t, const __half*, int64_t,
                                     const __half*, __half*, int64_t);
using HgemmBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                          cublasOperation_t, int, int, int,
                                          const __half*, const __half* const*,
                                          int, const __half* const*, int,
                                          const __half*, __half* const*, int,
                                          int);
using HgemmBatched64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                            cublasOperation_t, int64_t, int64_t,
                                            int64_t, const __half*,
                                            const __half* const*, int64_t,
                                            const __half* const*, int64_t,
                                            const __half*, __half* const*,
                                            int64_t, int64_t);
using HgemmStridedBatchedFn =
    cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int,
                       int, int, const __half*, const __half*, int, long long,
                       const __half*, int, long long, const __half*, __half*,
                       int, long long, int);
using HgemmStridedBatched64Fn =
    cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                       int64_t, int64_t, int64_t, const __half*, const __half*,
                       int64_t, long long, const __half*, int64_t, long long,
                       const __half*, __half*, int64_t, long long, int64_t);
using GemmEx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                      cublasOperation_t, int64_t, int64_t,
                                      int64_t, const void*, const void*,
                                      cudaDataType, int64_t, const void*,
                                      cudaDataType, int64_t, const void*,
                                      void*, cudaDataType, int64_t,
                                      cublasComputeType_t, cublasGemmAlgo_t);
using GemmBatchedExFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                           cublasOperation_t, int, int, int,
                                           const void*, const void* const*,
                                           cudaDataType, int,
                                           const void* const*, cudaDataType,
                                           int, const void*, void* const*,
                                           cudaDataType, int, int,
                                           cublasComputeType_t,
                                           cublasGemmAlgo_t);
using GemmBatchedEx64Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t,
                                             cublasOperation_t, int64_t,
                                             int64_t, int64_t, const void*,
                                             const void* const*, cudaDataType,
                                             int64_t, const void* const*,
                                             cudaDataType, int64_t, const void*,
                                             void* const*, cudaDataType,
                                             int64_t, int64_t,
                                             cublasComputeType_t,
                                             cublasGemmAlgo_t);
using GemmStridedBatchedExFn =
    cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int,
                       int, int, const void*, const void*, cudaDataType, int,
                       long long, const void*, cudaDataType, int, long long,
                       const void*, void*, cudaDataType, int, long long, int,
                       cublasComputeType_t, cublasGemmAlgo_t);
using GemmStridedBatchedEx64Fn =
    cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                       int64_t, int64_t, int64_t, const void*, const void*,
                       cudaDataType, int64_t, long long, const void*,
                       cudaDataType, int64_t, long long, const void*, void*,
                       cudaDataType, int64_t, long long, int64_t,
                       cublasComputeType_t, cublasGemmAlgo_t);
using GemmGroupedBatchedExFn =
    cublasStatus_t (*)(cublasHandle_t, const cublasOperation_t*,
                       const cublasOperation_t*, const int*, const int*,
                       const int*, const void*, const void* const*,
                       cudaDataType_t, const int*, const void* const*,
                       cudaDataType_t, const int*, const void*, void* const*,
                       cudaDataType_t, const int*, int, const int*,
                       cublasComputeType_t);
using GemmGroupedBatchedEx64Fn =
    cublasStatus_t (*)(cublasHandle_t, const cublasOperation_t*,
                       const cublasOperation_t*, const int64_t*, const int64_t*,
                       const int64_t*, const void*, const void* const*,
                       cudaDataType_t, const int64_t*, const void* const*,
                       cudaDataType_t, const int64_t*, const void*,
                       void* const*, cudaDataType_t, const int64_t*, int64_t,
                       const int64_t*, cublasComputeType_t);

using RejectCountFn = unsigned long long (*)(int);
using LocalCountFn = unsigned long long (*)(void);
using ResetStatsFn = void (*)(void);
using LaunchCountFn = uint64_t (*)(void);

template <typename Fn>
Fn ProductSym(const char* name) {
  void* h = ProductHandle();
  return h == nullptr ? nullptr : reinterpret_cast<Fn>(dlsym(h, name));
}

HgemmFn ProductHgemm() { return ProductSym<HgemmFn>("cublasHgemm"); }
Hgemm64Fn ProductHgemm64() { return ProductSym<Hgemm64Fn>("cublasHgemm_64"); }
HgemmBatchedFn ProductHgemmBatched() {
  return ProductSym<HgemmBatchedFn>("cublasHgemmBatched");
}
HgemmBatched64Fn ProductHgemmBatched64() {
  return ProductSym<HgemmBatched64Fn>("cublasHgemmBatched_64");
}
HgemmStridedBatchedFn ProductHgemmStrided() {
  return ProductSym<HgemmStridedBatchedFn>("cublasHgemmStridedBatched");
}
HgemmStridedBatched64Fn ProductHgemmStrided64() {
  return ProductSym<HgemmStridedBatched64Fn>("cublasHgemmStridedBatched_64");
}
GemmEx64Fn ProductGemmEx64() { return ProductSym<GemmEx64Fn>("cublasGemmEx_64"); }
GemmBatchedExFn ProductGemmBatchedEx() {
  return ProductSym<GemmBatchedExFn>("cublasGemmBatchedEx");
}
GemmBatchedEx64Fn ProductGemmBatchedEx64() {
  return ProductSym<GemmBatchedEx64Fn>("cublasGemmBatchedEx_64");
}
GemmStridedBatchedExFn ProductGemmStridedEx() {
  return ProductSym<GemmStridedBatchedExFn>("cublasGemmStridedBatchedEx");
}
GemmStridedBatchedEx64Fn ProductGemmStridedEx64() {
  return ProductSym<GemmStridedBatchedEx64Fn>("cublasGemmStridedBatchedEx_64");
}
GemmGroupedBatchedExFn ProductGemmGroupedEx() {
  return ProductSym<GemmGroupedBatchedExFn>("cublasGemmGroupedBatchedEx");
}
GemmGroupedBatchedEx64Fn ProductGemmGroupedEx64() {
  return ProductSym<GemmGroupedBatchedEx64Fn>("cublasGemmGroupedBatchedEx_64");
}
RejectCountFn ProductRejectCount() {
  return ProductSym<RejectCountFn>("opencuda_cublas_gemmex_admit_reject_count");
}
LocalCountFn ProductLocalCount() {
  return ProductSym<LocalCountFn>("opencuda_cublas_gemmex_admit_local_count");
}
ResetStatsFn ProductResetStats() {
  return ProductSym<ResetStatsFn>("opencuda_cublas_gemmex_admit_reset_stats");
}
LaunchCountFn ProductHalfLaunch() {
  return ProductSym<LaunchCountFn>("opencuda_cublas_gemm_half_launch_count");
}
LaunchCountFn ProductBf16Launch() {
  return ProductSym<LaunchCountFn>("opencuda_cublas_gemm_bf16_launch_count");
}
LaunchCountFn ProductFp32Launch() {
  return ProductSym<LaunchCountFn>("opencuda_cublas_gemm_fp32_launch_count");
}
LaunchCountFn ProductGemvCount() {
  return ProductSym<LaunchCountFn>("opencuda_cublas_gemm_half_gemv_count");
}

// 官方那一份（改名副本）的裸函数指针。
using CreateFn = decltype(&::cublasCreate_v2);
using DestroyFn = decltype(&::cublasDestroy_v2);
using SetPointerModeFn = decltype(&::cublasSetPointerMode_v2);
HgemmFn OfficialHgemm() {
  return OfficialSymbol<HgemmFn>(kCublasSoname, "cublasHgemm");
}
Hgemm64Fn OfficialHgemm64() {
  return OfficialSymbol<Hgemm64Fn>(kCublasSoname, "cublasHgemm_64");
}
HgemmBatchedFn OfficialHgemmBatched() {
  return OfficialSymbol<HgemmBatchedFn>(kCublasSoname, "cublasHgemmBatched");
}
HgemmBatched64Fn OfficialHgemmBatched64() {
  return OfficialSymbol<HgemmBatched64Fn>(kCublasSoname, "cublasHgemmBatched_64");
}
HgemmStridedBatchedFn OfficialHgemmStrided() {
  return OfficialSymbol<HgemmStridedBatchedFn>(kCublasSoname,
                                               "cublasHgemmStridedBatched");
}
HgemmStridedBatched64Fn OfficialHgemmStrided64() {
  return OfficialSymbol<HgemmStridedBatched64Fn>(kCublasSoname,
                                                 "cublasHgemmStridedBatched_64");
}
GemmEx64Fn OfficialGemmEx64() {
  return OfficialSymbol<GemmEx64Fn>(kCublasSoname, "cublasGemmEx_64");
}
GemmBatchedExFn OfficialGemmBatchedEx() {
  return OfficialSymbol<GemmBatchedExFn>(kCublasSoname, "cublasGemmBatchedEx");
}
GemmBatchedEx64Fn OfficialGemmBatchedEx64() {
  return OfficialSymbol<GemmBatchedEx64Fn>(kCublasSoname,
                                           "cublasGemmBatchedEx_64");
}
GemmStridedBatchedExFn OfficialGemmStridedEx() {
  return OfficialSymbol<GemmStridedBatchedExFn>(kCublasSoname,
                                                "cublasGemmStridedBatchedEx");
}
GemmStridedBatchedEx64Fn OfficialGemmStridedEx64() {
  return OfficialSymbol<GemmStridedBatchedEx64Fn>(kCublasSoname,
                                                  "cublasGemmStridedBatchedEx_64");
}
GemmGroupedBatchedExFn OfficialGemmGroupedEx() {
  return OfficialSymbol<GemmGroupedBatchedExFn>(kCublasSoname,
                                                "cublasGemmGroupedBatchedEx");
}
GemmGroupedBatchedEx64Fn OfficialGemmGroupedEx64() {
  return OfficialSymbol<GemmGroupedBatchedEx64Fn>(kCublasSoname,
                                                  "cublasGemmGroupedBatchedEx_64");
}
CreateFn OfficialCreate() {
  return OfficialSymbol<CreateFn>(kCublasSoname, "cublasCreate_v2");
}
DestroyFn OfficialDestroy() {
  return OfficialSymbol<DestroyFn>(kCublasSoname, "cublasDestroy_v2");
}
SetPointerModeFn OfficialSetPointerMode() {
  return OfficialSymbol<SetPointerModeFn>(kCublasSoname,
                                          "cublasSetPointerMode_v2");
}

// ── 元素工具（与 test_cublas_gemm_ex_admit.cc 同款）───────────────────────────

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

uint16_t OneBits16(cudaDataType t) {
  return (t == CUDA_R_16BF) ? 0x3F80 : 0x3C00;
}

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
  return 0.0f;
}

// __half 的 1.0 / 0.0 / 2.0（Hgemm 族 alpha/beta 的位模式）。
__half HalfFromBits(uint16_t bits) {
  __half_raw raw;
  raw.x = bits;
  return __half(raw);
}
constexpr uint16_t kHalfOneBits = 0x3C00;
constexpr uint16_t kHalfZeroBits = 0x0000;
constexpr uint16_t kHalfTwoBits = 0x4000;

// ── 计数快照 ─────────────────────────────────────────────────────────────────
struct Snapshot {
  unsigned long long reject[kReasonCount] = {};
  unsigned long long local = 0;
  uint64_t half = 0, bf16 = 0, fp32 = 0, gemv = 0;
};

struct Hooks {
  RejectCountFn reject_count = nullptr;
  LocalCountFn local_count = nullptr;
  LaunchCountFn half_launch = nullptr, bf16_launch = nullptr, fp32_launch = nullptr,
                  gemv = nullptr;
};

bool ResolveHooks(Hooks* h, std::string* err) {
  h->reject_count = ProductRejectCount();
  h->local_count = ProductLocalCount();
  h->half_launch = ProductHalfLaunch();
  h->bf16_launch = ProductBf16Launch();
  h->fp32_launch = ProductFp32Launch();
  h->gemv = ProductGemvCount();
  if (!h->reject_count || !h->local_count || !h->half_launch ||
      !h->bf16_launch || !h->fp32_launch || !h->gemv) {
    *err = "产物里缺少准入计数 / gemm launch 钩子";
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
  s.fp32 = h.fp32_launch();
  s.gemv = h.gemv();
  return s;
}

bool GpuPrerequisites(Hooks* h, std::string* err) {
  if (ProductHandle() == nullptr) {
    *err = "找不到（或 dlopen 失败）本项目的产物 libcublas.so.13";
    return false;
  }
  if (OfficialCreate() == nullptr || OfficialDestroy() == nullptr) {
    *err = "cuBLAS 的改名副本未准备（先跑 tools/forward/prepare_real_libs.py）";
    return false;
  }
  if (!EnsureCurrentContext()) {
    *err = "建不出 CUDA 上下文（当前环境没有可用 GPU？）";
    return false;
  }
  return ResolveHooks(h, err);
}

// 除 allowed 外哪些 reason 变了（失败消息用）。
std::string DiffRejectsExcept(const Snapshot& before, const Snapshot& after,
                              int allowed) {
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
  return out;
}

// local 用例的 C≡k 断言不需要「期望钩子增量」助手 —— 各 TEST 直接写死数值
// （批次条目数一目了然），故此处不放 ExpectedLaunchDelta（避免未用函数告警）。

// ── 用例结果 ─────────────────────────────────────────────────────────────────
struct CaseResult {
  bool ready = false;
  std::string skip_reason;
  cublasStatus_t official_rc = CUBLAS_STATUS_SUCCESS;
  cublasStatus_t product_rc = CUBLAS_STATUS_SUCCESS;
  Snapshot before, after;
  // local 用例的 C_ours 读回（uint16 位模式通道；fp32 也走这里 —— fp32 的
  // 位模式不经过 BitsToFloat，由 CheckCAllK 分支处理）。
  std::vector<uint16_t> c_bits;
  std::vector<float> c_fp32;
  cudaDataType c_type = CUDA_R_16F;
  int k = 0;
  // 每批 C 在缓冲里的起始**元素**偏移（strided 布局；batched 布局每批独立）。
  std::vector<size_t> c_batch_offsets;
  size_t c_batch_elems = 0;  // 每批 C 的元素数（m*n）
  // Grouped runner 专用：逐组逐条目 C≡k 的汇总结果（各组 k 可能不同）。
  bool group_all_k = false;
};

// C 是否全部 == k（local 用例的确定性证据：A/B 全 1 → C(i,j)=sum_p 1=k）。
bool CheckCAllK(const CaseResult& r) {
  if (r.c_type == CUDA_R_32F) {
    if (r.c_fp32.empty()) return false;
    for (size_t idx : r.c_batch_offsets) {
      for (size_t j = 0; j < r.c_batch_elems; ++j) {
        if (r.c_fp32[idx + j] != static_cast<float>(r.k)) return false;
      }
    }
    return true;
  }
  if (r.c_bits.empty()) return false;
  for (size_t idx : r.c_batch_offsets) {
    for (size_t j = 0; j < r.c_batch_elems; ++j) {
      const float v = BitsToFloat(r.c_bits[idx + j], r.c_type);
      if (v != static_cast<float>(r.k)) return false;
    }
  }
  return true;
}

// A 存储行数 / B 存储行数（列主序 ld 下限判定，与实现同式）。
int ARows(cublasOperation_t transa, int m, int k) {
  return (transa == CUBLAS_OP_N) ? m : k;
}
int BRows(cublasOperation_t transb, int k, int n) {
  return (transb == CUBLAS_OP_N) ? k : n;
}

// 一个设备缓冲（cleanup 用）。
struct DevBuf {
  CUdeviceptr ptr = 0;
};

// ════════════════════════════════════════════════════════════════════════════
// Runner 1 · Strided Ex 族（GemmStridedBatchedEx / _64）
//   覆盖用例 7–10（local）与 18–22、25、26（forward）。
//   缓冲布局：A/B/C 各一个连续缓冲；第 i 批基址 = base + i*stride（元素）。
//   **负 stride 的安全技巧**（用例 19）：分配 (batch-1)*|stride| 的前置余量，
//   base 指到余量之后 → 负偏移落在分配界内 → 官方读在界内不崩（值无意义，
//   本用例只断言路由与 rc，不断言数值）。
// ════════════════════════════════════════════════════════════════════════════

struct StridedExCase {
  cudaDataType type = CUDA_R_16F;
  int m = 8, n = 6, k = 16;
  int batch = 2;
  cublasOperation_t transa = CUBLAS_OP_T;
  cublasOperation_t transb = CUBLAS_OP_N;
  cublasComputeType_t compute = CUBLAS_COMPUTE_32F;
  cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  float alpha = 1.0f;
  float beta = 0.0f;
  bool use_64 = false;
  bool device_pointer_mode = false;
  int batch_override = -1;          // -1 → 用 batch；否则用此值（0/负数用例）
  long long stride_pad_a = 0;       // stride_a = 存储元素数 + pad（loose 用例）
  bool negative_stride = false;     // stride 取负（用例 19）
  int lda_override = 0;             // 0 → 需求值；否则 override（用例 26）
};

CaseResult RunStridedExCase(const Hooks& h, const StridedExCase& cs) {
  CaseResult res;
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    res.skip_reason = "CUDA 驱动不可用";
    return res;
  }
  const size_t es = ElemSize(cs.type);
  if (es == 0) {
    res.skip_reason = "不支持的元素类型";
    return res;
  }
  const int batch = cs.batch_override != -1 ? cs.batch_override : cs.batch;
  const int a_rows = ARows(cs.transa, cs.m, cs.k);
  const int b_rows = BRows(cs.transb, cs.k, cs.n);
  const int lda = cs.lda_override != 0 ? cs.lda_override : a_rows;
  const int ldb = b_rows;
  const int ldc = cs.m;
  const size_t a_elems = static_cast<size_t>(cs.m) * cs.k;
  const size_t b_elems = static_cast<size_t>(cs.k) * cs.n;
  const size_t c_elems = static_cast<size_t>(cs.m) * cs.n;
  const long long stride_a =
      static_cast<long long>(a_elems) + cs.stride_pad_a;
  const long long stride_b = static_cast<long long>(b_elems);
  const long long stride_c = static_cast<long long>(c_elems);

  cublasHandle_t handle = nullptr;
  if (OfficialCreate()(&handle) != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
    res.skip_reason = "cublasCreate_v2 失败";
    return res;
  }

  // 缓冲：官方侧（C_off）与产物侧（C_ours）各一套 A/B/C。
  // 负 stride → 前置余量 (batch-1)*|stride| 个元素（batch≤0 时无需余量）。
  const int64_t head = (cs.negative_stride && batch > 1)
                           ? static_cast<int64_t>(batch - 1) *
                                 static_cast<int64_t>(stride_a)
                           : 0;
  const size_t a_total = a_elems * static_cast<size_t>(batch > 0 ? batch : 1) +
                         static_cast<size_t>(head);
  const size_t b_total = b_elems * static_cast<size_t>(batch > 0 ? batch : 1);
  const size_t c_total = c_elems * static_cast<size_t>(batch > 0 ? batch : 1);

  DevBuf a_off{}, b_off{}, c_off{}, a_our{}, b_our{}, c_our{}, d_alpha{},
      d_beta{}, d_ptrs{};
  bool ok = api.mem_alloc_v2(&a_off.ptr, a_total * es) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&b_off.ptr, b_total * es) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&c_off.ptr, c_total * es) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&a_our.ptr, a_total * es) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&b_our.ptr, b_total * es) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&c_our.ptr, c_total * es) == CUDA_SUCCESS;
  if (!ok) {
    OfficialDestroy()(handle);
    res.skip_reason = "设备缓冲分配失败";
    return res;
  }
  {
    std::vector<uint8_t> ones(a_total * es, 0);
    FillOnesHost(ones.data(), a_total, cs.type);
    api.memcpy_htod_v2(a_off.ptr, ones.data(), a_total * es);
    api.memcpy_htod_v2(a_our.ptr, ones.data(), a_total * es);
    std::vector<uint8_t> ones_b(b_total * es, 0);
    FillOnesHost(ones_b.data(), b_total, cs.type);
    api.memcpy_htod_v2(b_off.ptr, ones_b.data(), b_total * es);
    api.memcpy_htod_v2(b_our.ptr, ones_b.data(), b_total * es);
    std::vector<uint8_t> zeros(c_total * es, 0);
    api.memcpy_htod_v2(c_off.ptr, zeros.data(), c_total * es);
    api.memcpy_htod_v2(c_our.ptr, zeros.data(), c_total * es);
  }

  auto cleanup = [&]() {
    if (a_off.ptr) api.mem_free_v2(a_off.ptr);
    if (b_off.ptr) api.mem_free_v2(b_off.ptr);
    if (c_off.ptr) api.mem_free_v2(c_off.ptr);
    if (a_our.ptr) api.mem_free_v2(a_our.ptr);
    if (b_our.ptr) api.mem_free_v2(b_our.ptr);
    if (c_our.ptr) api.mem_free_v2(c_our.ptr);
    if (d_alpha.ptr) api.mem_free_v2(d_alpha.ptr);
    if (d_beta.ptr) api.mem_free_v2(d_beta.ptr);
    if (d_ptrs.ptr) api.mem_free_v2(d_ptrs.ptr);
    if (handle) {
      if (cs.device_pointer_mode) {
        SetPointerModeFn set_pm = OfficialSetPointerMode();
        if (set_pm) set_pm(handle, CUBLAS_POINTER_MODE_HOST);
      }
      OfficialDestroy()(handle);
    }
  };

  // alpha/beta（HOST float 或 DEVICE float）。
  float alpha_h = cs.alpha, beta_h = cs.beta;
  const void* alpha_ptr = &alpha_h;
  const void* beta_ptr = &beta_h;
  if (cs.device_pointer_mode) {
    SetPointerModeFn set_pm = OfficialSetPointerMode();
    if (set_pm == nullptr ||
        set_pm(handle, CUBLAS_POINTER_MODE_DEVICE) != CUBLAS_STATUS_SUCCESS ||
        api.mem_alloc_v2(&d_alpha.ptr, sizeof(float)) != CUDA_SUCCESS ||
        api.mem_alloc_v2(&d_beta.ptr, sizeof(float)) != CUDA_SUCCESS ||
        api.memcpy_htod_v2(d_alpha.ptr, &alpha_h, sizeof(float)) !=
            CUDA_SUCCESS ||
        api.memcpy_htod_v2(d_beta.ptr, &beta_h, sizeof(float)) != CUDA_SUCCESS) {
      cleanup();
      res.skip_reason = "DEVICE pointer mode 设置失败";
      return res;
    }
    alpha_ptr = reinterpret_cast<const void*>(d_alpha.ptr);
    beta_ptr = reinterpret_cast<const void*>(d_beta.ptr);
  }

  // 基址（负 stride → A 的基址指到前置余量之后；B/C 无负 stride，保持 base）。
  const char* a_off_base =
      reinterpret_cast<const char*>(a_off.ptr) + head * es;
  const char* a_our_base =
      reinterpret_cast<const char*>(a_our.ptr) + head * es;

  const long long sa = cs.negative_stride ? -stride_a : stride_a;
  const long long sb = stride_b;
  const long long sc = stride_c;

  // 官方参照。
  if (cs.use_64) {
    res.official_rc = OfficialGemmStridedEx64()(
        handle, cs.transa, cs.transb, cs.m, cs.n, cs.k, alpha_ptr,
        reinterpret_cast<const void*>(a_off_base), cs.type, lda, sa,
        reinterpret_cast<const void*>(b_off.ptr), cs.type, ldb, sb, beta_ptr,
        reinterpret_cast<void*>(c_off.ptr), cs.type, ldc, sc, batch,
        cs.compute, cs.algo);
  } else {
    res.official_rc = OfficialGemmStridedEx()(
        handle, cs.transa, cs.transb, cs.m, cs.n, cs.k, alpha_ptr,
        reinterpret_cast<const void*>(a_off_base), cs.type, lda, sa,
        reinterpret_cast<const void*>(b_off.ptr), cs.type, ldb, sb, beta_ptr,
        reinterpret_cast<void*>(c_off.ptr), cs.type, ldc, sc, batch,
        cs.compute, cs.algo);
  }
  api.stream_synchronize(nullptr);

  // 产物（被测）。
  res.before = TakeSnapshot(h);
  if (cs.use_64) {
    res.product_rc = ProductGemmStridedEx64()(
        handle, cs.transa, cs.transb, cs.m, cs.n, cs.k, alpha_ptr,
        reinterpret_cast<const void*>(a_our_base), cs.type, lda, sa,
        reinterpret_cast<const void*>(b_our.ptr), cs.type, ldb, sb, beta_ptr,
        reinterpret_cast<void*>(c_our.ptr), cs.type, ldc, sc, batch,
        cs.compute, cs.algo);
  } else {
    res.product_rc = ProductGemmStridedEx()(
        handle, cs.transa, cs.transb, cs.m, cs.n, cs.k, alpha_ptr,
        reinterpret_cast<const void*>(a_our_base), cs.type, lda, sa,
        reinterpret_cast<const void*>(b_our.ptr), cs.type, ldb, sb, beta_ptr,
        reinterpret_cast<void*>(c_our.ptr), cs.type, ldc, sc, batch,
        cs.compute, cs.algo);
  }
  api.stream_synchronize(nullptr);
  res.after = TakeSnapshot(h);

  // C_ours 读回（local 用例断言 C≡k；forward 用例不读 —— 值是官方的，无意义）。
  res.c_type = cs.type;
  res.k = cs.k;
  res.c_batch_elems = c_elems;
  for (int i = 0; i < batch; ++i) {
    res.c_batch_offsets.push_back(static_cast<size_t>(i) * c_elems);
  }
  if (cs.type == CUDA_R_32F) {
    res.c_fp32.resize(c_total);
    api.memcpy_dtoh_v2(res.c_fp32.data(), c_our.ptr, c_total * 4);
  } else {
    res.c_bits.resize(c_total);
    api.memcpy_dtoh_v2(res.c_bits.data(), c_our.ptr, c_total * 2);
  }
  res.ready = true;
  cleanup();
  return res;
}

// ════════════════════════════════════════════════════════════════════════════
// Runner 2 · Batched Ex 族（GemmBatchedEx / _64）—— 设备指针数组
//   覆盖用例 11、12（local）与 23、24（forward）。
//   缓冲布局：A/B/C 各一个连续缓冲（每批紧挨）；指针数组 = batch 个设备指针
//   （主机向量 → HtoD 上传）。
// ════════════════════════════════════════════════════════════════════════════

struct BatchedExCase {
  cudaDataType type = CUDA_R_16F;
  int m = 8, n = 6, k = 16;
  int batch = 2;
  cublasOperation_t transa = CUBLAS_OP_T;
  cublasOperation_t transb = CUBLAS_OP_N;
  cublasComputeType_t compute = CUBLAS_COMPUTE_32F;
  cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  float alpha = 1.0f;
  float beta = 0.0f;
  bool use_64 = false;
  bool null_alpha = false;    // 用例 23（alpha=NULL：官方错误表列明 INVALID_VALUE，
                              //  CPU 侧校验 → 安全；比 NULL 数组参数的官方行为更有据）
  bool null_handle = false;   // 用例 24
  int batch_override = -1;
};

CaseResult RunBatchedExCase(const Hooks& h, const BatchedExCase& cs) {
  CaseResult res;
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    res.skip_reason = "CUDA 驱动不可用";
    return res;
  }
  const size_t es = ElemSize(cs.type);
  if (es == 0) {
    res.skip_reason = "不支持的元素类型";
    return res;
  }
  const int batch = cs.batch_override != -1 ? cs.batch_override : cs.batch;
  const size_t a_elems = static_cast<size_t>(cs.m) * cs.k;
  const size_t b_elems = static_cast<size_t>(cs.k) * cs.n;
  const size_t c_elems = static_cast<size_t>(cs.m) * cs.n;

  cublasHandle_t handle = nullptr;
  if (!cs.null_handle &&
      (OfficialCreate()(&handle) != CUBLAS_STATUS_SUCCESS || handle == nullptr)) {
    res.skip_reason = "cublasCreate_v2 失败";
    return res;
  }

  DevBuf a_off{}, b_off{}, c_off{}, a_our{}, b_our{}, c_our{}, d_pa{}, d_pb{},
      d_pc{}, d_pa_o{}, d_pb_o{}, d_pc_o{};
  const size_t nbatch = static_cast<size_t>(batch > 0 ? batch : 1);
  bool ok = api.mem_alloc_v2(&a_off.ptr, a_elems * nbatch * es) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&b_off.ptr, b_elems * nbatch * es) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&c_off.ptr, c_elems * nbatch * es) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&a_our.ptr, a_elems * nbatch * es) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&b_our.ptr, b_elems * nbatch * es) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&c_our.ptr, c_elems * nbatch * es) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&d_pa.ptr, nbatch * sizeof(void*)) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&d_pb.ptr, nbatch * sizeof(void*)) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&d_pc.ptr, nbatch * sizeof(void*)) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&d_pa_o.ptr, nbatch * sizeof(void*)) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&d_pb_o.ptr, nbatch * sizeof(void*)) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&d_pc_o.ptr, nbatch * sizeof(void*)) == CUDA_SUCCESS;
  if (!ok) {
    if (handle) OfficialDestroy()(handle);
    res.skip_reason = "设备缓冲分配失败";
    return res;
  }
  {
    std::vector<uint8_t> ones(a_elems * nbatch * es, 0);
    FillOnesHost(ones.data(), a_elems * nbatch, cs.type);
    api.memcpy_htod_v2(a_off.ptr, ones.data(), a_elems * nbatch * es);
    api.memcpy_htod_v2(a_our.ptr, ones.data(), a_elems * nbatch * es);
    std::vector<uint8_t> ones_b(b_elems * nbatch * es, 0);
    FillOnesHost(ones_b.data(), b_elems * nbatch, cs.type);
    api.memcpy_htod_v2(b_off.ptr, ones_b.data(), b_elems * nbatch * es);
    api.memcpy_htod_v2(b_our.ptr, ones_b.data(), b_elems * nbatch * es);
    std::vector<uint8_t> zeros(c_elems * nbatch * es, 0);
    api.memcpy_htod_v2(c_off.ptr, zeros.data(), c_elems * nbatch * es);
    api.memcpy_htod_v2(c_our.ptr, zeros.data(), c_elems * nbatch * es);
  }
  // 指针数组（官方侧与产物侧各一套 —— 指向各自的缓冲）。
  {
    std::vector<CUdeviceptr> pa(nbatch), pb(nbatch), pc(nbatch);
    std::vector<CUdeviceptr> pa_o(nbatch), pb_o(nbatch), pc_o(nbatch);
    for (size_t i = 0; i < nbatch; ++i) {
      pa[i] = a_off.ptr + i * a_elems * es;
      pb[i] = b_off.ptr + i * b_elems * es;
      pc[i] = c_off.ptr + i * c_elems * es;
      pa_o[i] = a_our.ptr + i * a_elems * es;
      pb_o[i] = b_our.ptr + i * b_elems * es;
      pc_o[i] = c_our.ptr + i * c_elems * es;
    }
    ok = api.memcpy_htod_v2(d_pa.ptr, pa.data(), nbatch * sizeof(void*)) ==
             CUDA_SUCCESS &&
         api.memcpy_htod_v2(d_pb.ptr, pb.data(), nbatch * sizeof(void*)) ==
             CUDA_SUCCESS &&
         api.memcpy_htod_v2(d_pc.ptr, pc.data(), nbatch * sizeof(void*)) ==
             CUDA_SUCCESS &&
         api.memcpy_htod_v2(d_pa_o.ptr, pa_o.data(), nbatch * sizeof(void*)) ==
             CUDA_SUCCESS &&
         api.memcpy_htod_v2(d_pb_o.ptr, pb_o.data(), nbatch * sizeof(void*)) ==
             CUDA_SUCCESS &&
         api.memcpy_htod_v2(d_pc_o.ptr, pc_o.data(), nbatch * sizeof(void*)) ==
             CUDA_SUCCESS;
  }
  if (!ok) {
    if (handle) OfficialDestroy()(handle);
    res.skip_reason = "指针数组上传失败";
    return res;
  }

  auto cleanup = [&]() {
    if (a_off.ptr) api.mem_free_v2(a_off.ptr);
    if (b_off.ptr) api.mem_free_v2(b_off.ptr);
    if (c_off.ptr) api.mem_free_v2(c_off.ptr);
    if (a_our.ptr) api.mem_free_v2(a_our.ptr);
    if (b_our.ptr) api.mem_free_v2(b_our.ptr);
    if (c_our.ptr) api.mem_free_v2(c_our.ptr);
    if (d_pa.ptr) api.mem_free_v2(d_pa.ptr);
    if (d_pb.ptr) api.mem_free_v2(d_pb.ptr);
    if (d_pc.ptr) api.mem_free_v2(d_pc.ptr);
    if (d_pa_o.ptr) api.mem_free_v2(d_pa_o.ptr);
    if (d_pb_o.ptr) api.mem_free_v2(d_pb_o.ptr);
    if (d_pc_o.ptr) api.mem_free_v2(d_pc_o.ptr);
    if (handle) OfficialDestroy()(handle);
  };

  float alpha_h = cs.alpha, beta_h = cs.beta;
  // alpha=NULL 用例（官方错误表列明 INVALID_VALUE → CPU 侧校验，安全）。
  const void* alpha_off = cs.null_alpha ? nullptr : static_cast<const void*>(&alpha_h);
  const void* alpha_our = alpha_off;
  // ld 需求值（列主序；与实现同式）—— transa=T → lda ≥ k；transb=N → ldb ≥ k。
  const int lda = ARows(cs.transa, cs.m, cs.k);
  const int ldb = BRows(cs.transb, cs.k, cs.n);
  const int ldc = cs.m;

  // 官方参照（null handle 用例也跑官方 —— 官方对 NULL handle 回
  // NOT_INITIALIZED 且不崩，SA-0097 实测）。
  cublasHandle_t off_handle = cs.null_handle ? nullptr : handle;
  if (cs.use_64) {
    res.official_rc = OfficialGemmBatchedEx64()(
        off_handle, cs.transa, cs.transb, cs.m, cs.n, cs.k, alpha_off,
        reinterpret_cast<const void* const*>(d_pa.ptr), cs.type, lda,
        reinterpret_cast<const void* const*>(d_pb.ptr), cs.type, ldb, &beta_h,
        reinterpret_cast<void* const*>(d_pc.ptr), cs.type, ldc, batch,
        cs.compute, cs.algo);
  } else {
    res.official_rc = OfficialGemmBatchedEx()(
        off_handle, cs.transa, cs.transb, cs.m, cs.n, cs.k, alpha_off,
        reinterpret_cast<const void* const*>(d_pa.ptr), cs.type, lda,
        reinterpret_cast<const void* const*>(d_pb.ptr), cs.type, ldb, &beta_h,
        reinterpret_cast<void* const*>(d_pc.ptr), cs.type, ldc, batch,
        cs.compute, cs.algo);
  }
  api.stream_synchronize(nullptr);

  res.before = TakeSnapshot(h);
  cublasHandle_t our_handle = cs.null_handle ? nullptr : handle;
  if (cs.use_64) {
    res.product_rc = ProductGemmBatchedEx64()(
        our_handle, cs.transa, cs.transb, cs.m, cs.n, cs.k, alpha_our,
        reinterpret_cast<const void* const*>(d_pa_o.ptr), cs.type, lda,
        reinterpret_cast<const void* const*>(d_pb_o.ptr), cs.type, ldb,
        &beta_h, reinterpret_cast<void* const*>(d_pc_o.ptr), cs.type, ldc,
        batch, cs.compute, cs.algo);
  } else {
    res.product_rc = ProductGemmBatchedEx()(
        our_handle, cs.transa, cs.transb, cs.m, cs.n, cs.k, alpha_our,
        reinterpret_cast<const void* const*>(d_pa_o.ptr), cs.type, lda,
        reinterpret_cast<const void* const*>(d_pb_o.ptr), cs.type, ldb,
        &beta_h, reinterpret_cast<void* const*>(d_pc_o.ptr), cs.type, ldc,
        batch, cs.compute, cs.algo);
  }
  api.stream_synchronize(nullptr);
  res.after = TakeSnapshot(h);

  res.c_type = cs.type;
  res.k = cs.k;
  res.c_batch_elems = c_elems;
  for (int i = 0; i < batch; ++i) {
    res.c_batch_offsets.push_back(static_cast<size_t>(i) * c_elems);
  }
  if (cs.type == CUDA_R_32F) {
    res.c_fp32.resize(c_elems * nbatch);
    api.memcpy_dtoh_v2(res.c_fp32.data(), c_our.ptr, c_elems * nbatch * 4);
  } else {
    res.c_bits.resize(c_elems * nbatch);
    api.memcpy_dtoh_v2(res.c_bits.data(), c_our.ptr, c_elems * nbatch * 2);
  }
  res.ready = true;
  cleanup();
  return res;
}

// ════════════════════════════════════════════════════════════════════════════
// Runner 3 · Hgemm 单矩阵（cublasHgemm / _64）—— 覆盖用例 1、2、16、17
// ════════════════════════════════════════════════════════════════════════════

struct HgemmSingleCase {
  int m = 8, n = 6, k = 16;
  cublasOperation_t transa = CUBLAS_OP_T;
  cublasOperation_t transb = CUBLAS_OP_N;
  bool use_64 = false;
  uint16_t alpha_bits = kHalfOneBits;
  uint16_t beta_bits = kHalfZeroBits;
};

CaseResult RunHgemmSingleCase(const Hooks& h, const HgemmSingleCase& cs) {
  CaseResult res;
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    res.skip_reason = "CUDA 驱动不可用";
    return res;
  }
  cublasHandle_t handle = nullptr;
  if (OfficialCreate()(&handle) != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
    res.skip_reason = "cublasCreate_v2 失败";
    return res;
  }
  const size_t a_bytes = static_cast<size_t>(cs.m) * cs.k * 2;
  const size_t b_bytes = static_cast<size_t>(cs.k) * cs.n * 2;
  const size_t c_bytes = static_cast<size_t>(cs.m) * cs.n * 2;
  DevBuf a_off{}, b_off{}, c_off{}, a_our{}, b_our{}, c_our{};
  if (api.mem_alloc_v2(&a_off.ptr, a_bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&b_off.ptr, b_bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&c_off.ptr, c_bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&a_our.ptr, a_bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&b_our.ptr, b_bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&c_our.ptr, c_bytes) != CUDA_SUCCESS) {
    OfficialDestroy()(handle);
    res.skip_reason = "设备缓冲分配失败";
    return res;
  }
  {
    std::vector<uint8_t> ones(a_bytes, 0);
    FillOnesHost(ones.data(), cs.m * cs.k, CUDA_R_16F);
    api.memcpy_htod_v2(a_off.ptr, ones.data(), a_bytes);
    api.memcpy_htod_v2(a_our.ptr, ones.data(), a_bytes);
    std::vector<uint8_t> ones_b(b_bytes, 0);
    FillOnesHost(ones_b.data(), cs.k * cs.n, CUDA_R_16F);
    api.memcpy_htod_v2(b_off.ptr, ones_b.data(), b_bytes);
    api.memcpy_htod_v2(b_our.ptr, ones_b.data(), b_bytes);
    std::vector<uint8_t> zeros(c_bytes, 0);
    api.memcpy_htod_v2(c_off.ptr, zeros.data(), c_bytes);
    api.memcpy_htod_v2(c_our.ptr, zeros.data(), c_bytes);
  }
  auto cleanup = [&]() {
    if (a_off.ptr) api.mem_free_v2(a_off.ptr);
    if (b_off.ptr) api.mem_free_v2(b_off.ptr);
    if (c_off.ptr) api.mem_free_v2(c_off.ptr);
    if (a_our.ptr) api.mem_free_v2(a_our.ptr);
    if (b_our.ptr) api.mem_free_v2(b_our.ptr);
    if (c_our.ptr) api.mem_free_v2(c_our.ptr);
    if (handle) OfficialDestroy()(handle);
  };
  const __half alpha = HalfFromBits(cs.alpha_bits);
  const __half beta = HalfFromBits(cs.beta_bits);
  const int lda = ARows(cs.transa, cs.m, cs.k);
  const int ldb = BRows(cs.transb, cs.k, cs.n);
  const int ldc = cs.m;

  if (cs.use_64) {
    res.official_rc = OfficialHgemm64()(handle, cs.transa, cs.transb, cs.m,
                                        cs.n, cs.k, &alpha,
                                        reinterpret_cast<const __half*>(a_off.ptr),
                                        lda,
                                        reinterpret_cast<const __half*>(b_off.ptr),
                                        ldb, &beta,
                                        reinterpret_cast<__half*>(c_off.ptr), ldc);
  } else {
    res.official_rc = OfficialHgemm()(handle, cs.transa, cs.transb, cs.m, cs.n,
                                      cs.k, &alpha,
                                      reinterpret_cast<const __half*>(a_off.ptr),
                                      lda,
                                      reinterpret_cast<const __half*>(b_off.ptr),
                                      ldb, &beta,
                                      reinterpret_cast<__half*>(c_off.ptr), ldc);
  }
  api.stream_synchronize(nullptr);

  res.before = TakeSnapshot(h);
  if (cs.use_64) {
    res.product_rc = ProductHgemm64()(handle, cs.transa, cs.transb, cs.m, cs.n,
                                      cs.k, &alpha,
                                      reinterpret_cast<const __half*>(a_our.ptr),
                                      lda,
                                      reinterpret_cast<const __half*>(b_our.ptr),
                                      ldb, &beta,
                                      reinterpret_cast<__half*>(c_our.ptr), ldc);
  } else {
    res.product_rc = ProductHgemm()(handle, cs.transa, cs.transb, cs.m, cs.n,
                                    cs.k, &alpha,
                                    reinterpret_cast<const __half*>(a_our.ptr),
                                    lda,
                                    reinterpret_cast<const __half*>(b_our.ptr),
                                    ldb, &beta,
                                    reinterpret_cast<__half*>(c_our.ptr), ldc);
  }
  api.stream_synchronize(nullptr);
  res.after = TakeSnapshot(h);

  res.c_type = CUDA_R_16F;
  res.k = cs.k;
  res.c_batch_elems = static_cast<size_t>(cs.m) * cs.n;
  res.c_batch_offsets.push_back(0);
  res.c_bits.resize(static_cast<size_t>(cs.m) * cs.n);
  api.memcpy_dtoh_v2(res.c_bits.data(), c_our.ptr,
                     static_cast<size_t>(cs.m) * cs.n * 2);
  res.ready = true;
  cleanup();
  return res;
}

// ════════════════════════════════════════════════════════════════════════════
// Runner 4 · Hgemm Strided / Batched（覆盖用例 3–6）
//   与 Ex 族同布局，但 alpha/beta 是 __half*、类型恒 fp16、无 compute/algo。
// ════════════════════════════════════════════════════════════════════════════

struct HgemmBatchCase {
  int m = 8, n = 6, k = 16;
  int batch = 2;
  cublasOperation_t transa = CUBLAS_OP_T;
  cublasOperation_t transb = CUBLAS_OP_N;
  bool use_64 = false;
  bool batched = false;  // false → Strided；true → Batched（设备指针数组）
};

CaseResult RunHgemmBatchCase(const Hooks& h, const HgemmBatchCase& cs) {
  CaseResult res;
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    res.skip_reason = "CUDA 驱动不可用";
    return res;
  }
  const size_t a_elems = static_cast<size_t>(cs.m) * cs.k;
  const size_t b_elems = static_cast<size_t>(cs.k) * cs.n;
  const size_t c_elems = static_cast<size_t>(cs.m) * cs.n;
  const size_t nbatch = static_cast<size_t>(cs.batch);

  cublasHandle_t handle = nullptr;
  if (OfficialCreate()(&handle) != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
    res.skip_reason = "cublasCreate_v2 失败";
    return res;
  }
  DevBuf a_off{}, b_off{}, c_off{}, a_our{}, b_our{}, c_our{}, d_pa{}, d_pb{},
      d_pc{}, d_pa_o{}, d_pb_o{}, d_pc_o{};
  bool ok = api.mem_alloc_v2(&a_off.ptr, a_elems * nbatch * 2) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&b_off.ptr, b_elems * nbatch * 2) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&c_off.ptr, c_elems * nbatch * 2) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&a_our.ptr, a_elems * nbatch * 2) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&b_our.ptr, b_elems * nbatch * 2) == CUDA_SUCCESS &&
            api.mem_alloc_v2(&c_our.ptr, c_elems * nbatch * 2) == CUDA_SUCCESS;
  if (cs.batched) {
    ok = ok && api.mem_alloc_v2(&d_pa.ptr, nbatch * sizeof(void*)) == CUDA_SUCCESS &&
         api.mem_alloc_v2(&d_pb.ptr, nbatch * sizeof(void*)) == CUDA_SUCCESS &&
         api.mem_alloc_v2(&d_pc.ptr, nbatch * sizeof(void*)) == CUDA_SUCCESS &&
         api.mem_alloc_v2(&d_pa_o.ptr, nbatch * sizeof(void*)) == CUDA_SUCCESS &&
         api.mem_alloc_v2(&d_pb_o.ptr, nbatch * sizeof(void*)) == CUDA_SUCCESS &&
         api.mem_alloc_v2(&d_pc_o.ptr, nbatch * sizeof(void*)) == CUDA_SUCCESS;
  }
  if (!ok) {
    OfficialDestroy()(handle);
    res.skip_reason = "设备缓冲分配失败";
    return res;
  }
  {
    std::vector<uint8_t> ones(a_elems * nbatch * 2, 0);
    FillOnesHost(ones.data(), a_elems * nbatch, CUDA_R_16F);
    api.memcpy_htod_v2(a_off.ptr, ones.data(), a_elems * nbatch * 2);
    api.memcpy_htod_v2(a_our.ptr, ones.data(), a_elems * nbatch * 2);
    std::vector<uint8_t> ones_b(b_elems * nbatch * 2, 0);
    FillOnesHost(ones_b.data(), b_elems * nbatch, CUDA_R_16F);
    api.memcpy_htod_v2(b_off.ptr, ones_b.data(), b_elems * nbatch * 2);
    api.memcpy_htod_v2(b_our.ptr, ones_b.data(), b_elems * nbatch * 2);
    std::vector<uint8_t> zeros(c_elems * nbatch * 2, 0);
    api.memcpy_htod_v2(c_off.ptr, zeros.data(), c_elems * nbatch * 2);
    api.memcpy_htod_v2(c_our.ptr, zeros.data(), c_elems * nbatch * 2);
  }
  if (cs.batched) {
    std::vector<CUdeviceptr> pa(nbatch), pb(nbatch), pc(nbatch);
    std::vector<CUdeviceptr> pa_o(nbatch), pb_o(nbatch), pc_o(nbatch);
    for (size_t i = 0; i < nbatch; ++i) {
      pa[i] = a_off.ptr + i * a_elems * 2;
      pb[i] = b_off.ptr + i * b_elems * 2;
      pc[i] = c_off.ptr + i * c_elems * 2;
      pa_o[i] = a_our.ptr + i * a_elems * 2;
      pb_o[i] = b_our.ptr + i * b_elems * 2;
      pc_o[i] = c_our.ptr + i * c_elems * 2;
    }
    ok = api.memcpy_htod_v2(d_pa.ptr, pa.data(), nbatch * sizeof(void*)) ==
                 CUDA_SUCCESS &&
         api.memcpy_htod_v2(d_pb.ptr, pb.data(), nbatch * sizeof(void*)) ==
                 CUDA_SUCCESS &&
         api.memcpy_htod_v2(d_pc.ptr, pc.data(), nbatch * sizeof(void*)) ==
                 CUDA_SUCCESS &&
         api.memcpy_htod_v2(d_pa_o.ptr, pa_o.data(), nbatch * sizeof(void*)) ==
                 CUDA_SUCCESS &&
         api.memcpy_htod_v2(d_pb_o.ptr, pb_o.data(), nbatch * sizeof(void*)) ==
                 CUDA_SUCCESS &&
         api.memcpy_htod_v2(d_pc_o.ptr, pc_o.data(), nbatch * sizeof(void*)) ==
                 CUDA_SUCCESS;
    if (!ok) {
      OfficialDestroy()(handle);
      res.skip_reason = "指针数组上传失败";
      return res;
    }
  }
  auto cleanup = [&]() {
    if (a_off.ptr) api.mem_free_v2(a_off.ptr);
    if (b_off.ptr) api.mem_free_v2(b_off.ptr);
    if (c_off.ptr) api.mem_free_v2(c_off.ptr);
    if (a_our.ptr) api.mem_free_v2(a_our.ptr);
    if (b_our.ptr) api.mem_free_v2(b_our.ptr);
    if (c_our.ptr) api.mem_free_v2(c_our.ptr);
    if (d_pa.ptr) api.mem_free_v2(d_pa.ptr);
    if (d_pb.ptr) api.mem_free_v2(d_pb.ptr);
    if (d_pc.ptr) api.mem_free_v2(d_pc.ptr);
    if (d_pa_o.ptr) api.mem_free_v2(d_pa_o.ptr);
    if (d_pb_o.ptr) api.mem_free_v2(d_pb_o.ptr);
    if (d_pc_o.ptr) api.mem_free_v2(d_pc_o.ptr);
    if (handle) OfficialDestroy()(handle);
  };

  const __half alpha = HalfFromBits(kHalfOneBits);
  const __half beta = HalfFromBits(kHalfZeroBits);
  const int lda = ARows(cs.transa, cs.m, cs.k);
  const int ldb = BRows(cs.transb, cs.k, cs.n);
  const int ldc = cs.m;
  const long long stride_a = static_cast<long long>(a_elems);
  const long long stride_b = static_cast<long long>(b_elems);
  const long long stride_c = static_cast<long long>(c_elems);

  // 官方参照。
  if (cs.batched) {
    if (cs.use_64) {
      res.official_rc = OfficialHgemmBatched64()(
          handle, cs.transa, cs.transb, cs.m, cs.n, cs.k, &alpha,
          reinterpret_cast<const __half* const*>(d_pa.ptr), lda,
          reinterpret_cast<const __half* const*>(d_pb.ptr), ldb, &beta,
          reinterpret_cast<__half* const*>(d_pc.ptr), ldc, cs.batch);
    } else {
      res.official_rc = OfficialHgemmBatched()(
          handle, cs.transa, cs.transb, cs.m, cs.n, cs.k, &alpha,
          reinterpret_cast<const __half* const*>(d_pa.ptr), lda,
          reinterpret_cast<const __half* const*>(d_pb.ptr), ldb, &beta,
          reinterpret_cast<__half* const*>(d_pc.ptr), ldc, cs.batch);
    }
  } else {
    if (cs.use_64) {
      res.official_rc = OfficialHgemmStrided64()(
          handle, cs.transa, cs.transb, cs.m, cs.n, cs.k, &alpha,
          reinterpret_cast<const __half*>(a_off.ptr), lda, stride_a,
          reinterpret_cast<const __half*>(b_off.ptr), ldb, stride_b, &beta,
          reinterpret_cast<__half*>(c_off.ptr), ldc, stride_c, cs.batch);
    } else {
      res.official_rc = OfficialHgemmStrided()(
          handle, cs.transa, cs.transb, cs.m, cs.n, cs.k, &alpha,
          reinterpret_cast<const __half*>(a_off.ptr), lda, stride_a,
          reinterpret_cast<const __half*>(b_off.ptr), ldb, stride_b, &beta,
          reinterpret_cast<__half*>(c_off.ptr), ldc, stride_c, cs.batch);
    }
  }
  api.stream_synchronize(nullptr);

  res.before = TakeSnapshot(h);
  // 产物。
  if (cs.batched) {
    if (cs.use_64) {
      res.product_rc = ProductHgemmBatched64()(
          handle, cs.transa, cs.transb, cs.m, cs.n, cs.k, &alpha,
          reinterpret_cast<const __half* const*>(d_pa_o.ptr), lda,
          reinterpret_cast<const __half* const*>(d_pb_o.ptr), ldb, &beta,
          reinterpret_cast<__half* const*>(d_pc_o.ptr), ldc, cs.batch);
    } else {
      res.product_rc = ProductHgemmBatched()(
          handle, cs.transa, cs.transb, cs.m, cs.n, cs.k, &alpha,
          reinterpret_cast<const __half* const*>(d_pa_o.ptr), lda,
          reinterpret_cast<const __half* const*>(d_pb_o.ptr), ldb, &beta,
          reinterpret_cast<__half* const*>(d_pc_o.ptr), ldc, cs.batch);
    }
  } else {
    if (cs.use_64) {
      res.product_rc = ProductHgemmStrided64()(
          handle, cs.transa, cs.transb, cs.m, cs.n, cs.k, &alpha,
          reinterpret_cast<const __half*>(a_our.ptr), lda, stride_a,
          reinterpret_cast<const __half*>(b_our.ptr), ldb, stride_b, &beta,
          reinterpret_cast<__half*>(c_our.ptr), ldc, stride_c, cs.batch);
    } else {
      res.product_rc = ProductHgemmStrided()(
          handle, cs.transa, cs.transb, cs.m, cs.n, cs.k, &alpha,
          reinterpret_cast<const __half*>(a_our.ptr), lda, stride_a,
          reinterpret_cast<const __half*>(b_our.ptr), ldb, stride_b, &beta,
          reinterpret_cast<__half*>(c_our.ptr), ldc, stride_c, cs.batch);
    }
  }
  api.stream_synchronize(nullptr);
  res.after = TakeSnapshot(h);

  res.c_type = CUDA_R_16F;
  res.k = cs.k;
  res.c_batch_elems = c_elems;
  for (size_t i = 0; i < nbatch; ++i) {
    res.c_batch_offsets.push_back(i * c_elems);
  }
  res.c_bits.resize(c_elems * nbatch);
  api.memcpy_dtoh_v2(res.c_bits.data(), c_our.ptr, c_elems * nbatch * 2);
  res.ready = true;
  cleanup();
  return res;
}

// ════════════════════════════════════════════════════════════════════════════
// Runner 5 · GemmEx_64 单矩阵（覆盖用例 13）
// ════════════════════════════════════════════════════════════════════════════

CaseResult RunGemmEx64Case(const Hooks& h, cudaDataType type) {
  CaseResult res;
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    res.skip_reason = "CUDA 驱动不可用";
    return res;
  }
  const size_t es = ElemSize(type);
  const int m = 8, n = 6, k = 16;
  cublasHandle_t handle = nullptr;
  if (OfficialCreate()(&handle) != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
    res.skip_reason = "cublasCreate_v2 失败";
    return res;
  }
  const size_t a_bytes = static_cast<size_t>(m) * k * es;
  const size_t b_bytes = static_cast<size_t>(k) * n * es;
  const size_t c_bytes = static_cast<size_t>(m) * n * es;
  DevBuf a_off{}, b_off{}, c_off{}, a_our{}, b_our{}, c_our{};
  if (api.mem_alloc_v2(&a_off.ptr, a_bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&b_off.ptr, b_bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&c_off.ptr, c_bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&a_our.ptr, a_bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&b_our.ptr, b_bytes) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&c_our.ptr, c_bytes) != CUDA_SUCCESS) {
    OfficialDestroy()(handle);
    res.skip_reason = "设备缓冲分配失败";
    return res;
  }
  {
    std::vector<uint8_t> ones(a_bytes, 0);
    FillOnesHost(ones.data(), m * k, type);
    api.memcpy_htod_v2(a_off.ptr, ones.data(), a_bytes);
    api.memcpy_htod_v2(a_our.ptr, ones.data(), a_bytes);
    std::vector<uint8_t> ones_b(b_bytes, 0);
    FillOnesHost(ones_b.data(), k * n, type);
    api.memcpy_htod_v2(b_off.ptr, ones_b.data(), b_bytes);
    api.memcpy_htod_v2(b_our.ptr, ones_b.data(), b_bytes);
    std::vector<uint8_t> zeros(c_bytes, 0);
    api.memcpy_htod_v2(c_off.ptr, zeros.data(), c_bytes);
    api.memcpy_htod_v2(c_our.ptr, zeros.data(), c_bytes);
  }
  auto cleanup = [&]() {
    if (a_off.ptr) api.mem_free_v2(a_off.ptr);
    if (b_off.ptr) api.mem_free_v2(b_off.ptr);
    if (c_off.ptr) api.mem_free_v2(c_off.ptr);
    if (a_our.ptr) api.mem_free_v2(a_our.ptr);
    if (b_our.ptr) api.mem_free_v2(b_our.ptr);
    if (c_our.ptr) api.mem_free_v2(c_our.ptr);
    if (handle) OfficialDestroy()(handle);
  };
  const float alpha = 1.0f, beta = 0.0f;
  const int lda = k;   // transa=T → A 存 k×m... 列主序 ld 下限 = k（与实现同式）
  const int ldb = k;   // transb=N → B 存 k×n → ld 下限 = k
  const int ldc = m;

  res.official_rc = OfficialGemmEx64()(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha,
      reinterpret_cast<const void*>(a_off.ptr), type, lda,
      reinterpret_cast<const void*>(b_off.ptr), type, ldb, &beta,
      reinterpret_cast<void*>(c_off.ptr), type, ldc, CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  api.stream_synchronize(nullptr);

  res.before = TakeSnapshot(h);
  res.product_rc = ProductGemmEx64()(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha,
      reinterpret_cast<const void*>(a_our.ptr), type, lda,
      reinterpret_cast<const void*>(b_our.ptr), type, ldb, &beta,
      reinterpret_cast<void*>(c_our.ptr), type, ldc, CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  api.stream_synchronize(nullptr);
  res.after = TakeSnapshot(h);

  res.c_type = type;
  res.k = k;
  res.c_batch_elems = static_cast<size_t>(m) * n;
  res.c_batch_offsets.push_back(0);
  if (type == CUDA_R_32F) {
    res.c_fp32.resize(static_cast<size_t>(m) * n);
    api.memcpy_dtoh_v2(res.c_fp32.data(), c_our.ptr,
                       static_cast<size_t>(m) * n * 4);
  } else {
    res.c_bits.resize(static_cast<size_t>(m) * n);
    api.memcpy_dtoh_v2(res.c_bits.data(), c_our.ptr,
                       static_cast<size_t>(m) * n * 2);
  }
  res.ready = true;
  cleanup();
  return res;
}

// ════════════════════════════════════════════════════════════════════════════
// Runner 6 · Grouped（GemmGroupedBatchedEx / _64）—— 覆盖用例 14、15、27、28
//   元数据数组在主机（32 位 int* / 64 位 int64_t*）；A/B/C 指针数组在设备
//   （长度 problem_count = Σ group_size）。
// ════════════════════════════════════════════════════════════════════════════

struct GroupedCase {
  cudaDataType type = CUDA_R_16F;
  int group_count = 2;
  std::vector<int> group_sizes = {1, 2};
  // 各组维度（默认全同：m=8 n=6 k=16）。
  std::vector<int> m = {8, 8};
  std::vector<int> n = {6, 6};
  std::vector<int> k = {16, 16};
  cublasOperation_t transa = CUBLAS_OP_T;
  cublasOperation_t transb = CUBLAS_OP_N;
  float alpha0 = 1.0f;
  float alpha1 = 1.0f;  // 用例 28：alpha1 = 2.0
  float beta0 = 0.0f;
  float beta1 = 0.0f;
  bool use_64 = false;
  int zero_group_size_index = -1;  // 用例 27：把该组的 group_size 置 0
};

CaseResult RunGroupedCase(const Hooks& h, const GroupedCase& cs) {
  CaseResult res;
  const DriverApi& api = GetDriver();
  if (!api.ok) {
    res.skip_reason = "CUDA 驱动不可用";
    return res;
  }
  const size_t es = ElemSize(cs.type);
  if (es == 0 || cs.group_count != 2 || cs.group_sizes.size() != 2) {
    res.skip_reason = "本 runner 只支持 2 组";
    return res;
  }
  std::vector<int> group_sizes = cs.group_sizes;
  if (cs.zero_group_size_index >= 0) {
    group_sizes[static_cast<size_t>(cs.zero_group_size_index)] = 0;
  }
  const int problem_count = group_sizes[0] + group_sizes[1];
  if (problem_count <= 0) {
    res.skip_reason = "problem_count 必须为正";
    return res;
  }

  cublasHandle_t handle = nullptr;
  if (OfficialCreate()(&handle) != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
    res.skip_reason = "cublasCreate_v2 失败";
    return res;
  }

  // 每组的 A/B/C 缓冲（每组独立分配，指针数组指向它）。
  struct GroupBufs {
    DevBuf a, b, c;
  };
  GroupBufs off[2], our[2];
  bool ok = true;
  for (int g = 0; g < 2; ++g) {
    const size_t a_bytes =
        static_cast<size_t>(cs.m[g]) * cs.k[g] * es *
        std::max(group_sizes[g], 1);
    const size_t b_bytes =
        static_cast<size_t>(cs.k[g]) * cs.n[g] * es *
        std::max(group_sizes[g], 1);
    const size_t c_bytes =
        static_cast<size_t>(cs.m[g]) * cs.n[g] * es *
        std::max(group_sizes[g], 1);
    ok = ok && api.mem_alloc_v2(&off[g].a.ptr, a_bytes) == CUDA_SUCCESS &&
         api.mem_alloc_v2(&off[g].b.ptr, b_bytes) == CUDA_SUCCESS &&
         api.mem_alloc_v2(&off[g].c.ptr, c_bytes) == CUDA_SUCCESS &&
         api.mem_alloc_v2(&our[g].a.ptr, a_bytes) == CUDA_SUCCESS &&
         api.mem_alloc_v2(&our[g].b.ptr, b_bytes) == CUDA_SUCCESS &&
         api.mem_alloc_v2(&our[g].c.ptr, c_bytes) == CUDA_SUCCESS;
  }
  DevBuf d_pa{}, d_pb{}, d_pc{}, d_pa_o{}, d_pb_o{}, d_pc_o{};
  ok = ok && api.mem_alloc_v2(&d_pa.ptr, problem_count * sizeof(void*)) ==
                 CUDA_SUCCESS &&
       api.mem_alloc_v2(&d_pb.ptr, problem_count * sizeof(void*)) ==
               CUDA_SUCCESS &&
       api.mem_alloc_v2(&d_pc.ptr, problem_count * sizeof(void*)) ==
               CUDA_SUCCESS &&
       api.mem_alloc_v2(&d_pa_o.ptr, problem_count * sizeof(void*)) ==
               CUDA_SUCCESS &&
       api.mem_alloc_v2(&d_pb_o.ptr, problem_count * sizeof(void*)) ==
               CUDA_SUCCESS &&
       api.mem_alloc_v2(&d_pc_o.ptr, problem_count * sizeof(void*)) ==
               CUDA_SUCCESS;
  if (!ok) {
    OfficialDestroy()(handle);
    res.skip_reason = "设备缓冲分配失败";
    return res;
  }
  // 填 1 / 0 + 组内指针数组。
  {
    std::vector<CUdeviceptr> pa(problem_count), pb(problem_count),
        pc(problem_count), pa_o(problem_count), pb_o(problem_count),
        pc_o(problem_count);
    int idx = 0;
    for (int g = 0; g < 2; ++g) {
      const size_t cnt = std::max(group_sizes[g], 1);
      const size_t a_bytes = static_cast<size_t>(cs.m[g]) * cs.k[g] * es * cnt;
      const size_t b_bytes = static_cast<size_t>(cs.k[g]) * cs.n[g] * es * cnt;
      const size_t c_bytes = static_cast<size_t>(cs.m[g]) * cs.n[g] * es * cnt;
      std::vector<uint8_t> ones(a_bytes, 0);
      FillOnesHost(ones.data(), a_bytes / es, cs.type);
      api.memcpy_htod_v2(off[g].a.ptr, ones.data(), a_bytes);
      api.memcpy_htod_v2(our[g].a.ptr, ones.data(), a_bytes);
      std::vector<uint8_t> ones_b(b_bytes, 0);
      FillOnesHost(ones_b.data(), b_bytes / es, cs.type);
      api.memcpy_htod_v2(off[g].b.ptr, ones_b.data(), b_bytes);
      api.memcpy_htod_v2(our[g].b.ptr, ones_b.data(), b_bytes);
      std::vector<uint8_t> zeros(c_bytes, 0);
      api.memcpy_htod_v2(off[g].c.ptr, zeros.data(), c_bytes);
      api.memcpy_htod_v2(our[g].c.ptr, zeros.data(), c_bytes);
      for (size_t j = 0; j < cnt; ++j) {
        pa[idx] = off[g].a.ptr + j * static_cast<size_t>(cs.m[g]) * cs.k[g] * es;
        pb[idx] = off[g].b.ptr + j * static_cast<size_t>(cs.k[g]) * cs.n[g] * es;
        pc[idx] = off[g].c.ptr + j * static_cast<size_t>(cs.m[g]) * cs.n[g] * es;
        pa_o[idx] = our[g].a.ptr +
                    j * static_cast<size_t>(cs.m[g]) * cs.k[g] * es;
        pb_o[idx] = our[g].b.ptr +
                    j * static_cast<size_t>(cs.k[g]) * cs.n[g] * es;
        pc_o[idx] = our[g].c.ptr +
                    j * static_cast<size_t>(cs.m[g]) * cs.n[g] * es;
        ++idx;
      }
    }
    ok = api.memcpy_htod_v2(d_pa.ptr, pa.data(), problem_count * sizeof(void*)) ==
                 CUDA_SUCCESS &&
         api.memcpy_htod_v2(d_pb.ptr, pb.data(), problem_count * sizeof(void*)) ==
                 CUDA_SUCCESS &&
         api.memcpy_htod_v2(d_pc.ptr, pc.data(), problem_count * sizeof(void*)) ==
                 CUDA_SUCCESS &&
         api.memcpy_htod_v2(d_pa_o.ptr, pa_o.data(),
                            problem_count * sizeof(void*)) == CUDA_SUCCESS &&
         api.memcpy_htod_v2(d_pb_o.ptr, pb_o.data(),
                            problem_count * sizeof(void*)) == CUDA_SUCCESS &&
         api.memcpy_htod_v2(d_pc_o.ptr, pc_o.data(),
                            problem_count * sizeof(void*)) == CUDA_SUCCESS;
  }
  if (!ok) {
    OfficialDestroy()(handle);
    res.skip_reason = "指针数组上传失败";
    return res;
  }

  auto cleanup = [&]() {
    for (int g = 0; g < 2; ++g) {
      if (off[g].a.ptr) api.mem_free_v2(off[g].a.ptr);
      if (off[g].b.ptr) api.mem_free_v2(off[g].b.ptr);
      if (off[g].c.ptr) api.mem_free_v2(off[g].c.ptr);
      if (our[g].a.ptr) api.mem_free_v2(our[g].a.ptr);
      if (our[g].b.ptr) api.mem_free_v2(our[g].b.ptr);
      if (our[g].c.ptr) api.mem_free_v2(our[g].c.ptr);
    }
    if (d_pa.ptr) api.mem_free_v2(d_pa.ptr);
    if (d_pb.ptr) api.mem_free_v2(d_pb.ptr);
    if (d_pc.ptr) api.mem_free_v2(d_pc.ptr);
    if (d_pa_o.ptr) api.mem_free_v2(d_pa_o.ptr);
    if (d_pb_o.ptr) api.mem_free_v2(d_pb_o.ptr);
    if (d_pc_o.ptr) api.mem_free_v2(d_pc_o.ptr);
    if (handle) OfficialDestroy()(handle);
  };

  // 主机元数据数组（32/64 两套，按 use_64 选）。
  const cublasOperation_t transa_arr[2] = {cs.transa, cs.transa};
  const cublasOperation_t transb_arr[2] = {cs.transb, cs.transb};
  const float alpha_arr[2] = {cs.alpha0, cs.alpha1};
  const float beta_arr[2] = {cs.beta0, cs.beta1};
  const int lda_arr[2] = {ARows(cs.transa, cs.m[0], cs.k[0]),
                          ARows(cs.transa, cs.m[1], cs.k[1])};
  const int ldb_arr[2] = {BRows(cs.transb, cs.k[0], cs.n[0]),
                          BRows(cs.transb, cs.k[1], cs.n[1])};
  const int ldc_arr[2] = {cs.m[0], cs.m[1]};

  // 官方参照。
  if (cs.use_64) {
    const int64_t m_arr[2] = {cs.m[0], cs.m[1]};
    const int64_t n_arr[2] = {cs.n[0], cs.n[1]};
    const int64_t k_arr[2] = {cs.k[0], cs.k[1]};
    const int64_t lda64[2] = {lda_arr[0], lda_arr[1]};
    const int64_t ldb64[2] = {ldb_arr[0], ldb_arr[1]};
    const int64_t ldc64[2] = {ldc_arr[0], ldc_arr[1]};
    const int64_t gs[2] = {group_sizes[0], group_sizes[1]};
    res.official_rc = OfficialGemmGroupedEx64()(
        handle, transa_arr, transb_arr, m_arr, n_arr, k_arr, alpha_arr,
        reinterpret_cast<const void* const*>(d_pa.ptr), cs.type, lda64,
        reinterpret_cast<const void* const*>(d_pb.ptr), cs.type, ldb64,
        beta_arr, reinterpret_cast<void* const*>(d_pc.ptr), cs.type, ldc64, 2,
        gs, CUBLAS_COMPUTE_32F);
  } else {
    const int gs[2] = {group_sizes[0], group_sizes[1]};
    res.official_rc = OfficialGemmGroupedEx()(
        handle, transa_arr, transb_arr, cs.m.data(), cs.n.data(), cs.k.data(),
        alpha_arr, reinterpret_cast<const void* const*>(d_pa.ptr), cs.type,
        lda_arr, reinterpret_cast<const void* const*>(d_pb.ptr), cs.type,
        ldb_arr, beta_arr, reinterpret_cast<void* const*>(d_pc.ptr), cs.type,
        ldc_arr, 2, gs, CUBLAS_COMPUTE_32F);
  }
  api.stream_synchronize(nullptr);

  res.before = TakeSnapshot(h);
  // 产物。
  if (cs.use_64) {
    const int64_t m_arr[2] = {cs.m[0], cs.m[1]};
    const int64_t n_arr[2] = {cs.n[0], cs.n[1]};
    const int64_t k_arr[2] = {cs.k[0], cs.k[1]};
    const int64_t lda64[2] = {lda_arr[0], lda_arr[1]};
    const int64_t ldb64[2] = {ldb_arr[0], ldb_arr[1]};
    const int64_t ldc64[2] = {ldc_arr[0], ldc_arr[1]};
    const int64_t gs[2] = {group_sizes[0], group_sizes[1]};
    res.product_rc = ProductGemmGroupedEx64()(
        handle, transa_arr, transb_arr, m_arr, n_arr, k_arr, alpha_arr,
        reinterpret_cast<const void* const*>(d_pa_o.ptr), cs.type, lda64,
        reinterpret_cast<const void* const*>(d_pb_o.ptr), cs.type, ldb64,
        beta_arr, reinterpret_cast<void* const*>(d_pc_o.ptr), cs.type, ldc64, 2,
        gs, CUBLAS_COMPUTE_32F);
  } else {
    const int gs[2] = {group_sizes[0], group_sizes[1]};
    res.product_rc = ProductGemmGroupedEx()(
        handle, transa_arr, transb_arr, cs.m.data(), cs.n.data(), cs.k.data(),
        alpha_arr, reinterpret_cast<const void* const*>(d_pa_o.ptr), cs.type,
        lda_arr, reinterpret_cast<const void* const*>(d_pb_o.ptr), cs.type,
        ldb_arr, beta_arr, reinterpret_cast<void* const*>(d_pc_o.ptr), cs.type,
        ldc_arr, 2, gs, CUBLAS_COMPUTE_32F);
  }
  api.stream_synchronize(nullptr);
  res.after = TakeSnapshot(h);

  // C 读回：逐组逐条目检查 C≡k（k 按组取）。
  res.c_type = cs.type;
  res.c_batch_offsets.clear();
  // 用「逐组检查」而不是统一 offsets —— 各组 k 可能不同。
  res.ready = true;
  // 把读回塞进逐组检查：各组 k 可能不同 → 逐组逐条目断言（局部变量）。
  {
    bool all_k = true;
    for (int g = 0; g < 2; ++g) {
      for (int j = 0; j < group_sizes[g]; ++j) {
        const size_t cnt = static_cast<size_t>(cs.m[g]) * cs.n[g];
        if (cs.type == CUDA_R_32F) {
          std::vector<float> c(cnt);
          api.memcpy_dtoh_v2(c.data(), our[g].c.ptr + j * cnt * 4, cnt * 4);
          for (float v : c) {
            if (v != static_cast<float>(cs.k[g])) all_k = false;
          }
        } else {
          std::vector<uint16_t> c(cnt);
          api.memcpy_dtoh_v2(c.data(), our[g].c.ptr + j * cnt * 2, cnt * 2);
          for (uint16_t bits : c) {
            if (BitsToFloat(bits, cs.type) != static_cast<float>(cs.k[g])) {
              all_k = false;
            }
          }
        }
      }
    }
    res.group_all_k = all_k;
  }
  cleanup();
  return res;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// 1–6. Hgemm 家族 local 路由（钩子 Δ + C≡k）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasGemmBatchedFamily, HgemmRoutesToLocal) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  HgemmSingleCase c;  // 默认：fp16 (T,N) m=8 n=6 k=16 alpha=1h beta=0h
  const CaseResult r = RunHgemmSingleCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after,
                                opencuda::cublas::kGemmExRejectNone)
                  .empty());
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.half - r.before.half, 1ULL);
  EXPECT_EQ(r.after.bf16 - r.before.bf16, 0ULL);
  EXPECT_EQ(r.after.fp32 - r.before.fp32, 0ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(static_cast<int>(r.product_rc), static_cast<int>(r.official_rc));
  EXPECT_TRUE(CheckCAllK(r));  // 内核真的算了：C≡k=16
}

TEST(CublasGemmBatchedFamily, Hgemm64InRangeRoutesToLocal) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  HgemmSingleCase c;
  c.use_64 = true;  // _64 范围检查的**通过侧**（出界侧见 SA-0105 报告：官方
                    // 会真算 2^31 维 → 小缓冲 OOB → 只能独立进程探针）
  const CaseResult r = RunHgemmSingleCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.half - r.before.half, 1ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(CheckCAllK(r));
}

TEST(CublasGemmBatchedFamily, HgemmStridedBatchedRoutesToLocal) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  HgemmBatchCase c;
  c.batch = 3;
  const CaseResult r = RunHgemmBatchCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.half - r.before.half, 3ULL);  // 每批一次启动
  EXPECT_EQ(static_cast<int>(r.product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(CheckCAllK(r));  // 3 批全部 C≡k（循环启动语义正确）
}

TEST(CublasGemmBatchedFamily, HgemmStridedBatched64RoutesToLocal) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  HgemmBatchCase c;
  c.batch = 2;
  c.use_64 = true;
  const CaseResult r = RunHgemmBatchCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.half - r.before.half, 2ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(CheckCAllK(r));
}

TEST(CublasGemmBatchedFamily, HgemmBatchedRoutesToLocal) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  HgemmBatchCase c;
  c.batch = 2;
  c.batched = true;  // 设备指针数组路径（DtoH 读回 + 逐条目启动）
  const CaseResult r = RunHgemmBatchCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.half - r.before.half, 2ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(CheckCAllK(r));
}

TEST(CublasGemmBatchedFamily, HgemmBatched64RoutesToLocal) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  HgemmBatchCase c;
  c.batch = 2;
  c.batched = true;
  c.use_64 = true;
  const CaseResult r = RunHgemmBatchCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.half - r.before.half, 2ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(CheckCAllK(r));
}

// ════════════════════════════════════════════════════════════════════════════
// 7–15. Ex 族 + GemmEx_64 + Grouped 的 local 路由（三类型分核）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasGemmBatchedFamily, GemmStridedBatchedExFp16RoutesToHalf) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  StridedExCase c;  // 默认 fp16 (T,N) batch=2
  const CaseResult r = RunStridedExCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.half - r.before.half, 2ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(CheckCAllK(r));
}

TEST(CublasGemmBatchedFamily, GemmStridedBatchedExBf16RoutesToBf16) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  StridedExCase c;
  c.type = CUDA_R_16BF;
  const CaseResult r = RunStridedExCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.bf16 - r.before.bf16, 2ULL);  // 分核路由
  EXPECT_EQ(r.after.half - r.before.half, 0ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(CheckCAllK(r));
}

TEST(CublasGemmBatchedFamily, GemmStridedBatchedExFp32RoutesToFp32) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  StridedExCase c;
  c.type = CUDA_R_32F;  // fp32 → LaunchGemmFp32（本批任务书面：{16F,16BF,32F}）
  const CaseResult r = RunStridedExCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.fp32 - r.before.fp32, 2ULL);
  EXPECT_EQ(r.after.half - r.before.half, 0ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(CheckCAllK(r));
}

TEST(CublasGemmBatchedFamily, GemmStridedBatchedEx64RoutesToLocal) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  StridedExCase c;
  c.use_64 = true;
  const CaseResult r = RunStridedExCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.half - r.before.half, 2ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(CheckCAllK(r));
}

TEST(CublasGemmBatchedFamily, GemmStridedBatchedExLooseStrideRoutesToLocal) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  StridedExCase c;
  c.stride_pad_a = 64;  // stride_a > 存储尺寸（loose；偏移算术的真实场景）
  const CaseResult r = RunStridedExCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.half - r.before.half, 2ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(CheckCAllK(r));
}

TEST(CublasGemmBatchedFamily, GemmBatchedExFp16RoutesToHalf) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  BatchedExCase c;  // 默认 fp16 batch=2（设备指针数组）
  const CaseResult r = RunBatchedExCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.half - r.before.half, 2ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(CheckCAllK(r));
}

TEST(CublasGemmBatchedFamily, GemmBatchedEx64Bf16RoutesToBf16) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  BatchedExCase c;
  c.type = CUDA_R_16BF;
  c.use_64 = true;
  const CaseResult r = RunBatchedExCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.bf16 - r.before.bf16, 2ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(CheckCAllK(r));
}

TEST(CublasGemmBatchedFamily, GemmEx64RoutesToLocal) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  const CaseResult r = RunGemmEx64Case(h, CUDA_R_16F);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.half - r.before.half, 1ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_EQ(static_cast<int>(r.product_rc), static_cast<int>(r.official_rc));
  EXPECT_TRUE(CheckCAllK(r));
}

TEST(CublasGemmBatchedFamily, GemmGroupedBatchedExFp16RoutesToHalf) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GroupedCase c;  // 默认 fp16 2 组 {1,2}（problem_count=3）
  const CaseResult r = RunGroupedCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.half - r.before.half, 3ULL);  // 逐组逐条目
  EXPECT_EQ(static_cast<int>(r.product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(r.group_all_k);
}

TEST(CublasGemmBatchedFamily, GemmGroupedBatchedEx64Fp32RoutesToFp32) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GroupedCase c;
  c.type = CUDA_R_32F;
  c.use_64 = true;
  c.group_sizes = {2, 1};  // 与默认 {1,2} 不同的组规模（problem_count=3）
  const CaseResult r = RunGroupedCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.local - r.before.local, 1ULL);
  EXPECT_EQ(r.after.fp32 - r.before.fp32, 3ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
  EXPECT_TRUE(r.group_all_k);
}

// ════════════════════════════════════════════════════════════════════════════
// 16–28. forward 路由（对应 reason +1，local/launch 不动，rc 与官方一致）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasGemmBatchedFamily, HgemmAlphaTwoForwards) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  HgemmSingleCase c;
  c.alpha_bits = kHalfTwoBits;  // alpha=2h → 非 1 → 转发
  const CaseResult r = RunHgemmSingleCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[kRAlphaBeta] -
                r.before.reject[kRAlphaBeta],
            1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, kRAlphaBeta)
                  .empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
  EXPECT_EQ(r.after.half - r.before.half, 0ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc), static_cast<int>(r.official_rc));
}

TEST(CublasGemmBatchedFamily, HgemmTransCForwards) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  HgemmSingleCase c;
  c.transa = CUBLAS_OP_C;  // 非 {N,T} → 转发
  const CaseResult r = RunHgemmSingleCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[kRTransA] -
                r.before.reject[kRTransA],
            1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, kRTransA)
                  .empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
}

TEST(CublasGemmBatchedFamily, StridedExBatchZeroForwards) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  StridedExCase c;
  c.batch_override = 0;  // batchCount=0 → 转发（零批次语义由官方定义）
  const CaseResult r = RunStridedExCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[kRFamBatchCount] -
                r.before.reject[kRFamBatchCount],
            1ULL);
  EXPECT_TRUE(
      DiffRejectsExcept(r.before, r.after, kRFamBatchCount)
          .empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
  EXPECT_EQ(r.after.half - r.before.half, 0ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc), static_cast<int>(r.official_rc));
}

TEST(CublasGemmBatchedFamily, StridedExNegativeStrideForwards) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  StridedExCase c;
  c.negative_stride = true;  // 负 stride → 转发（官方语义无公开文档依据，不猜）
  const CaseResult r = RunStridedExCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[kRFamStride] -
                r.before.reject[kRFamStride],
            1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, kRFamStride)
                  .empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
  EXPECT_EQ(r.after.half - r.before.half, 0ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc), static_cast<int>(r.official_rc));
}

TEST(CublasGemmBatchedFamily, StridedExPinnedAlgoForwards) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  StridedExCase c;
  c.algo = CUBLAS_GEMM_ALGO0;  // 钉死算法 → 转发（PM 批准只放哨兵 -1/99）
  const CaseResult r = RunStridedExCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[kRAlgo] - r.before.reject[kRAlgo],
            1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, kRAlgo).empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc), static_cast<int>(r.official_rc));
}

TEST(CublasGemmBatchedFamily, StridedExCompute16FForwards) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  StridedExCase c;
  c.compute = CUBLAS_COMPUTE_16F;  // 非 COMPUTE_32F → 转发
  const CaseResult r = RunStridedExCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[kRComputeType] -
                r.before.reject[kRComputeType],
            1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, kRComputeType)
                  .empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
}

TEST(CublasGemmBatchedFamily, StridedExFp64Forwards) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  // type=64F 不在 runner 的支持集（ElemSize=0 会 skip）→ 直接调产物：
  // 官方对「R_64F + COMPUTE_32F」回 INVALID_VALUE（类型组合校验在 CPU 侧、
  // 读缓冲之前 → 小缓冲安全）。我方 ③ 类型检查拒绝 + 转发 → rc 一致。
  cublasHandle_t handle = nullptr;
  if (OfficialCreate()(&handle) != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
    SKIP_TEST("cublasCreate_v2 失败");
  }
  const DriverApi& api = GetDriver();
  // 缓冲按 fp64 尺寸给足（m*k / k*n / m*n = 16 元素 × 8 字节 = 128；给 256
  // 余量 —— 即使官方真去读也不越界）。
  CUdeviceptr d_a = 0, d_b = 0, d_c = 0;
  if (api.mem_alloc_v2(&d_a, 256) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&d_b, 256) != CUDA_SUCCESS ||
      api.mem_alloc_v2(&d_c, 256) != CUDA_SUCCESS) {
    if (d_a) api.mem_free_v2(d_a);
    if (d_b) api.mem_free_v2(d_b);
    if (d_c) api.mem_free_v2(d_c);
    OfficialDestroy()(handle);
    SKIP_TEST("设备缓冲分配失败");
  }
  const float falpha = 1.0f, fbeta = 0.0f;
  const Snapshot before = TakeSnapshot(h);
  const cublasStatus_t product_rc = ProductGemmStridedEx()(
      handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &falpha,
      reinterpret_cast<const void*>(d_a), CUDA_R_64F, 4, 16,
      reinterpret_cast<const void*>(d_b), CUDA_R_64F, 4, 16, &fbeta,
      reinterpret_cast<void*>(d_c), CUDA_R_64F, 4, 16, 1,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  const Snapshot after = TakeSnapshot(h);
  EXPECT_EQ(after.reject[kRType] - before.reject[kRType],
            1ULL);
  EXPECT_TRUE(DiffRejectsExcept(before, after, kRType).empty());
  EXPECT_EQ(after.local - before.local, 0ULL);
  EXPECT_NE(static_cast<int>(product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));  // 官方回错误（不崩）
  api.mem_free_v2(d_a);
  api.mem_free_v2(d_b);
  api.mem_free_v2(d_c);
  OfficialDestroy()(handle);
}

// ⚠ **BatchedExNullAlphaForwards 已删除**（SA-0105 实测，§9.2.1 第 3 条）：
//   官方 cublasGemmBatchedEx 对 alpha=NULL **段错误**（2026-12-08 实测：
//   单测进程 core dumped —— 官方对 batched 变体的 NULL alpha 没有 CPU 侧
//   校验）。官方会崩的路径不进共享测试进程 → 本家族的 null_pointer 准入
//   路径（alpha/beta/数组任一为空 → 计数 + 转发）改由**代码评审**覆盖
//   （实现里 ② 空指针检查在任何解引用之前 —— cublas_gemm_batched_family.cc
//   的 RunBatchedExImpl/RunHgemmBatchedImpl/RunGroupedBatchedExImpl）。
//   对照：SA-0097 实测**单矩阵** cublasGemmEx 的 NULL A → INVALID_VALUE
//   安全 —— 官方不同变体的校验面不一致，这是官方行为，不是我们的缺陷。

TEST(CublasGemmBatchedFamily, BatchedExNullHandleForwards) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  BatchedExCase c;
  c.null_handle = true;  // NULL handle → 转发（官方回 NOT_INITIALIZED，实测安全）
  const CaseResult r = RunBatchedExCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[kRNullHandle] -
                r.before.reject[kRNullHandle],
            1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, kRNullHandle)
                  .empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
  EXPECT_NE(static_cast<int>(r.product_rc),
            static_cast<int>(CUBLAS_STATUS_SUCCESS));
}

TEST(CublasGemmBatchedFamily, StridedExDevicePointerModeForwards) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  StridedExCase c;
  c.device_pointer_mode = true;  // pointer mode=DEVICE → 不能解引用 alpha/beta
  const CaseResult r = RunStridedExCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[kRPointerMode] -
                r.before.reject[kRPointerMode],
            1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, kRPointerMode)
                  .empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
  EXPECT_EQ(r.after.half - r.before.half, 0ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc), static_cast<int>(r.official_rc));
}

TEST(CublasGemmBatchedFamily, StridedExInvalidLdaForwards) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  StridedExCase c;
  // transa=T 需 lda≥k=16；给 lda=15（过小）→ 我方拒 + 官方回 INVALID_VALUE
  // （SA-0097 实测安全不崩）。
  c.lda_override = c.k - 1;
  const CaseResult r = RunStridedExCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[kRLeadingDim] -
                r.before.reject[kRLeadingDim],
            1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, kRLeadingDim)
                  .empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc), static_cast<int>(r.official_rc));
}

TEST(CublasGemmBatchedFamily, GroupedZeroGroupSizeForwards) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GroupedCase c;
  c.zero_group_size_index = 0;  // group_size[0]=0 → 转发（group_shape）
  const CaseResult r = RunGroupedCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[kRFamGroupShape] -
                r.before.reject[kRFamGroupShape],
            1ULL);
  EXPECT_TRUE(
      DiffRejectsExcept(r.before, r.after, kRFamGroupShape)
          .empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
  EXPECT_EQ(r.after.half - r.before.half, 0ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc), static_cast<int>(r.official_rc));
}

TEST(CublasGemmBatchedFamily, GroupedAlphaTwoForwards) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  GroupedCase c;
  c.alpha1 = 2.0f;  // 第二组 alpha=2 → 转发（alpha_beta）
  const CaseResult r = RunGroupedCase(h, c);
  if (!r.ready) SKIP_TEST(r.skip_reason);
  EXPECT_EQ(r.after.reject[kRAlphaBeta] -
                r.before.reject[kRAlphaBeta],
            1ULL);
  EXPECT_TRUE(DiffRejectsExcept(r.before, r.after, kRAlphaBeta)
                  .empty());
  EXPECT_EQ(r.after.local - r.before.local, 0ULL);
  EXPECT_EQ(static_cast<int>(r.product_rc), static_cast<int>(r.official_rc));
}

// ════════════════════════════════════════════════════════════════════════════
// 29. 计数 reset 行为（共享 stats：家族与 GemmEx 同一套计数器）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasGemmBatchedFamily, ResetStatsZeroesAllCounters) {
  Hooks h;
  std::string err;
  if (!GpuPrerequisites(&h, &err)) SKIP_TEST(err);
  ResetStatsFn reset = ProductHandle() == nullptr
                            ? nullptr
                            : reinterpret_cast<ResetStatsFn>(
                                  dlsym(ProductHandle(),
                                        "opencuda_cublas_gemmex_admit_reset_stats"));
  if (reset == nullptr) SKIP_TEST("产物里没有 reset_stats 钩子");
  // 先制造计数（跑一个 local 用例 + 一个 forward 用例）。
  HgemmSingleCase lc;
  RunHgemmSingleCase(h, lc);
  HgemmSingleCase fc;
  fc.alpha_bits = kHalfTwoBits;
  RunHgemmSingleCase(h, fc);
  const Snapshot mid = TakeSnapshot(h);
  bool any_nonzero = (mid.local != 0);
  for (int r = 0; r < kReasonCount; ++r) any_nonzero = any_nonzero || (mid.reject[r] != 0);
  reset();
  const Snapshot after = TakeSnapshot(h);
  EXPECT_EQ(after.local, 0ULL);
  for (int r = 0; r < kReasonCount; ++r) {
    EXPECT_EQ(after.reject[r], 0ULL);
  }
  EXPECT_TRUE(any_nonzero);
}

// ════════════════════════════════════════════════════════════════════════════
// 30. 枚举契约（SA-0105 追加 4 个原因后钉 17；前 13 个数值/名字不变）
// ════════════════════════════════════════════════════════════════════════════

TEST(CublasGemmBatchedFamily, FamilyReasonEnumLayoutIsStable) {
  EXPECT_EQ(opencuda::cublas::kGemmFamRejectBatchCount, 13);
  EXPECT_EQ(opencuda::cublas::kGemmFamRejectStride, 14);
  EXPECT_EQ(opencuda::cublas::kGemmFamRejectDeviceArray, 15);
  EXPECT_EQ(opencuda::cublas::kGemmFamRejectGroupShape, 16);
  EXPECT_EQ(kReasonCount, 17);
  EXPECT_STR_EQ(opencuda::cublas::GemmExRejectReasonName(13), "batch_count");
  EXPECT_STR_EQ(opencuda::cublas::GemmExRejectReasonName(14), "stride");
  EXPECT_STR_EQ(opencuda::cublas::GemmExRejectReasonName(15), "device_array");
  EXPECT_STR_EQ(opencuda::cublas::GemmExRejectReasonName(16), "group_shape");
  // 前 13 个（SA-0097 的）一字未动。
  EXPECT_STR_EQ(opencuda::cublas::GemmExRejectReasonName(0), "null_handle");
  EXPECT_STR_EQ(opencuda::cublas::GemmExRejectReasonName(12),
                "launch_no_context");
}