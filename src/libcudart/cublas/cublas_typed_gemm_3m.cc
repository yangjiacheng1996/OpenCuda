// OpenCuda · cuBLAS · **3m（Karatsuba）本地化编排**（SA-0116 · EP→real 质量批）
//
// 任务：T-cublas-gemm3m-localization · SA-0116
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   10 个 3m 符号（Cgemm3m{,_64,Batched{,_64},StridedBatched{,_64},Ex{,_64}} +
//   Zgemm3m{,_64}）的**本地路径编排**：准入（复用 AdmitTypedGemmCore）→ 9 块
//   临时设备缓冲（stream-ordered，见 kernels/gemm_3m_launcher）→ split ×2 →
//   实数 GEMM ×3（复用 LaunchTypedGemm 的 Kind 派发 → LaunchGemmFp32/Fp64）→
//   combine ×1 → free ×9。Karatsuba 数学（SA-0115 probe_3m_karat 钉死 +
//   SA-0116 probe_3m_shape 多形状/trans/dtype 复核）：
//
//     M1 = Ar·Br,  M2 = Ai·Bi,  M3 = (Ar+Ai)·(Br+Bi)
//     P_re = M1 − M2,  P_im = M3 − M1 − M2
//     D = alpha·(P_re + i·P_im) + beta·C
//
//   transpose 与拆部可交换 → split 只拆存储布局，trans 标志交给实数 GEMM 内核
//   携带（数学等价性见 gemm_3m_kernel.cu 文件头）。
//
// ── ⚠ 符号级接线（wiring）状态 —— 本批的关键边界 ─────────────────────────────
//
//   这 10 个符号的**强定义**目前在 cublas_typed_gemm_c.cc / _z.cc（SA-0115 落盘
//   = 既有文件，本任务书红线 B「既有实现文件零改动」）。本文件**不**重复定义
//   它们（同产物两个强定义 = 链接错误），只提供：
//     * 内部编排函数 RunCgemm3m* / RunZgemm3m*（命名空间 opencuda::cublas::
//       typedgemm3m；非导出）—— 接线后符号体调用它们；
//     * 对外测试钩子 opencuda_cublas_typedgemm_3m_*（导出；carriers 的
//       hook_patterns=["opencuda_cublas_*"] 覆盖）—— 接线前单测经钩子验证
//       本地路径的数值/路由/缓冲失败/准入。
//   接线 diff（c.cc / _z.cc 的 10 个 EP 体 → 调本文件编排函数）已备妥于
//   docs/reports/surface/SA-0116.md §7，**待 PM 裁决后应用**（红线 B 变更需
//   PM/人类确认 —— 不猜、不伪 T）。
//
// ── 缓冲管理（红线 F —— SA-0115 标记的核心风险，SA-0116 探针钉死后定稿）──────
//
//   * 9 块临时缓冲全部 cuMemAllocAsync / cuMemFreeAsync，**全部在同一条 cublas
//     stream 上** → 定序由 stream 保证（无主机同步停顿；探针实测纯 enqueue
//     7.7µs/轮 vs 同步路径 560µs）；NULL/legacy 流可用（探针 B1–B5）；
//   * 任一 alloc 失败 / 尺寸溢出 → 释放已分配的（同 stream）→ kGemm3mBufFail →
//     **转发放行**（此时一个内核都没启动，转发安全）+ 3m_buf_fail 计数 —— 绝不崩；
//   * 部分启动后失败（批量族第 i>0 条）→ **绝不转发**（已启动条目的 C 已被
//     本地写 —— 转发会让官方用「已更新的 C」重算 = 双重写入）→ 计数 + 错误返回。
//
// ── 口径（任务书红线 A）：3m = 容差 rtol=1e-2 ─────────────────────────────────
//
//   探针实测（probe_3m_shape，4 形状 × 4 trans × 双 dtype）：官方 3m = 标准
//   Karatsuba；fp32 max|karat−3m| ≤1.22e-4（绝对）、fp64 ≤4.26e-13。单测容差：
//   C 族 rtol=1e-2/atol=1e-3（≥8× 裕量）；Z 族 rtol=1e-10/atol=1e-11（≥23×）。
//   跨运行自洽保留（同内核同输入 → 逐位）。
//
// ── alpha/beta 是复数（SA-0115 §5.3 在案）────────────────────────────────────
//
//   Cgemm3m*/Zgemm3m* 的 alpha/beta 都是 const cuComplex* / const
//   cuDoubleComplex*（HOST pointer mode 已由准入确认 → 解引用安全）。
//
// ── 注释风格（SA-0097/0105/0113/0115 同款纪律）───────────────────────────────
//
//   本文件在 src/libcudart/** → gen_forwarders.py 扫描面。只用 // 行注释；
//   注释里不写任何官方符号的完整定义形态；本文件不定义任何官方符号。

#include <cublas_api.h>
#include <cuda.h>
#include <cuComplex.h>

#include <cstdint>
#include <vector>

#include "forward/forward_dispatch.h"
#include "kernels/gemm_3m_launcher.h"
#include "libcudart/cublas/cublas_typed_gemm_3m.h"
#include "libcudart/cublas/cublas_typed_gemm_common.h"

namespace opencuda {
namespace cublas {
namespace typedgemm3m {

using opencuda::cublas::typedgemm::AdmitTypedGemmCore;
using opencuda::cublas::typedgemm::CheckBatchCount;
using opencuda::cublas::typedgemm::CheckStrides;
using opencuda::cublas::typedgemm::ComputeBatchOffsetBytes;
using opencuda::cublas::typedgemm::ElemSizeOfKind;
using opencuda::cublas::typedgemm::FinishLocalLaunch;
using opencuda::cublas::typedgemm::Kind;
using opencuda::cublas::typedgemm::LaunchTypedGemm;
using opencuda::cublas::typedgemm::MapDriverErrorToCublasStatus;
using opencuda::cublas::typedgemm::ReadDevicePtrArray;
using opencuda::cublas::typedgemm::TypedGemmDesc;
using opencuda::cublas::NoteTypedGemmLocal;
using opencuda::cublas::NoteTypedGemmReject;
using opencuda::cublas::kTypedGemmFamC3m;
using opencuda::cublas::kTypedGemmFamZ3m;
using opencuda::cublas::typedgemm::kRDeviceArray;
using opencuda::cublas::typedgemm::kRDriverLaunch;
using opencuda::cublas::typedgemm::kRType;

// SA-0116 追加的拒绝原因（stats 头 append-only）：3m 临时缓冲分配失败。
constexpr int kR3mBufFail = opencuda::cublas::kTypedGemmReject3mBufFail;

// ── 缓冲尺寸（溢出检查）───────────────────────────────────────────────────────

// elems = rows*cols；bytes = elems*elem_size。任一溢出 → false（→ 缓冲失败
// 出口 → 转发；维度准入已保证 ≤ INT32_MAX，但乘积可达 ~2^62 → 必须显式查）。
bool ComputeElementwiseBytes(int64_t rows, int64_t cols, size_t elem_size,
                             size_t* out) {
  if (rows <= 0 || cols <= 0) {
    return false;
  }
  if (rows > INT64_MAX / cols) {
    return false;
  }
  const int64_t elems = rows * cols;
  if (static_cast<uint64_t>(elems) > UINT64_MAX / elem_size) {
    return false;
  }
  *out = static_cast<size_t>(elems) * elem_size;
  return true;
}

// 9 块缓冲的尺寸表（ar, ai, u, br, bi, v, m1, m2, m3）。elem_real = 4（C 族）
// / 8（Z 族）。rows_a/cols_a = A 的存储维度（trans 决定）；m1/m2/m3 = m×n。
bool FillScratchSizes(int64_t m, int64_t n, int64_t k, bool trans_a, bool trans_b,
                      size_t elem_real, size_t* sizes) {
  const int64_t rows_a = trans_a ? k : m;
  const int64_t cols_a = trans_a ? m : k;
  const int64_t rows_b = trans_b ? n : k;
  const int64_t cols_b = trans_b ? k : n;
  return ComputeElementwiseBytes(rows_a, cols_a, elem_real, &sizes[0]) &&
         ComputeElementwiseBytes(rows_a, cols_a, elem_real, &sizes[1]) &&
         ComputeElementwiseBytes(rows_a, cols_a, elem_real, &sizes[2]) &&
         ComputeElementwiseBytes(rows_b, cols_b, elem_real, &sizes[3]) &&
         ComputeElementwiseBytes(rows_b, cols_b, elem_real, &sizes[4]) &&
         ComputeElementwiseBytes(rows_b, cols_b, elem_real, &sizes[5]) &&
         ComputeElementwiseBytes(m, n, elem_real, &sizes[6]) &&
         ComputeElementwiseBytes(m, n, elem_real, &sizes[7]) &&
         ComputeElementwiseBytes(m, n, elem_real, &sizes[8]);
}

// ── 单次 3m GEMM 的完整本地序列（准入已由调用方完成）──────────────────────────
//
// alpha/beta 是**主机指针**（准入已确认 pointer mode == HOST → 解引用安全）。
// C 与 D 同指针（in-place；beta=0 → 不读 C —— 与 4m/实数内核同约定）。
// 返回：0 = 成功；kGemmNoContext = 无上下文（转发放行）；kGemm3mBufFail =
//   缓冲失败（已清理；转发放行）；其他 = CUresult（驱动错误；绝不转发）。
// kIsZ 是模板参数 → if constexpr 在编译期丢弃另一 dtype 的分支（两套
// Problem 结构的指针类型不同，运行时 if 会让两个分支都被实例化）。
template <typename Scalar, typename Real, bool kIsZ>
int RunGemm3mOnceImpl(const Scalar* alpha, const void* A, int lda, const void* B,
                      int ldb, const Scalar* beta, void* C, int ldc, int m, int n,
                      int k, bool trans_a, bool trans_b, void* stream, Kind kind) {
  const int64_t rows_a = trans_a ? k : m;
  const int64_t cols_a = trans_a ? m : k;
  const int64_t rows_b = trans_b ? n : k;
  const int64_t cols_b = trans_b ? k : n;

  const size_t elem_real = sizeof(Real);
  size_t sizes[opencuda::kernels::Gemm3mScratchSet::kCount];
  if (!FillScratchSizes(m, n, k, trans_a, trans_b, elem_real, sizes)) {
    return opencuda::kernels::kGemm3mBufFail;  // 尺寸溢出 → 转发。
  }

  opencuda::kernels::Gemm3mScratchSet scratch;
  const int alloc_rc = scratch.Allocate(sizes, stream);
  if (alloc_rc != 0) {
    return alloc_rc;  // kGemmNoContext / kGemm3mBufFail（内部已清理）。
  }

  Real* const ar = reinterpret_cast<Real*>(scratch.ptr[0]);
  Real* const ai = reinterpret_cast<Real*>(scratch.ptr[1]);
  Real* const u = reinterpret_cast<Real*>(scratch.ptr[2]);
  Real* const br = reinterpret_cast<Real*>(scratch.ptr[3]);
  Real* const bi = reinterpret_cast<Real*>(scratch.ptr[4]);
  Real* const v = reinterpret_cast<Real*>(scratch.ptr[5]);
  Real* const m1 = reinterpret_cast<Real*>(scratch.ptr[6]);
  Real* const m2 = reinterpret_cast<Real*>(scratch.ptr[7]);
  Real* const m3 = reinterpret_cast<Real*>(scratch.ptr[8]);

  const Scalar alpha_val = *alpha;
  const Scalar beta_val = *beta;
  const bool alpha_nonzero =
      (alpha_val.x != 0) || (alpha_val.y != 0);  // BLAS「alpha=0 不读 A/B」约定。

  int rc = 0;
  if (alpha_nonzero) {
    // ── split ×2：拆部 + 求和（存储布局 → 紧凑布局）──────────────────────────
    if constexpr (kIsZ) {
      opencuda::kernels::Gemm3mSplitZ64Problem sp;
      sp.a = A;
      sp.ar = ar;
      sp.ai = ai;
      sp.u = u;
      sp.rows = static_cast<int>(rows_a);
      sp.cols = static_cast<int>(cols_a);
      sp.lda_in = lda;
      sp.stream = stream;
      rc = opencuda::kernels::LaunchGemm3mSplitZ64(sp);
      if (rc == 0) {
        sp.a = B;
        sp.ar = br;
        sp.ai = bi;
        sp.u = v;
        sp.rows = static_cast<int>(rows_b);
        sp.cols = static_cast<int>(cols_b);
        sp.lda_in = ldb;
        rc = opencuda::kernels::LaunchGemm3mSplitZ64(sp);
      }
    } else {
      opencuda::kernels::Gemm3mSplitC32Problem sp;
      sp.a = A;
      sp.ar = ar;
      sp.ai = ai;
      sp.u = u;
      sp.rows = static_cast<int>(rows_a);
      sp.cols = static_cast<int>(cols_a);
      sp.lda_in = lda;
      sp.stream = stream;
      rc = opencuda::kernels::LaunchGemm3mSplitC32(sp);
      if (rc == 0) {
        sp.a = B;
        sp.ar = br;
        sp.ai = bi;
        sp.u = v;
        sp.rows = static_cast<int>(rows_b);
        sp.cols = static_cast<int>(cols_b);
        sp.lda_in = ldb;
        rc = opencuda::kernels::LaunchGemm3mSplitC32(sp);
      }
    }

    // ── 实数 GEMM ×3：M1 = Ar·Br, M2 = Ai·Bi, M3 = U·V（紧凑 ld + trans 标志）──
    static const float kOneF = 1.0f;
    static const float kZeroF = 0.0f;
    static const double kOneD = 1.0;
    static const double kZeroD = 0.0;
    const void* real_alpha =
        kIsZ ? static_cast<const void*>(&kOneD) : static_cast<const void*>(&kOneF);
    const void* real_beta =
        kIsZ ? static_cast<const void*>(&kZeroD) : static_cast<const void*>(&kZeroF);
    struct RealLaunch {
      const void* a;
      const void* b;
      void* c;
    };
    const RealLaunch gemms[3] = {{ar, br, m1}, {ai, bi, m2}, {u, v, m3}};
    for (int g = 0; g < 3 && rc == 0; ++g) {
      TypedGemmDesc desc;
      desc.a = gemms[g].a;
      desc.b = gemms[g].b;
      desc.c = gemms[g].c;  // LaunchTypedGemm：p.d = p.c（in-place；beta=0 不读）。
      desc.m = m;
      desc.n = n;
      desc.k = k;
      desc.lda = static_cast<int>(rows_a);  // 紧凑列主序（ld = 存储行数）。
      desc.ldb = static_cast<int>(rows_b);
      desc.ldc = m;  // M 缓冲 m×n 紧凑。
      desc.trans_a = trans_a;
      desc.trans_b = trans_b;
      desc.alpha = real_alpha;
      desc.beta = real_beta;
      desc.stream = stream;
      rc = LaunchTypedGemm(kind, desc);
    }
  }

  // ── combine ×1：P_re/P_im 重组 + 复数标量乘写回（in-place）──────────────────
  if (rc == 0) {
    if constexpr (kIsZ) {
      opencuda::kernels::Gemm3mCombineZ64Problem cp;
      cp.m1 = m1;
      cp.m2 = m2;
      cp.m3 = m3;
      cp.c = static_cast<const cuDoubleComplex*>(C);
      cp.d = static_cast<cuDoubleComplex*>(C);
      cp.m = m;
      cp.n = n;
      cp.ldc = ldc;
      cp.alpha = alpha_val;
      cp.beta = beta_val;
      cp.stream = stream;
      rc = opencuda::kernels::LaunchGemm3mCombineZ64(cp);
    } else {
      opencuda::kernels::Gemm3mCombineC32Problem cp;
      cp.m1 = m1;
      cp.m2 = m2;
      cp.m3 = m3;
      cp.c = static_cast<const cuComplex*>(C);
      cp.d = static_cast<cuComplex*>(C);
      cp.m = m;
      cp.n = n;
      cp.ldc = ldc;
      cp.alpha = alpha_val;
      cp.beta = beta_val;
      cp.stream = stream;
      rc = opencuda::kernels::LaunchGemm3mCombineC32(cp);
    }
  }

  // ── free ×9（stream-ordered：combine/失败点之后入队 → 驱动定序回收）─────────
  scratch.FreeAll(stream);
  return rc;
}

int RunCgemm3mOnce(const cuComplex* alpha, const void* A, int lda, const void* B,
                   int ldb, const cuComplex* beta, void* C, int ldc, int m, int n,
                   int k, bool trans_a, bool trans_b, void* stream) {
  return RunGemm3mOnceImpl<cuComplex, float, false>(
      alpha, A, lda, B, ldb, beta, C, ldc, m, n, k, trans_a, trans_b, stream,
      Kind::kFp32);
}

int RunZgemm3mOnce(const cuDoubleComplex* alpha, const void* A, int lda,
                   const void* B, int ldb, const cuDoubleComplex* beta, void* C,
                   int ldc, int m, int n, int k, bool trans_a, bool trans_b,
                   void* stream) {
  return RunGemm3mOnceImpl<cuDoubleComplex, double, true>(
      alpha, A, lda, B, ldb, beta, C, ldc, m, n, k, trans_a, trans_b, stream,
      Kind::kFp64);
}

// ── 单次调用的收尾分派（stats 语义见文件头「缓冲管理」）────────────────────────
//   rc == 0            → local 计数 + SUCCESS + done=true；
//   kGemmNoContext     → launch_no_context 计数 + done=false（转发放行）；
//   kGemm3mBufFail     → 3m_buf_fail 计数 + done=false（转发放行；未启动）；
//   其他（驱动错误）   → local 计数 + driver_launch 计数 + 错误 + done=true
//                        （可能已部分入队 → 绝不转发）。
void Finish3mOnce(int rc, int family, const char* symbol_name, bool* done,
                  cublasStatus_t* status) {
  if (rc == opencuda::kernels::kGemmNoContext) {
    FinishLocalLaunch(rc, symbol_name, done, status);
    return;
  }
  if (rc == opencuda::kernels::kGemm3mBufFail) {
    NoteTypedGemmReject(kR3mBufFail);
    *done = false;
    return;
  }
  NoteTypedGemmLocal(family);
  FinishLocalLaunch(rc, symbol_name, done, status);
}

// ════════════════════════════════════════════════════════════════════════════
// 符号级编排（V2 单次 / Batched / Strided / Ex；32 与 64 共用 —— 维度已是
// int64，准入的 CheckDimRange 之后安全转 int）。接线后：c.cc / _z.cc 的符号体
// 调用这些函数（见报告 §7 的 diff）。
// ════════════════════════════════════════════════════════════════════════════

// C 族 V2 单次（cublasCgemm3m / cublasCgemm3m_64）。
void RunCgemm3mV2(cublasHandle_t handle, cublasOperation_t transa,
                  cublasOperation_t transb, int64_t m, int64_t n, int64_t k,
                  const cuComplex* alpha, const cuComplex* A, int64_t lda,
                  const cuComplex* B, int64_t ldb, const cuComplex* beta,
                  cuComplex* C, int64_t ldc, const char* symbol_name, bool* done,
                  cublasStatus_t* status) {
  *done = false;
  CUstream stream = nullptr;
  if (!AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb,
                          beta, C, ldc, &stream)) {
    return;  // 准入拒绝（reason 已在 core 内计数）→ 调用方转发。
  }
  const int rc = RunCgemm3mOnce(alpha, A, static_cast<int>(lda), B,
                                static_cast<int>(ldb), beta, C,
                                static_cast<int>(ldc), static_cast<int>(m),
                                static_cast<int>(n), static_cast<int>(k),
                                transa == CUBLAS_OP_T, transb == CUBLAS_OP_T,
                                stream);
  Finish3mOnce(rc, kTypedGemmFamC3m, symbol_name, done, status);
}

// Z 族 V2 单次（cublasZgemm3m / cublasZgemm3m_64）。
void RunZgemm3mV2(cublasHandle_t handle, cublasOperation_t transa,
                  cublasOperation_t transb, int64_t m, int64_t n, int64_t k,
                  const cuDoubleComplex* alpha, const cuDoubleComplex* A,
                  int64_t lda, const cuDoubleComplex* B, int64_t ldb,
                  const cuDoubleComplex* beta, cuDoubleComplex* C, int64_t ldc,
                  const char* symbol_name, bool* done, cublasStatus_t* status) {
  *done = false;
  CUstream stream = nullptr;
  if (!AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb,
                          beta, C, ldc, &stream)) {
    return;
  }
  const int rc = RunZgemm3mOnce(alpha, A, static_cast<int>(lda), B,
                                static_cast<int>(ldb), beta, C,
                                static_cast<int>(ldc), static_cast<int>(m),
                                static_cast<int>(n), static_cast<int>(k),
                                transa == CUBLAS_OP_T, transb == CUBLAS_OP_T,
                                stream);
  Finish3mOnce(rc, kTypedGemmFamZ3m, symbol_name, done, status);
}

// C 族 Batched（cublasCgemm3mBatched / _64；Aarray/Barray/Carray 是设备指针
// 数组 —— 读回主机后逐条编排；SA-0105/0115 同款）。
void RunCgemm3mBatchedImpl(cublasHandle_t handle, cublasOperation_t transa,
                           cublasOperation_t transb, int64_t m, int64_t n,
                           int64_t k, const cuComplex* alpha, const void* Aarray,
                           int64_t lda, const void* Barray, int64_t ldb,
                           const cuComplex* beta, const void* Carray, int64_t ldc,
                           int64_t batch_count, const char* symbol_name,
                           bool* done, cublasStatus_t* status) {
  *done = false;
  CUstream stream = nullptr;
  if (!AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, Aarray, lda,
                          Barray, ldb, beta, Carray, ldc, &stream)) {
    return;
  }
  if (!CheckBatchCount(batch_count)) {
    return;
  }
  // 尺寸预检（全部条目同 m/n/k → 一次判定）：溢出 → 3m_buf_fail + 转发
  // （一个都没启动）。
  size_t sizes[opencuda::kernels::Gemm3mScratchSet::kCount];
  if (!FillScratchSizes(m, n, k, transa == CUBLAS_OP_T, transb == CUBLAS_OP_T,
                        sizeof(float), sizes)) {
    NoteTypedGemmReject(kR3mBufFail);
    return;
  }
  std::vector<void*> a_entries;
  std::vector<void*> b_entries;
  std::vector<void*> c_entries;
  if (!ReadDevicePtrArray(Aarray, batch_count, &a_entries, stream) ||
      !ReadDevicePtrArray(Barray, batch_count, &b_entries, stream) ||
      !ReadDevicePtrArray(Carray, batch_count, &c_entries, stream)) {
    NoteTypedGemmReject(kRDeviceArray);
    return;
  }
  const bool trans_a = (transa == CUBLAS_OP_T);
  const bool trans_b = (transb == CUBLAS_OP_T);
  bool launched_any = false;
  for (int64_t i = 0; i < batch_count; ++i) {
    const int rc = RunCgemm3mOnce(alpha, a_entries[i], static_cast<int>(lda),
                                  b_entries[i], static_cast<int>(ldb), beta,
                                  c_entries[i], static_cast<int>(ldc),
                                  static_cast<int>(m), static_cast<int>(n),
                                  static_cast<int>(k), trans_a, trans_b, stream);
    if (rc == 0) {
      if (!launched_any) {
        NoteTypedGemmLocal(kTypedGemmFamC3m);
      }
      launched_any = true;
      continue;
    }
    if (!launched_any && rc == opencuda::kernels::kGemmNoContext) {
      FinishLocalLaunch(rc, symbol_name, done, status);  // done=false → 转发。
      return;
    }
    if (!launched_any && rc == opencuda::kernels::kGemm3mBufFail) {
      NoteTypedGemmReject(kR3mBufFail);
      *done = false;  // 未启动 → 转发放行。
      return;
    }
    // 驱动错误，或已有条目启动后失败 → 绝不转发（已启动条目的 C 已被本地写）。
    if (!launched_any) {
      NoteTypedGemmLocal(kTypedGemmFamC3m);
    }
    NoteTypedGemmReject(rc == opencuda::kernels::kGemm3mBufFail ? kR3mBufFail
                                                                : kRDriverLaunch);
    opencuda::forward::RecordCall("cublas", symbol_name, /*forwarded=*/false);
    *status = rc == opencuda::kernels::kGemm3mBufFail
                  ? CUBLAS_STATUS_EXECUTION_FAILED
                  : MapDriverErrorToCublasStatus(rc);
    *done = true;
    return;
  }
  FinishLocalLaunch(0, symbol_name, done, status);
}

// C 族 StridedBatched（cublasCgemm3mStridedBatched / _64；逐批偏移后编排）。
void RunCgemm3mStridedImpl(cublasHandle_t handle, cublasOperation_t transa,
                           cublasOperation_t transb, int64_t m, int64_t n,
                           int64_t k, const cuComplex* alpha, const cuComplex* A,
                           int64_t lda, long long stride_a, const cuComplex* B,
                           int64_t ldb, long long stride_b, const cuComplex* beta,
                           cuComplex* C, int64_t ldc, long long stride_c,
                           int64_t batch_count, const char* symbol_name,
                           bool* done, cublasStatus_t* status) {
  *done = false;
  CUstream stream = nullptr;
  if (!AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb,
                          beta, C, ldc, &stream)) {
    return;
  }
  if (!CheckBatchCount(batch_count)) {
    return;
  }
  if (!CheckStrides(batch_count, stride_a, stride_b, stride_c,
                    ElemSizeOfKind(Kind::kCplx32))) {
    return;  // 负 stride / 溢出 → stride reason（沿 SA-0021/0105/0115 先例转发）。
  }
  size_t sizes[opencuda::kernels::Gemm3mScratchSet::kCount];
  if (!FillScratchSizes(m, n, k, transa == CUBLAS_OP_T, transb == CUBLAS_OP_T,
                        sizeof(float), sizes)) {
    NoteTypedGemmReject(kR3mBufFail);
    return;
  }
  const bool trans_a = (transa == CUBLAS_OP_T);
  const bool trans_b = (transb == CUBLAS_OP_T);
  const size_t es = ElemSizeOfKind(Kind::kCplx32);
  bool launched_any = false;
  for (int64_t i = 0; i < batch_count; ++i) {
    int64_t off_a = 0;
    int64_t off_b = 0;
    int64_t off_c = 0;
    ComputeBatchOffsetBytes(i, stride_a, es, &off_a);
    ComputeBatchOffsetBytes(i, stride_b, es, &off_b);
    ComputeBatchOffsetBytes(i, stride_c, es, &off_c);
    const int rc = RunCgemm3mOnce(alpha,
                                  reinterpret_cast<const char*>(A) + off_a,
                                  static_cast<int>(lda),
                                  reinterpret_cast<const char*>(B) + off_b,
                                  static_cast<int>(ldb), beta,
                                  reinterpret_cast<char*>(C) + off_c,
                                  static_cast<int>(ldc), static_cast<int>(m),
                                  static_cast<int>(n), static_cast<int>(k),
                                  trans_a, trans_b, stream);
    if (rc == 0) {
      if (!launched_any) {
        NoteTypedGemmLocal(kTypedGemmFamC3m);
      }
      launched_any = true;
      continue;
    }
    if (!launched_any && rc == opencuda::kernels::kGemmNoContext) {
      FinishLocalLaunch(rc, symbol_name, done, status);
      return;
    }
    if (!launched_any && rc == opencuda::kernels::kGemm3mBufFail) {
      NoteTypedGemmReject(kR3mBufFail);
      *done = false;
      return;
    }
    if (!launched_any) {
      NoteTypedGemmLocal(kTypedGemmFamC3m);
    }
    NoteTypedGemmReject(rc == opencuda::kernels::kGemm3mBufFail ? kR3mBufFail
                                                                : kRDriverLaunch);
    opencuda::forward::RecordCall("cublas", symbol_name, /*forwarded=*/false);
    *status = rc == opencuda::kernels::kGemm3mBufFail
                  ? CUBLAS_STATUS_EXECUTION_FAILED
                  : MapDriverErrorToCublasStatus(rc);
    *done = true;
    return;
  }
  FinishLocalLaunch(0, symbol_name, done, status);
}

// C 族 Ex（cublasCgemm3mEx / _64；准入 Atype==Btype==Ctype==C_32F ——
// SA-0115 坑#4：rc=0 ≠ 支持，只放已实证类型）。
void RunCgemm3mExImpl(cublasHandle_t handle, cublasOperation_t transa,
                      cublasOperation_t transb, int64_t m, int64_t n, int64_t k,
                      const cuComplex* alpha, const void* A, cudaDataType Atype,
                      int64_t lda, const void* B, cudaDataType Btype, int64_t ldb,
                      const cuComplex* beta, void* C, cudaDataType Ctype,
                      int64_t ldc, const char* symbol_name, bool* done,
                      cublasStatus_t* status) {
  *done = false;
  CUstream stream = nullptr;
  if (!AdmitTypedGemmCore(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb,
                          beta, C, ldc, &stream)) {
    return;
  }
  if (!(Atype == Btype && Btype == Ctype && Atype == CUDA_C_32F)) {
    NoteTypedGemmReject(kRType);
    return;
  }
  const int rc = RunCgemm3mOnce(alpha, A, static_cast<int>(lda), B,
                                static_cast<int>(ldb), beta, C,
                                static_cast<int>(ldc), static_cast<int>(m),
                                static_cast<int>(n), static_cast<int>(k),
                                transa == CUBLAS_OP_T, transb == CUBLAS_OP_T,
                                stream);
  Finish3mOnce(rc, kTypedGemmFamC3m, symbol_name, done, status);
}

}  // namespace typedgemm3m
}  // namespace cublas
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// 对外测试钩子（opencuda_cublas_typedgemm_3m_*；carriers hook_patterns 覆盖）。
//
// 语义：*done == true → 本地路径已接管（返回值 = 状态）；*done == false →
// 准入拒绝 / 无上下文 / 缓冲失败 → 调用方应转发（返回值无意义 = SUCCESS）。
// 接线（报告 §7）后这些钩子与符号体共享同一套编排函数 —— 钩子 = 接线前的
// 路由证明通道（转发层即探针）。
// ════════════════════════════════════════════════════════════════════════════

extern "C" cublasStatus_t opencuda_cublas_typedgemm_3m_cgemm(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const cuComplex* alpha, const cuComplex* A, int lda, const cuComplex* B, int ldb, const cuComplex* beta, cuComplex* C, int ldc, bool* done) {
  bool d = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::cublas::typedgemm3m::RunCgemm3mV2(
      handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
      "opencuda_cublas_typedgemm_3m_cgemm", &d, &status);
  if (done != nullptr) {
    *done = d;
  }
  return status;
}

extern "C" cublasStatus_t opencuda_cublas_typedgemm_3m_zgemm(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const cuDoubleComplex* alpha, const cuDoubleComplex* A, int lda, const cuDoubleComplex* B, int ldb, const cuDoubleComplex* beta, cuDoubleComplex* C, int ldc, bool* done) {
  bool d = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::cublas::typedgemm3m::RunZgemm3mV2(
      handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
      "opencuda_cublas_typedgemm_3m_zgemm", &d, &status);
  if (done != nullptr) {
    *done = d;
  }
  return status;
}

extern "C" cublasStatus_t opencuda_cublas_typedgemm_3m_cgemm_strided(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const cuComplex* alpha, const cuComplex* A, int lda, long long strideA, const cuComplex* B, int ldb, long long strideB, const cuComplex* beta, cuComplex* C, int ldc, long long strideC, int batchCount, bool* done) {
  bool d = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::cublas::typedgemm3m::RunCgemm3mStridedImpl(
      handle, transa, transb, m, n, k, alpha, A, lda, strideA, B, ldb, strideB,
      beta, C, ldc, strideC, batchCount, "opencuda_cublas_typedgemm_3m_cgemm_strided",
      &d, &status);
  if (done != nullptr) {
    *done = d;
  }
  return status;
}

extern "C" cublasStatus_t opencuda_cublas_typedgemm_3m_cgemm_ex(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const cuComplex* alpha, const void* A, cudaDataType Atype, int lda, const void* B, cudaDataType Btype, int ldb, const cuComplex* beta, void* C, cudaDataType Ctype, int ldc, bool* done) {
  bool d = false;
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  opencuda::cublas::typedgemm3m::RunCgemm3mExImpl(
      handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta,
      C, Ctype, ldc, "opencuda_cublas_typedgemm_3m_cgemm_ex", &d, &status);
  if (done != nullptr) {
    *done = d;
  }
  return status;
}

// 缓冲失败注入（单测的失败路径；槽位语义见 gemm_3m_launcher.h —— index < 0
// 关闭，生产恒关闭）。
extern "C" void opencuda_cublas_typedgemm_3m_inject_alloc_fail(int index) {
  opencuda::kernels::SetGemm3mAllocFailInject(index);
}

// 3m split / combine 内核启动计数（路由证明的「实际启动」维度）。
extern "C" unsigned long long opencuda_cublas_typedgemm_3m_split_launch_count(void) {
  return opencuda::kernels::Gemm3mSplitLaunchCount();
}
extern "C" unsigned long long opencuda_cublas_typedgemm_3m_combine_launch_count(void) {
  return opencuda::kernels::Gemm3mCombineLaunchCount();
}
