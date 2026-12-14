// OpenCuda · 自写内核 · syrk/syr2k/syrkx 对称 rank-k/rank-2k update
// （C := α·op(A)op(A)ᵀ / α(op(A)op(B)ᵀ+op(B)op(A)ᵀ) / α·op(A)op(B)ᵀ + βC；
// **只写 uplo 三角，另一三角不动**）
//
// 任务：T-cublas-v1-l3-syrksyr2k · SA-0129（阶段 3 批 5：36 符号 W→T）
//
// ── 语义（全部 SA-0129 探针钉死，2026-12-14，~/sa0129/probe/ + out/）──────────────
//
//   syrk(uplo, trans, n, k, alpha, A, lda, beta, C, ldc)：
//     C(uplo 三角) = α·Σ_l opA(i,l)·opA(j,l) + β 项；op(A) n×k：
//     trans=N → opA(i,l) = A(i,l)（A 存 lda×k）；trans=T → opA(i,l) = A(l,i)
//     （A 存 lda×n）。**trans=C ≡ trans=T（无共轭！）** —— tc 探针 bitwise_same=1
//     ×12（S/D/C/Z × syrk/syr2k/syrkx）+ sem 假设网格 conjT=0 fconj=0 全命中
//     （conjT=1 全不中）—— family 层把 C 归一为 T，内核只见 {N, T}。
//   syr2k：C = α·Σ_l [opA(i,l)·opB(j,l) + opB(i,l)·opA(j,l)] + β 项（**双项** ——
//     sem two=1 命中 10/10，two=0/-1 不中）。
//   syrkx：C = α·Σ_l opA(i,l)·opB(j,l) + β 项（**单项 AB** —— 文档 §2.7.9 +
//     sem two=1 命中 / two=-1(BA) 不中；结果一般不对称 —— 对称性由调用方保证
//     （文档「B 为 A 的缩放形时结果对称」），uplo 仍只写单三角）。
//
//   **三角写入（sem/tri/v1 探针 unchanged=100% ×3 op ×4 类型钉死）**：只写 uplo
//   三角（L：i≥j；U：i≤j）；**另一三角不读不写不动**（无镜像 —— 与 symm/hemm 的
//   「镜像读取」不同；BLAS 单三角语义）。
//
//   **alpha/beta 状态机（ab 探针 17 子案例 ×4 类型钉死 —— ⚠ 实数/复数不同！）**：
//     β 项存在 ⟺ β 非精确零 **且**（实数：β 非 NaN）。
//     - 实数（S/D）：β=NaN → **β 项 = 0（不读 C）**（a1_bnan_csent α=1∧β=NaN∧C=7
//       → 2 = α·prod；a0_bnan_csent → 0）；β=inf → 读（a0binf_csent → inf）；
//       β=0/-0.0 → 不读（a1b0_cnan → 有限 = α·prod）。
//     - 复数（C/Z）：β=NaN → **朴素 NaN 传播**（a1_bnan_csent → (NaN,NaN)；
//       a0_bnan_csent → (NaN,NaN)）—— 与实数不同（族间差异实证，禁外推）；
//       β=(0,0) → 不读。
//     - α==0∧β==0（精确零；复数 = 两分量皆零）→ **更新三角 := 0**（写零且不读 C ——
//       a0b0_cnan C=NaN → 0；a0b0_csent C=7 → 0；沿 symm/hemm 先例的写零分支 ——
//       有限 A 下与「自然 0·sum」不可区分，A=NaN 角点未探针，如实标注）。
//     - 其余朴素 IEEE：α=NaN → NaN·sum；β=inf∧读 C → inf·C（C 含 0 分量 → NaN，
//       a1_binf → NaN）。
//
//   **padding（pad 探针 12/12 字节级钉死）**：lda/ldb/ldc > 最小 → A/B/C padding
//   **不读不写**（内核只索引逻辑区 i<n / l<k —— 天然满足）。
//
//   **k=0（k0 探针钉死）**：官方计算 C := β 项（空和 = 0）—— 但 family 层准入
//   拒绝 k≤0 转发（忠实官方含其 no-op/βC 语义，零本地风险；observed=0）。
//   **n=0（deg 探针）**：官方 rc=0 no-op —— 同准入转发。
//
//   **混叠（alias 探针 20/20 钉死）**：C==A / C==B → 官方 rc=0 **静默损坏**
//   （relscale 0.24~2.1）→ family 层混叠转发（getri/trsm/symm-hemm 先例：忠实
//   官方含其 bug）—— 内核不处理混叠（准入已拒）。
//
// ── gemm 内核复用复核结论（任务书 §首 ⚠ 第 8 次纠正记录 —— SA-0129 复核 = 独立）──
//
//   PM 预判「gemm 内核族 = syrk/syr2k 复用候选」。**复核结论 = 独立实现**（三选一
//   授权中的「独立」），理由：
//   ① 语义不可表达：单三角写入（gemm 写全 C）/ uplo 概念 / op 分派（syrk 单操作数
//      A·Aᵀ / syrkx 单项 AB）在 gemm_kernel 的 transA/transB/flag 面**不可表达**
//      （只读复核 gemm_launcher.h GemmFlag）；
//   ② 复用路径必须「先构 op(A) 临时阵（转置/共轭）再调 gemm + 后处理单三角」→
//      新增临时缓冲 + 每次设备分配（新失败模式）—— 比直接内核更复杂更脆；
//   ③ 先例：symmhemm_kernel.cu（SA-0128）/ trsm_kernel.cu（SA-0126）同为「有自身
//      语义的矩阵运算族 → 专门内核」；
//   ④ 性能非目标（§3.3；observed=0 —— full_surface 实核）。
//   既有内核/启动器/实现文件零改动（gemm/trsm/symmhemm/lu_batched/trsv 族全部只读）。
//
// ── 并行与确定性（本文件的核心设计）────────────────────────────────────────────────
//
//   **一输出元素一线程 grid-stride**（thread t 处理元素 t, t+stride, ...；元素间
//   独立 —— C(i,j) 只被拥有它的线程读写 → 无竞态、无 scratch）。每元素固定序累加
//   （l = 0..k-1 顺序；syr2k 双项按「先 AB 后 BA」固定序）→ **跨运行逐位自洽**
//   （与线程调度无关）。
//   C in/out 安全：β 项存在时线程先读自己的 C(i,j) 后写 —— 单线程内无竞态。
//   累加：S/C = fp32（朴素顺序）；D/Z = fp64（复数 re/im 分量序固定 → 确定性）。
//   复杂度 O(n²·k) 单线程/元素 —— 性能非目标；observed=0。
//   n·n ≤ INT32_MAX 由 family 准入保证（C 跨度检查 (n-1)*ldc + n ≤ INT32_MAX 且
//   ldc ≥ n ⟹ n·n ≤ INT32_MAX）→ int 索引安全。
//
// ── 形参顺序 = 启动器 syrk_launcher.cc 的 kernel_params 顺序（逐字一致）────────────
//   extern "C" 必须（PTX 里是 C 名，cuModuleGetFunction 按 C 名找）。
//   注释风格：只用 // 行注释。
//   grid-stride：grid=min(ceil(n·n/256), 65535) block=256。

#include <cuComplex.h>  // cuComplex（=float2）/ cuDoubleComplex（=double2）

namespace opencuda {
namespace kernels {
namespace syrk_detail {

// ── 标量运算 traits（T = float / double / cuComplex / cuDoubleComplex）──────────
// 模式沿 symmhemm_kernel.cu / trsm_kernel.cu（独立 traits —— 不改既有内核件）。
// ⚠ 本族**无共轭**（trans=C ≡ T 钉死）—— 无 Conj trait（与 symmhemm 不同）。

template <typename T>
__device__ __forceinline__ T SkZero() {
  return static_cast<T>(0);
}
template <>
__device__ __forceinline__ cuComplex SkZero<cuComplex>() {
  cuComplex z;
  z.x = 0.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex SkZero<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 0.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T SkMul(T a, T b) {
  return static_cast<T>(a * b);
}
template <>
__device__ __forceinline__ cuComplex SkMul<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex SkMul<cuDoubleComplex>(cuDoubleComplex a,
                                                                  cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}

template <typename T>
__device__ __forceinline__ T SkAdd(T a, T b) {
  return static_cast<T>(a + b);
}
template <>
__device__ __forceinline__ cuComplex SkAdd<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex SkAdd<cuDoubleComplex>(cuDoubleComplex a,
                                                                  cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}

// 精确零判别（α0β0 写零分支 —— 复数 = 两分量皆零；-0.0 == 0 为真 IEEE 语义）。
template <typename T>
__device__ __forceinline__ bool SkIsZero(T v) {
  return v == static_cast<T>(0);
}
template <>
__device__ __forceinline__ bool SkIsZero<cuComplex>(cuComplex v) {
  return v.x == 0.0f && v.y == 0.0f;
}
template <>
__device__ __forceinline__ bool SkIsZero<cuDoubleComplex>(cuDoubleComplex v) {
  return v.x == 0.0 && v.y == 0.0;
}

// β 项存在判别（ab 探针钉死 —— ⚠ 实数/复数不同）：
//   实数：β ≠ 0（精确零含 -0.0）**且 β 非 NaN**（β=NaN → 项 = 0 不读 C ——
//   a1_bnan_csent/a0_bnan_csent 钉死）；
//   复数：β ≠ (0,0)（精确零 = 两分量皆零）；**NaN 分量 → 项存在（朴素传播）**
//   （a1_bnan_csent → (NaN,NaN) 钉死 —— 与实数不同，禁外推）。
template <typename T>
__device__ __forceinline__ bool SkBetaPresent(T beta) {
  return (beta != static_cast<T>(0)) && (beta == beta);  // 第二项剔 NaN
}
template <>
__device__ __forceinline__ bool SkBetaPresent<cuComplex>(cuComplex beta) {
  return !(beta.x == 0.0f && beta.y == 0.0f);  // NaN 分量 → 存在（朴素）
}
template <>
__device__ __forceinline__ bool SkBetaPresent<cuDoubleComplex>(cuDoubleComplex beta) {
  return !(beta.x == 0.0 && beta.y == 0.0);
}

// ── opA/opB 元素访问（trans 归一后只有 N/T —— 无共轭）──────────────────────────
//   trans=N（0）：op(i,l) = X(i + l*ld)（X 存 lda×k）；
//   trans=T（1）：op(i,l) = X(l + i*ld)（X 存 lda×n）。
//   列主序：X(r,c) 存 slot = r + c*ld。
template <typename T>
__device__ __forceinline__ T SkOp(const T* x, int ld, int trans, int i, int l) {
  if (trans == 0) {
    return x[(size_t)i + (size_t)l * ld];
  }
  return x[(size_t)l + (size_t)i * ld];
}

// ── 单输出元素（idx = 列主序 C 线性索引；i = idx%n，j = idx/n）───────────────────
// 只处理 uplo 三角（调用方已 gate）。固定序累加 → 跨运行逐位自洽。
// β 项存在 → 先读 C(i,j) 后写（同线程无竞态）；不存在 → 不读 C（官方同）。
template <typename T>
__device__ __forceinline__ void SkComputeOne(const T* a, const T* b, T* c, T alpha, T beta,
                                             int n, int k, int lda, int ldb, int ldc, int trans,
                                             int op, int idx) {
  const int i = idx % n;
  const int j = idx / n;
  T sum = SkZero<T>();
  if (op == 0) {
    // syrk：Σ_l opA(i,l)·opA(j,l)
    for (int l = 0; l < k; ++l) {
      sum = SkAdd<T>(sum, SkMul<T>(SkOp<T>(a, lda, trans, i, l), SkOp<T>(a, lda, trans, j, l)));
    }
  } else if (op == 1) {
    // syr2k：Σ_l [opA(i,l)·opB(j,l) + opB(i,l)·opA(j,l)]（先 AB 后 BA 固定序）
    for (int l = 0; l < k; ++l) {
      sum = SkAdd<T>(sum,
                     SkMul<T>(SkOp<T>(a, lda, trans, i, l), SkOp<T>(b, ldb, trans, j, l)));
      sum = SkAdd<T>(sum,
                     SkMul<T>(SkOp<T>(b, ldb, trans, i, l), SkOp<T>(a, lda, trans, j, l)));
    }
  } else {
    // syrkx：Σ_l opA(i,l)·opB(j,l)（单项 AB —— 文档 §2.7.9）
    for (int l = 0; l < k; ++l) {
      sum = SkAdd<T>(sum, SkMul<T>(SkOp<T>(a, lda, trans, i, l), SkOp<T>(b, ldb, trans, j, l)));
    }
  }
  T& dst = c[(size_t)i + (size_t)j * ldc];
  T acc = SkMul<T>(alpha, sum);
  if (SkBetaPresent<T>(beta)) {
    acc = SkAdd<T>(acc, SkMul<T>(beta, dst));  // 先读后写 —— 同线程无竞态
  }
  dst = acc;
}

}  // namespace syrk_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（4 个 = syrkupd_{f32,f64,c32,z64}；syrk/syr2k/syrkx 共用 ——
// op 运行时分派；Ex/3mEx (C_32F,C_32F) 本地路径走 c32）。形参顺序 = 启动器
// kernel_params（13 个，逐字一致）。
// ════════════════════════════════════════════════════════════════════════════

// 一输出元素一线程 grid-stride（n·n 元素；**只写 uplo 三角** —— 三角外 continue，
// 另一三角不读不写不动，探针钉死）。
// **α==0∧β==0（精确零；复数两分量皆零）→ 更新三角 := 0**（写零且不读 C ——
// 沿 symm/hemm 先例；有限 A 下与自然 0·sum 不可区分，A=NaN 角点未探针如实标注）。
// 其余：朴素计算；β 项存在 ⟺ β≠0 ∧（实数：非 NaN）—— SkBetaPresent。
#define SK_DEFINE_UPD(SUF, T)                                                            \
  extern "C" __global__ void syrkupd_##SUF(const T* a, const T* b, T* c, T alpha,         \
                                           T beta, int n, int k, int lda, int ldb,        \
                                           int ldc, int trans, int uplo, int op) {        \
    const int total = n * n;                                                              \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                                \
    const int stride = gridDim.x * blockDim.x;                                            \
    if (opencuda::kernels::syrk_detail::SkIsZero<T>(alpha) &&                             \
        opencuda::kernels::syrk_detail::SkIsZero<T>(beta)) {                              \
      for (int idx = tid; idx < total; idx += stride) {                                   \
        const int i = idx % n;                                                            \
        const int j = idx / n;                                                            \
        if ((uplo == 0) ? (i >= j) : (i <= j)) {                                          \
          c[(size_t)i + (size_t)j * ldc] =                                                \
              opencuda::kernels::syrk_detail::SkZero<T>();                                \
        }                                                                                 \
      }                                                                                   \
      return;                                                                             \
    }                                                                                     \
    for (int idx = tid; idx < total; idx += stride) {                                     \
      const int i = idx % n;                                                              \
      const int j = idx / n;                                                              \
      if ((uplo == 0) ? (i >= j) : (i <= j)) {                                            \
        opencuda::kernels::syrk_detail::SkComputeOne<T>(                                 \
            a, b, c, alpha, beta, n, k, lda, ldb, ldc, trans, op, idx);                  \
      }                                                                                   \
    }                                                                                     \
  }

SK_DEFINE_UPD(f32, float)
SK_DEFINE_UPD(f64, double)
SK_DEFINE_UPD(c32, cuComplex)
SK_DEFINE_UPD(z64, cuDoubleComplex)

#undef SK_DEFINE_UPD
