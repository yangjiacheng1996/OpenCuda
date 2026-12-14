// OpenCuda · 自写内核 · trsm 三角求解（矩阵右端；op(A)X = αB / X·op(A) = αB）
//
// 任务：T-cublas-v1-l2-trsm · SA-0126（阶段 3 批 3：trsm 20 符号 W→T）
//
// ── 语义（全部 SA-0126 探针钉死，2026-12-14，~/sa0126/probe/ + out/）──────────────
//
//   trsm(side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb) —— **无 beta**：
//     side=L：X = α·op(A)⁻¹·B —— op(A) 是 m×m，B 是 m×n（列主序，ldb≥m），lda≥m。
//     side=R：X = α·B·op(A)⁻¹ —— op(A) 是 n×n，B 是 m×n，lda≥n，ldb≥m。
//     **B 既读（右端）既写（解）—— in/out**（官方原地覆写；A 只读）。
//     op(A)(i,j)：trans=N → A(i,j)；T → A(j,i)；C → conj(A(j,i))（共轭转置 A^H；
//       实数 C=T —— 共轭=恒等；sem 探针复数双解释对照钉死 conjH）。
//     A(r,c) 存 slot = r + c*lda（列主序，lda ≥ k，k = side=L?m:n）。
//     三角内才有项（uplo=L → 存储下三角 i≥j；U → 上三角 i≤j）；
//     diag=UNIT → 对角系数 1（不读存储 —— singunit NaN 毒化探针钉死忽略）；
//     diag=NON_UNIT → 读存储（trans=C 时取共轭）。
//
//   **side=R 的逐行求解 = 对 N=op(A)ᵀ 的向量求解**：
//     row_i(X)·op(A) = α·row_i(B) ⟺ op(A)ᵀ·row_i(X)ᵀ = α·row_i(B)ᵀ。
//     N(i,j) = op(A)(j,i)：trans=N → A(j,i)=a[j+i*lda]；T → A(i,j)=a[i+j*lda]；
//     C → conj(A(i,j))=conj(a[i+j*lda])。
//     **方向（前代 ⟺ 系统阵下三角）**：
//       side=L：forward ⟺ (uplo=L∧trans=N) ∨ (uplo=U∧trans≠N)（沿 trsv）。
//       side=R：forward ⟺ (uplo=U∧trans=N) ∨ (uplo=L∧trans≠N)（**与 L 相反** ——
//         uplo 描述存储 A 的三角，side=R 解 A^? 的转置取向翻转）。
//
//   **alpha**：解后缩放（X = α·solve(B)；sem/tol 探针良态下与官方容差一致）。
//     alpha=0/NaN/±inf 角点行为探针钉死（alpha0/alphaspec；奇异角点见 family 注释）。
//     alpha 由启动器**按值**传入（family 层已确认 pointer mode == HOST 并解引用）。
//
//   **奇异/零对角**（sing 探针）：官方 rc=0（不报错）+ B 含 inf/nan（无 info 出参）。
//     内核朴素除法自然复刻（IEEE 除零 → inf/nan）。准入**不**拒奇异（合法输入）。
//
// ── 并行与确定性（本文件的核心设计）────────────────────────────────────────────
//
//   三角求解是**串行递推**（vec[i] 依赖 vec[0..i-1] 或 vec[i+1..len-1]）—— 单向量内
//   不并行。**向量间独立**（side=L 列间 / side=R 行间；矩阵乘的行/列可分离性）：
//     * base（trsm_solve_*）：**一向量一线程 grid-stride**（thread t 处理向量
//       t, t+stride, ...）。列/行互不重叠 → 无跨线程竞态；每向量固定序 →
//       **跨运行逐位自洽**（与线程调度无关）。
//     * batched（trsm_batched_solve_*）：**一矩阵一线程 grid-stride**（矩阵内全向量
//       串行 —— LU/QR 模式，SA-0125 坑#6：并行粒度 = batch 维，矩阵内不强行并行）。
//   in-place 安全：每步先读 vec[i]（=右端，未覆写）后写；单线程内无竞态 → 无 scratch。
//   累加：S/C = fp32（朴素顺序）；D/Z = fp64（复数 re/im 分量序固定 → 确定性）。
//   复杂度 O(vecs·k²) 单线程/向量 —— 性能非目标（§3.3）；observed=0（full_surface 实核）。
//
// ── 形参顺序 = 启动器 trsm_launcher.cc 的 kernel_params 顺序（逐字一致）──────────
//   extern "C" 必须（PTX 里是 C 名，cuModuleGetFunction 按 C 名找）。
//   注释风格：只用 // 行注释。
//   grid-stride：base grid=min(ceil(vecs/256), 65535) block=256；
//   batched grid=min(ceil(batchCount/256), 65535) block=256。

#include <cuComplex.h>  // cuComplex（=float2）/ cuDoubleComplex（=double2）

namespace opencuda {
namespace kernels {
namespace trsm_detail {

// ── 标量运算 traits（T = float / double / cuComplex / cuDoubleComplex）──────────
// 复数 = 分量运算（IEEE：除零 → inf/nan 传播 ✓ 奇异语义依赖）。
// 模式沿 trsv_kernel.cu / lu_batched_kernel.cu（独立 traits —— 不改既有内核件）。

template <typename T>
__device__ __forceinline__ T TrsmZero() {
  return static_cast<T>(0);
}
template <>
__device__ __forceinline__ cuComplex TrsmZero<cuComplex>() {
  cuComplex z;
  z.x = 0.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrsmZero<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 0.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T TrsmOne() {
  return static_cast<T>(1);
}
template <>
__device__ __forceinline__ cuComplex TrsmOne<cuComplex>() {
  cuComplex z;
  z.x = 1.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrsmOne<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 1.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T TrsmMul(T a, T b) {
  return static_cast<T>(a * b);
}
template <>
__device__ __forceinline__ cuComplex TrsmMul<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrsmMul<cuDoubleComplex>(cuDoubleComplex a,
                                                                     cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}

template <typename T>
__device__ __forceinline__ T TrsmAdd(T a, T b) {
  return static_cast<T>(a + b);
}
template <>
__device__ __forceinline__ cuComplex TrsmAdd<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrsmAdd<cuDoubleComplex>(cuDoubleComplex a,
                                                                     cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}

template <typename T>
__device__ __forceinline__ T TrsmSub(T a, T b) {
  return static_cast<T>(a - b);
}
template <>
__device__ __forceinline__ cuComplex TrsmSub<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x - b.x;
  r.y = a.y - b.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrsmSub<cuDoubleComplex>(cuDoubleComplex a,
                                                                     cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x - b.x;
  r.y = a.y - b.y;
  return r;
}

template <typename T>
__device__ __forceinline__ T TrsmDiv(T a, T b) {
  return static_cast<T>(a / b);
}
template <>
__device__ __forceinline__ cuComplex TrsmDiv<cuComplex>(cuComplex a, cuComplex b) {
  // 复数除法：a/b = a·conj(b)/|b|²（分量序固定 → 确定性）。
  const float denom = b.x * b.x + b.y * b.y;
  cuComplex r;
  r.x = (a.x * b.x + a.y * b.y) / denom;
  r.y = (a.y * b.x - a.x * b.y) / denom;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrsmDiv<cuDoubleComplex>(cuDoubleComplex a,
                                                                     cuDoubleComplex b) {
  const double denom = b.x * b.x + b.y * b.y;
  cuDoubleComplex r;
  r.x = (a.x * b.x + a.y * b.y) / denom;
  r.y = (a.y * b.x - a.x * b.y) / denom;
  return r;
}

// 共轭（实数 = 恒等；复数 = 虚部取反）。trans=C 时对元素取共轭。
template <typename T>
__device__ __forceinline__ T TrsmConj(T v) {
  return v;
}
template <>
__device__ __forceinline__ cuComplex TrsmConj<cuComplex>(cuComplex v) {
  cuComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrsmConj<cuDoubleComplex>(cuDoubleComplex v) {
  cuDoubleComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}

// ── 元素访问（系统阵 (i,j)；side=L 系统阵 M=op(A)；side=R 系统阵 N=op(A)ᵀ）──────
// M(i,j)：trans=N → a(i,j)=a[i+j*lda]；T → a(j,i)=a[j+i*lda]；C → conj(a[j+i*lda])。
// N(i,j) = M(j,i)：trans=N → a[j+i*lda]；T → a[i+j*lda]；C → conj(a[i+j*lda])。
// 三角内才有项（替换的索引范围天然保证）。
template <typename T>
__device__ __forceinline__ T TrsmElement(const T* a, int lda, int side, int trans, int i, int j) {
  const int r = (side == 0) ? ((trans == 0) ? i : j) : ((trans == 0) ? j : i);
  const int c = (side == 0) ? ((trans == 0) ? j : i) : ((trans == 0) ? i : j);
  T v = a[(size_t)r + (size_t)c * lda];
  if (trans == 2) {
    v = TrsmConj<T>(v);
  }
  return v;
}

// 方向（前代 ⟺ 系统阵下三角）：
//   side=L：forward ⟺ (uplo=L∧trans=N) ∨ (uplo=U∧trans≠N)。
//   side=R：forward ⟺ (uplo=U∧trans=N) ∨ (uplo=L∧trans≠N)（与 L 相反）。
__device__ __forceinline__ bool TrsmForward(int side, int uplo, int trans) {
  if (side == 0) {
    return (uplo == 0 && trans == 0) || (uplo == 1 && trans != 0);
  }
  return (uplo == 1 && trans == 0) || (uplo == 0 && trans != 0);
}

// ── 单向量替换（原地；stride；len = 系统维 k）──────────────────────────────────
// side=L：vec = B 列 v（ptr=b+v*ldb，stride=1，len=m）；
// side=R：vec = B 行 v（ptr=b+v，stride=ldb，len=n）。
// in-place 安全：每步先读 vec[i]（=右端，未覆写）后写；单线程无竞态 → 无 scratch。
template <typename T>
__device__ __forceinline__ void TrsmSolveVec(const T* a, T* vec, int stride, int len, int lda,
                                             int side, int uplo, int trans, int diag) {
  if (TrsmForward(side, uplo, trans)) {
    // 前代：i 升序；vec[i] 依赖 vec[0..i-1]（已解）。
    for (int i = 0; i < len; ++i) {
      T sum = vec[(size_t)i * stride];
      for (int j = 0; j < i; ++j) {
        sum = TrsmSub<T>(sum, TrsmMul<T>(TrsmElement<T>(a, lda, side, trans, i, j),
                                         vec[(size_t)j * stride]));
      }
      const T d = (diag == 1) ? TrsmOne<T>() : TrsmElement<T>(a, lda, side, trans, i, i);
      vec[(size_t)i * stride] = TrsmDiv<T>(sum, d);
    }
  } else {
    // 回代：i 降序；vec[i] 依赖 vec[i+1..len-1]（已解）。
    for (int i = len - 1; i >= 0; --i) {
      T sum = vec[(size_t)i * stride];
      for (int j = i + 1; j < len; ++j) {
        sum = TrsmSub<T>(sum, TrsmMul<T>(TrsmElement<T>(a, lda, side, trans, i, j),
                                         vec[(size_t)j * stride]));
      }
      const T d = (diag == 1) ? TrsmOne<T>() : TrsmElement<T>(a, lda, side, trans, i, i);
      vec[(size_t)i * stride] = TrsmDiv<T>(sum, d);
    }
  }
}

// ── 单向量（side=L 列 v / side=R 行 v）+ alpha 缩放（解后缩放 X = α·solve(B)）──
template <typename T>
__device__ __forceinline__ void TrsmSolveOne(const T* a, T* b, T alpha, int m, int n, int lda,
                                             int ldb, int side, int uplo, int trans, int diag,
                                             int v) {
  const int len = (side == 0) ? m : n;
  const int stride = (side == 0) ? 1 : ldb;
  T* vec = (side == 0) ? (b + (size_t)v * ldb) : (b + v);
  TrsmSolveVec<T>(a, vec, stride, len, lda, side, uplo, trans, diag);
  for (int i = 0; i < len; ++i) {
    vec[(size_t)i * stride] = TrsmMul<T>(alpha, vec[(size_t)i * stride]);
  }
}

// ── 整矩阵（全向量串行；batched 用 —— 一矩阵一线程）────────────────────────────
template <typename T>
__device__ __forceinline__ void TrsmSolveAll(const T* a, T* b, T alpha, int m, int n, int lda,
                                             int ldb, int side, int uplo, int trans, int diag) {
  const int vecs = (side == 0) ? n : m;
  for (int v = 0; v < vecs; ++v) {
    TrsmSolveOne<T>(a, b, alpha, m, n, lda, ldb, side, uplo, trans, diag, v);
  }
}

}  // namespace trsm_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（8 个 = base 4 + batched 4）。形参顺序 = 启动器 kernel_params。
// ════════════════════════════════════════════════════════════════════════════

// ── base（11 形参：a, b, alpha, m, n, lda, ldb, side, uplo, trans, diag）──
// 一向量一线程 grid-stride（side=L 列维 n / side=R 行维 m）。
#define TRSM_DEFINE_SOLVE(SUF, T)                                                       \
  extern "C" __global__ void trsm_solve_##SUF(const T* a, T* b, T alpha, int m, int n,  \
                                              int lda, int ldb, int side, int uplo,     \
                                              int trans, int diag) {                    \
    const int vecs = (side == 0) ? n : m;                                               \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                              \
    const int stride = gridDim.x * blockDim.x;                                          \
    for (int v = tid; v < vecs; v += stride) {                                          \
      opencuda::kernels::trsm_detail::TrsmSolveOne<T>(                                  \
          a, b, alpha, m, n, lda, ldb, side, uplo, trans, diag, v);                     \
    }                                                                                    \
  }

// ── batched（12 形参：Aarray, Barray, alpha, m, n, lda, ldb, side, uplo, trans,
//    diag, batchCount）── 一矩阵一线程 grid-stride（矩阵内全向量串行）。
#define TRSM_DEFINE_BATCHED(SUF, T)                                                     \
  extern "C" __global__ void trsm_batched_solve_##SUF(                                  \
      const T* const* Aarray, T* const* Barray, T alpha, int m, int n, int lda,         \
      int ldb, int side, int uplo, int trans, int diag, int batchCount) {               \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                              \
    const int stride = gridDim.x * blockDim.x;                                          \
    for (int b = tid; b < batchCount; b += stride) {                                    \
      opencuda::kernels::trsm_detail::TrsmSolveAll<T>(                                  \
          Aarray[b], Barray[b], alpha, m, n, lda, ldb, side, uplo, trans, diag);        \
    }                                                                                    \
  }

TRSM_DEFINE_SOLVE(f32, float)
TRSM_DEFINE_SOLVE(f64, double)
TRSM_DEFINE_SOLVE(c32, cuComplex)
TRSM_DEFINE_SOLVE(z64, cuDoubleComplex)

TRSM_DEFINE_BATCHED(f32, float)
TRSM_DEFINE_BATCHED(f64, double)
TRSM_DEFINE_BATCHED(c32, cuComplex)
TRSM_DEFINE_BATCHED(z64, cuDoubleComplex)

#undef TRSM_DEFINE_SOLVE
#undef TRSM_DEFINE_BATCHED
