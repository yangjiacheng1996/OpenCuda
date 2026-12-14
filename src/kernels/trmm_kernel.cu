// OpenCuda · 自写内核 · trmm 三角矩阵乘（B := α·op(A)·B / C := α·op(A)·B / C := α·B·op(A)）
//
// 任务：T-cublas-v1-l3-trmm · SA-0130（阶段 3 批 6：(S|D|C|Z)trmm{,_v2,_v2_64} 12 符号）
//
// ── 语义（全部 SA-0130 探针钉死，2026-12-14，~/sa0130/probe/ + out/）────────────────
//
//   **两种矩阵面（签名实证 cublas_api.h L4322-4443 / cublas.h L838-883）**：
//     v2/_v2_64：(handle, side, uplo, trans, diag, m, n, alpha*, A, lda, **const B**, ldb,
//                **C**, ldc) —— B 只读、C 独立输出（**无 beta**）。
//     v1 base：(side, uplo, transa, diag, m, n, alpha 传值, A, lda, **B in/out**, ldb)
//                —— **无 C**（原地覆写 B）、void 返回。
//   side=L：C = α·op(A)·B —— op(A) m×m、B m×n（ldb≥m）、C m×n（ldc≥m）、lda≥m。
//   side=R：C = α·B·op(A) —— op(A) n×n（lda≥n）、B m×n、C m×n。k = side=L?m:n。
//
//   **三角读取 = zero-outside（本族核心语义 —— tri 哨兵探针钉死）**：
//     uplo 选「被引用三角」（L：存储 r≥c；U：存储 r≤c）；**三角外不读存储、按 0 参与**
//     （tri_S/D/C/Z × side×uplo×trans 全 48 case：zero 假设 100% 命中，mirror/full 全不中
//     —— **≠ symm/hemm 的镜像补齐**；= trsm 的「三角内才有项」）。
//     ⚠ 这是 v1 原地安全的根基：zero-outside ⟹ op(A) 支撑集恒为三角 ⟹ 存在扫描方向使
//     「写 C(i) 前 B 的依赖槽全部未毁」（TrmmSweepDesc 下方推导）。镜像模式下该方向不存在
//     （全支撑 ⟹ 任一输出依赖全部输入 ⟹ 原地必须缓冲）—— 幸而探针钉死 zero-outside。
//
//   **op(A)(i,j) 存储映射**：trans=N → (r,c)=(i,j)；T/C → (r,c)=(j,i)。
//   **trans=C = 共轭转置 A^H**（复数：取出的存储值共轭 —— sem/tri 探针 zero+conj 命中、
//   noconj 不中钉死；实数 C≡T 共轭=恒等）。**⚠ 与 syrk 族 trans=C ≡ T 无共轭不同 ——
//   逐族独立探针，勿外推（任务书红线）**。
//   **diag=UNIT → 对角 = 1（不读存储 —— unit 探针 32/32：leak 对角=7 + nan 对角均
//   命中 refIgnore；NaN 不传播）**；NON_UNIT → 读存储（trans=C 时共轭）。
//
//   **alpha = 纯自然 IEEE（无特例 —— alpha 探针钉死）**：
//     α==0（精确零）：C = 0·sum = 0（**写零是计算结果，非短路** —— C 只写不读（无 β），
//     a0_cnan C=NaN → 输出全零；a0_bnan B=NaN → 0·NaN=NaN 传播 4 元素）；
//     α=NaN → 全 NaN；α=+inf → S/D 全 inf、C/Z 全 NaN（复数 inf·x−(−inf)·y=NaN 自然）；
//     ctrl（α=2−0.5i）vs 参照 relerr ≤4.3e-8。**内核无任何 α 分支 —— 朴素乘加**。
//     （≠ symm/hemm 的 α0∧β0 写零短路 —— trmm 无 β，官方无特例。）
//
//   **混叠**：官方 C==B / C==A / v1 B==A 全部**正确计算**（alias 探针 cb 3 尺寸 /
//   ca 双 side / v1ba 全类型 relerr 均在容差内 —— **≠ trsm A==B 静默损坏先例**）。
//   但本内核的扫描方向只对「B/C 同布局原地」安全（= v1 固有模式）；**A 与 C/B 同缓冲
//   （C==A / B==A）跨线程行依赖不可表达**（side=R 行线程写 C(u,j) 毁 A(u,j)，另一行
//   线程读它）→ family 层混叠转发（指针相等窄准入；忠实官方 —— 官方算对，转发也对）。
//
//   **padding（lda/ldb/ldc > 最小）不读不写**（pad 探针 4/4：A/B padding 字节级不变、
//   C padding 不写、有效块正确）。
//
// ── trsm/gemm/symmhemm 内核复用复核（任务书 §首 ⚠ 第 9 次纠正记录）──────────────────
//
//   PM 预判「trsm/gemm 内核族 = trmm 复用候选」。复核结论：**独立实现**，理由：
//   ① trsm_kernel = 三角**求解**（串行递推 + 除法 + TrsmForward 方向）—— trmm = 三角**乘**
//      （无递推无除法）；结构不同构（求解的 in-place 安全靠递推「先读未毁槽」，乘的靠
//      扫描方向 —— 两套方向逻辑不可共用）；
//   ② gemm_kernel = 全矩阵 A（无 uplo 概念、无 diag UNIT）—— 三角读取/UNIT 语义在 gemm
//      flag 面**不可表达**（symmhemm 复核同款理由）；
//   ③ symmhemm_kernel = 有 uplo 但**镜像读取**（≠ trmm zero-outside —— 探针钉死的分叉）
//      + 无 trans/diag + 有 β；
//   ④ trsv_kernel = 向量求解；lu_batched = LU 分解；均不同构。
//   先例：trsm/symmhemm/syrk 全部独立内核。性能非目标（observed=0 —— full_surface 实核）。
//
// ── 并行与确定性（本文件的核心设计）────────────────────────────────────────────────
//
//   **一向量（列/行）一线程 grid-stride**（thread t 处理向量 t, t+stride, ...）：
//     side=L：列维 n（列间独立）；side=R：行维 m（行间独立）。
//   **扫描方向 = in-place 安全的根基（zero-outside 模式下推导 + 单测全组合验证）**：
//     输出 C(i) 依赖 op(A) 第 i 行/列的三角支撑 × B 对应槽；写 C(i) 毁 B(i)/A(i) 槽。
//     存在方向使「写 i 时依赖槽未毁」⟺ 依赖支撑与毁损方向互补：
//       side=L：降序 ⟺ (uplo=L∧trans=N) ∨ (uplo=U∧trans≠N)
//         （uplo=L∧N：C(i) 依赖 B(0..i)（l≤i 三角）—— 降序时 i 大者先写，其依赖
//           B(0..i) 未毁（i+1.. 已毁但不用）；升序则 B(i) 先被 C(i-1)... 毁 —— 反例见下）
//         反例（升序错误）：m=2 uplo=L：C(0)=A00·B0 写毁 B0；C(1)=A10·B0+A11·B1
//         需 B0 —— 已毁 ✗。降序：C(1) 先（读 B0,B1 完好）→ C(0)（读 B0 完好）✓
//       side=R：降序 ⟺ (uplo=U∧trans=N) ∨ (uplo=L∧trans≠N)（对称推导）。
//     该规则 = trsm TrsmForward 的**反向**（trsm 前代升序 ↔ trmm 对应降序）—— 结构巧合，
//     各自独立推导（trsm 靠递推槽、trmm 靠支撑互补）。
//   线程内固定序累加（内层 l = 0..k-1 升序）→ **跨运行逐位自洽**（与线程调度无关）。
//   in-place 安全：扫描方向保证每步「先读依赖槽（未毁）后写」；单线程内无竞态 → 无
//   scratch。b/c 双指针可能同缓冲（v1）—— 无 restrict，编译器不得跨可能别名重排。
//   累加：S/C = fp32（朴素顺序）；D/Z = fp64（复数 re/im 分量序固定 → 确定性）。
//   复杂度 O(vecs·k²) 单线程/向量 —— 性能非目标（§3.3）；observed=0。
//   m·n ≤ INT32_MAX 由 family 准入保证（C 跨度 (n-1)*ldc + m ≤ INT32_MAX 且 ldc≥m）→
//   int 索引安全（A/B/C 跨度各自 ≤ INT32_MAX）。
//
// ── 形参顺序 = 启动器 trmm_launcher.cc 的 kernel_params 顺序（逐字一致）──────────────
//   extern "C" 必须（PTX 里是 C 名，cuModuleGetFunction 按 C 名找）。
//   注释风格：只用 // 行注释。
//   grid-stride：grid=min(ceil(vecs/256), 65535) block=256。

#include <cuComplex.h>  // cuComplex（=float2）/ cuDoubleComplex（=double2）

namespace opencuda {
namespace kernels {
namespace trmm_detail {

// ── 标量运算 traits（T = float / double / cuComplex / cuDoubleComplex）──────────
// 模式沿 trsm_kernel.cu / symmhemm_kernel.cu（独立 traits —— 不改既有内核件）。
// trmm 只需 Zero/One/Mul/Add/Conj（**无 Sub/Div** —— 乘加无减法除法，≠ trsm 求解）。

template <typename T>
__device__ __forceinline__ T TrmmZero() {
  return static_cast<T>(0);
}
template <>
__device__ __forceinline__ cuComplex TrmmZero<cuComplex>() {
  cuComplex z;
  z.x = 0.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrmmZero<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 0.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T TrmmOne() {
  return static_cast<T>(1);
}
template <>
__device__ __forceinline__ cuComplex TrmmOne<cuComplex>() {
  cuComplex z;
  z.x = 1.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrmmOne<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 1.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T TrmmMul(T a, T b) {
  return static_cast<T>(a * b);
}
template <>
__device__ __forceinline__ cuComplex TrmmMul<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrmmMul<cuDoubleComplex>(cuDoubleComplex a,
                                                                    cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}

template <typename T>
__device__ __forceinline__ T TrmmAdd(T a, T b) {
  return static_cast<T>(a + b);
}
template <>
__device__ __forceinline__ cuComplex TrmmAdd<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrmmAdd<cuDoubleComplex>(cuDoubleComplex a,
                                                                    cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}

// 共轭（实数 = 恒等；复数 = 虚部取反）。trans=C 时对取出的存储值共轭（A^H ——
// sem/tri 探针钉死；hemm 镜像共轭同款施加位置）。
template <typename T>
__device__ __forceinline__ T TrmmConj(T v) {
  return v;
}
template <>
__device__ __forceinline__ cuComplex TrmmConj<cuComplex>(cuComplex v) {
  cuComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrmmConj<cuDoubleComplex>(cuDoubleComplex v) {
  cuDoubleComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}

// ── 三角判定（存储坐标；uplo=L → r≥c；U → r≤c）──────────────────────────────────
__device__ __forceinline__ bool TrmmInTri(int r, int c, int uplo) {
  return (uplo == 0) ? (r >= c) : (r <= c);
}

// ── op(A)(i,j) 元素访问（zero-outside —— 本族核心语义）──────────────────────────
//   存储映射：trans=N → (r,c)=(i,j)；T/C → (r,c)=(j,i)。
//   diag=UNIT 且 r==c → 1（**不读存储** —— unit 探针）；三角外 → 0（**不读存储** ——
//   tri 哨兵探针）；否则读 a[r + c*lda]，trans=C 共轭。
template <typename T>
__device__ __forceinline__ T TrmmAeff(const T* a, int lda, int i, int j, int trans, int uplo,
                                      int diag) {
  const int r = (trans == 0) ? i : j;
  const int c = (trans == 0) ? j : i;
  if (diag == 1 && r == c) {
    return TrmmOne<T>();
  }
  if (!TrmmInTri(r, c, uplo)) {
    return TrmmZero<T>();
  }
  T v = a[(size_t)r + (size_t)c * lda];
  if (trans == 2) {
    v = TrmmConj<T>(v);
  }
  return v;
}

// ── 扫描方向（in-place 安全 —— 文件头推导；= trsm TrsmForward 的反向）──────────────
//   side=L：降序 ⟺ (uplo=L∧trans=N) ∨ (uplo=U∧trans≠N)。
//   side=R：降序 ⟺ (uplo=U∧trans=N) ∨ (uplo=L∧trans≠N)。
__device__ __forceinline__ bool TrmmSweepDesc(int side, int uplo, int trans) {
  if (side == 0) {
    return (uplo == 0 && trans == 0) || (uplo == 1 && trans != 0);
  }
  return (uplo == 1 && trans == 0) || (uplo == 0 && trans != 0);
}

// ── 单向量的完整计算（v = 列索引（side=L）/ 行索引（side=R））────────────────────
// side=L：C(:,v) = α·op(A)·B(:,v)（len=m；B(:,v) 槽 l + v*ldb；C(:,v) 槽 i + v*ldc）。
// side=R：C(u,:) = α·B(u,:)·op(A)（len=n；B(u,l) 槽 u + l*ldb；C(u,j) 槽 u + j*ldc）。
// 扫描方向按 TrmmSweepDesc；内层 l 升序固定 → 跨运行逐位自洽。
// in-place（b==c，v1）：方向保证「写 i 前依赖槽未毁」（文件头推导）。
template <typename T>
__device__ __forceinline__ void TrmmComputeOne(const T* a, const T* b, T* c, T alpha, int m,
                                               int n, int lda, int ldb, int ldc, int side,
                                               int uplo, int trans, int diag, int v) {
  if (side == 0) {
    const bool desc = TrmmSweepDesc(0, uplo, trans);
    if (desc) {
      for (int ii = m - 1; ii >= 0; --ii) {
        T sum = TrmmZero<T>();
        for (int l = 0; l < m; ++l) {
          sum = TrmmAdd<T>(sum, TrmmMul<T>(TrmmAeff<T>(a, lda, ii, l, trans, uplo, diag),
                                           b[(size_t)l + (size_t)v * ldb]));
        }
        c[(size_t)ii + (size_t)v * ldc] = TrmmMul<T>(alpha, sum);
      }
    } else {
      for (int i = 0; i < m; ++i) {
        T sum = TrmmZero<T>();
        for (int l = 0; l < m; ++l) {
          sum = TrmmAdd<T>(sum, TrmmMul<T>(TrmmAeff<T>(a, lda, i, l, trans, uplo, diag),
                                           b[(size_t)l + (size_t)v * ldb]));
        }
        c[(size_t)i + (size_t)v * ldc] = TrmmMul<T>(alpha, sum);
      }
    }
  } else {
    const bool desc = TrmmSweepDesc(1, uplo, trans);
    if (desc) {
      for (int jj = n - 1; jj >= 0; --jj) {
        T sum = TrmmZero<T>();
        for (int l = 0; l < n; ++l) {
          sum = TrmmAdd<T>(sum, TrmmMul<T>(b[(size_t)v + (size_t)l * ldb],
                                           TrmmAeff<T>(a, lda, l, jj, trans, uplo, diag)));
        }
        c[(size_t)v + (size_t)jj * ldc] = TrmmMul<T>(alpha, sum);
      }
    } else {
      for (int j = 0; j < n; ++j) {
        T sum = TrmmZero<T>();
        for (int l = 0; l < n; ++l) {
          sum = TrmmAdd<T>(sum, TrmmMul<T>(b[(size_t)v + (size_t)l * ldb],
                                           TrmmAeff<T>(a, lda, l, j, trans, uplo, diag)));
        }
        c[(size_t)v + (size_t)j * ldc] = TrmmMul<T>(alpha, sum);
      }
    }
  }
}

}  // namespace trmm_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（4 个 = trmm_mm_{f32,f64,c32,z64}）。形参顺序 = 启动器
// kernel_params（13 个，逐字一致）。
// ════════════════════════════════════════════════════════════════════════════

// 一向量一线程 grid-stride（side=L 列维 n / side=R 行维 m）。
#define TRMM_DEFINE_MM(SUF, T)                                                              \
  extern "C" __global__ void trmm_mm_##SUF(const T* a, const T* b, T* c, T alpha, int m,     \
                                           int n, int lda, int ldb, int ldc, int side,       \
                                           int uplo, int trans, int diag) {                  \
    const int vecs = (side == 0) ? n : m;                                                    \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                                   \
    const int stride = gridDim.x * blockDim.x;                                               \
    for (int v = tid; v < vecs; v += stride) {                                               \
      opencuda::kernels::trmm_detail::TrmmComputeOne<T>(                                     \
          a, b, c, alpha, m, n, lda, ldb, ldc, side, uplo, trans, diag, v);                  \
    }                                                                                        \
  }

TRMM_DEFINE_MM(f32, float)
TRMM_DEFINE_MM(f64, double)
TRMM_DEFINE_MM(c32, cuComplex)
TRMM_DEFINE_MM(z64, cuDoubleComplex)

#undef TRMM_DEFINE_MM
