// OpenCuda · 自写内核 · tpsv packed + tbsv band 三角求解（op(A)·x = b；x 既读（右端 b）既写（解））
//
// 任务：T-cublas-v1-l3-tpsvtbsv · SA-0134（阶段 3 批 10：tpsv/tbsv 24 符号）
//
// ── 为什么是独立内核（第 13 次预警的复核结论，2026-12-15）────────────────────────
//
//   trsv_kernel.cu 的 TrsvSolveBody 寻址硬编码完整矩阵 `a[r + c*lda]` —— packed
//   （无 lda；L/U 两套槽公式）与 band（k + lda；U 侧行镜像 k-(j-i)）都无法在
//   **不改既有文件**的前提下表达（红线：既有内核只读）。替换递归本身（前代/回代、
//   in-place、diag=UNIT、共轭、朴素除法奇异语义）与 trsv 完全一致 —— 本文件复刻
//   递归 + 新槽访问器。= 第 5 扩展点（packed/band 寻址）成立，SA-0126 否定先例同款。
//
// ── 语义（全部 SA-0134 探针钉死，2026-12-15，~/sa0134/out/anchor_* + sem_*）──────
//
//   **tpsv（packed，AP = 长度 n(n+1)/2 向量）**：
//     uplo=L：列主序下三角 packed —— 列 j（j=0..n-1）存 rows j..n-1（n-j 个），
//       列 0 最先：slot(i,j) = j*n - j*(j-1)/2 + (i-j)，i>=j（锚定 L_V1 err~1e-8/1e-17）。
//     uplo=U：列主序上三角 packed —— 列 j 存 rows 0..j（j+1 个），列 0 最先：
//       slot(i,j) = i + j*(j+1)/2，i<=j（锚定 U_V1 err~6e-8/1e-17）。
//     ⚠ 异于 LAPACK tp 的常见行主序变体 —— cuBLAS 两侧都按列主序（列长 L=n-j / U=j+1）。
//   **tbsv（band，A = n 列 × lda 行，lda >= k+1）**：
//     uplo=L：row = i-j（**对角在 row 0**，下次对角 d 在 row d）：slot = (i-j) + j*lda。
//     uplo=U：row = k-(j-i)（**对角在 row k**，上super对角 d 在 row k-d）：slot = (k-(j-i)) + j*lda。
//     （锚定 r=base+0 / r=k-base err=0；micro_kn5 n=2..6 × lda=2/7 × k=6>n 全对。）
//   **op(A) 语义 = trsv 同款**（td_* 探针全组合 vs CPU 参照 err~1e-7/1e-16）：
//     op(A)(i,j)：trans=N → A(i,j)；T → A(j,i)；C → conj(A(j,i))（共轭转置 A^H ——
//     复数双解释对照 e_conj~1e-7 vs e_noconj~0.1-0.7 钉死；实数 C ≡ T）。
//     三角内才有项（uplo=L → 存储下三角 i>=j；U → 上三角 i<=j；带外/三角外 = 0）。
//     diag=UNIT → 对角系数 1（不读存储 —— unit_* 探针对角毒化 NaN 输出有限钉死）。
//     前代 ⟺ (uplo=L∧trans=N) ∨ (uplo=U∧trans≠N)；其余回代（trsv 同款方向规则）。
//   **奇异/零对角**：官方 rc=0（不报错）+ x 含 inf/nan（sing_* 探针；trsv 系无 info
//     出参）。本内核朴素除法自然复刻（IEEE 除零 → inf/nan）。准入不拒奇异。
//
// ── 并行与确定性（trsv_kernel 同款设计）──────────────────────────────────────────
//
//   三角求解是串行递推（x[i] 依赖已解的前/后元素）→ **单线程顺序替换**
//   （grid=1, block=1；thread 0 跑完整个递推）。in-place 天然安全（先读 x[i]=b[i]
//   后写）→ 无 scratch。固定求和序 → 跨运行逐位自洽。复杂度 O(n²) 单线程 ——
//   性能非目标（§3.3）；observed=0（full_surface 实核）。
//   累加：S/C = fp32（朴素顺序；htol_* 探针裕量 ≥70× rtol=1e-5）；D/Z = fp64
//   （htol 裕量 »1e-10）。复数 re/im 分量序固定 → 确定性。
//
// ── 形参顺序 = 启动器 tpsv_tbsv_launcher.cc 的 kernel_params 顺序（逐字一致）──────
//   extern "C" 必须（PTX 里是 C 名，cuModuleGetFunction 按 C 名找）。
//   注释风格：只用 // 行注释。
//   grid=(1,1,1), block=(1,1,1)（单线程）—— 启动器保证；内核无 threadIdx 依赖。

#include <cuComplex.h>  // cuComplex（=float2）/ cuDoubleComplex（=double2）

namespace opencuda {
namespace kernels {
namespace tpsvtbsv_detail {

// ── 标量运算 traits（T = float / double / cuComplex / cuDoubleComplex）──────────
// 与 trsv_detail 同款（独立内核模块，命名空间隔离 —— 不复用不改 trsv_kernel.cu）。
// 复数 = 分量运算（IEEE：除零 → inf/nan 传播 ✓ 奇异语义依赖）。

template <typename T>
__device__ __forceinline__ T TpsvTbsvZero() {
  return static_cast<T>(0);
}
template <>
__device__ __forceinline__ cuComplex TpsvTbsvZero<cuComplex>() {
  cuComplex z;
  z.x = 0.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex TpsvTbsvZero<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 0.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T TpsvTbsvOne() {
  return static_cast<T>(1);
}
template <>
__device__ __forceinline__ cuComplex TpsvTbsvOne<cuComplex>() {
  cuComplex z;
  z.x = 1.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex TpsvTbsvOne<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 1.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T TpsvTbsvMul(T a, T b) {
  return static_cast<T>(a * b);
}
template <>
__device__ __forceinline__ cuComplex TpsvTbsvMul<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TpsvTbsvMul<cuDoubleComplex>(cuDoubleComplex a,
                                                                         cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}

template <typename T>
__device__ __forceinline__ T TpsvTbsvAdd(T a, T b) {
  return static_cast<T>(a + b);
}
template <>
__device__ __forceinline__ cuComplex TpsvTbsvAdd<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TpsvTbsvAdd<cuDoubleComplex>(cuDoubleComplex a,
                                                                         cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}

template <typename T>
__device__ __forceinline__ T TpsvTbsvSub(T a, T b) {
  return static_cast<T>(a - b);
}
template <>
__device__ __forceinline__ cuComplex TpsvTbsvSub<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x - b.x;
  r.y = a.y - b.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TpsvTbsvSub<cuDoubleComplex>(cuDoubleComplex a,
                                                                         cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x - b.x;
  r.y = a.y - b.y;
  return r;
}

template <typename T>
__device__ __forceinline__ T TpsvTbsvDiv(T a, T b) {
  return static_cast<T>(a / b);
}
template <>
__device__ __forceinline__ cuComplex TpsvTbsvDiv<cuComplex>(cuComplex a, cuComplex b) {
  // 复数除法：a/b = a·conj(b)/|b|²（分量序固定 → 确定性；trsv_kernel 同款）。
  const float denom = b.x * b.x + b.y * b.y;
  cuComplex r;
  r.x = (a.x * b.x + a.y * b.y) / denom;
  r.y = (a.y * b.x - a.x * b.y) / denom;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TpsvTbsvDiv<cuDoubleComplex>(cuDoubleComplex a,
                                                                         cuDoubleComplex b) {
  const double denom = b.x * b.x + b.y * b.y;
  cuDoubleComplex r;
  r.x = (a.x * b.x + a.y * b.y) / denom;
  r.y = (a.y * b.x - a.x * b.y) / denom;
  return r;
}

// 共轭（实数 = 恒等；复数 = 虚部取反）。trans=C 时对元素取共轭。
template <typename T>
__device__ __forceinline__ T TpsvTbsvConj(T v) {
  return v;
}
template <>
__device__ __forceinline__ cuComplex TpsvTbsvConj<cuComplex>(cuComplex v) {
  cuComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TpsvTbsvConj<cuDoubleComplex>(cuDoubleComplex v) {
  cuDoubleComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}

// ── 槽访问器（本内核的核心新增：packed / band 寻址）──────────────────────────────
// op(A)(i,j) 的存储元素：先按 trans 取 A 的坐标 (r,c)（T/C → 交换），再按 uplo 布局
// 查槽。三角外/带外 → 0（结构零；替换的索引范围天然保证只读三角内/带内 —— 防御分支
// 只为文档化，正常路径不触发）。

// tpsv packed：uplo=0（L）→ slot = c*n - c*(c-1)/2 + (r-c)（r>=c）；
//               uplo=1（U）→ slot = r + c*(c+1)/2（r<=c）。
template <typename T>
__device__ __forceinline__ T TpsvElement(const T* ap, int n, int uplo, int trans, int i, int j) {
  const int r = (trans == 0) ? i : j;
  const int c = (trans == 0) ? j : i;
  T v;
  if (uplo == 0) {
    if (r < c) {
      v = TpsvTbsvZero<T>();  // 三角外（防御；正常路径不触发）
    } else {
      v = ap[(size_t)c * n - (size_t)c * (c - 1) / 2 + (size_t)(r - c)];
    }
  } else {
    if (r > c) {
      v = TpsvTbsvZero<T>();
    } else {
      v = ap[(size_t)r + (size_t)c * (c + 1) / 2];
    }
  }
  if (trans == 2) {
    v = TpsvTbsvConj<T>(v);
  }
  return v;
}

// tbsv band：uplo=0（L）→ row = r-c（需 0<=r-c<=k）；uplo=1（U）→ row = k-(c-r)
// （需 0<=c-r<=k）。slot = row + c*lda。
template <typename T>
__device__ __forceinline__ T TbsvElement(const T* a, int k, int lda, int uplo, int trans, int i,
                                         int j) {
  const int r = (trans == 0) ? i : j;
  const int c = (trans == 0) ? j : i;
  T v;
  if (uplo == 0) {
    const int d = r - c;
    if (d < 0 || d > k) {
      v = TpsvTbsvZero<T>();  // 带外（结构零）
    } else {
      v = a[(size_t)d + (size_t)c * lda];
    }
  } else {
    const int d = c - r;
    if (d < 0 || d > k) {
      v = TpsvTbsvZero<T>();
    } else {
      v = a[(size_t)(k - d) + (size_t)c * lda];
    }
  }
  if (trans == 2) {
    v = TpsvTbsvConj<T>(v);
  }
  return v;
}

// ── 替换主体（单线程顺序前代/回代；x 既读既写 —— in-place 安全；trsv 同款递归）───
// uplo：0 = LOWER；1 = UPPER。trans：0 = N；1 = T；2 = C（共轭转置）。
// diag：0 = NON_UNIT（对角读存储）；1 = UNIT（对角系数 1，不读存储）。
// 方向：forward ⟺ (uplo=L∧trans=N) ∨ (uplo=U∧trans≠N)（op(A) 下三角）。

template <typename T>
__device__ __forceinline__ void TpsvSolveBody(const T* ap, T* x, int n, int uplo, int trans,
                                              int diag) {
  const bool forward = (uplo == 0 && trans == 0) || (uplo == 1 && trans != 0);
  if (forward) {
    // 前代：i 升序；x[i] 依赖 x[0..i-1]（已解）。先读 x[i]（=b[i]）后写。
    for (int i = 0; i < n; ++i) {
      T sum = x[i];  // b[i]（in-place：写前先读）
      for (int j = 0; j < i; ++j) {
        sum = TpsvTbsvSub<T>(sum, TpsvTbsvMul<T>(TpsvElement<T>(ap, n, uplo, trans, i, j), x[j]));
      }
      const T d = (diag == 1) ? TpsvTbsvOne<T>() : TpsvElement<T>(ap, n, uplo, trans, i, i);
      x[i] = TpsvTbsvDiv<T>(sum, d);
    }
  } else {
    // 回代：i 降序；x[i] 依赖 x[i+1..n-1]（已解）。先读 x[i]（=b[i]）后写。
    for (int i = n - 1; i >= 0; --i) {
      T sum = x[i];  // b[i]
      for (int j = i + 1; j < n; ++j) {
        sum = TpsvTbsvSub<T>(sum, TpsvTbsvMul<T>(TpsvElement<T>(ap, n, uplo, trans, i, j), x[j]));
      }
      const T d = (diag == 1) ? TpsvTbsvOne<T>() : TpsvElement<T>(ap, n, uplo, trans, i, i);
      x[i] = TpsvTbsvDiv<T>(sum, d);
    }
  }
}

template <typename T>
__device__ __forceinline__ void TbsvSolveBody(const T* a, T* x, int n, int k, int lda, int uplo,
                                              int trans, int diag) {
  const bool forward = (uplo == 0 && trans == 0) || (uplo == 1 && trans != 0);
  if (forward) {
    for (int i = 0; i < n; ++i) {
      T sum = x[i];
      for (int j = 0; j < i; ++j) {
        sum = TpsvTbsvSub<T>(sum, TpsvTbsvMul<T>(TbsvElement<T>(a, k, lda, uplo, trans, i, j),
                                                 x[j]));
      }
      const T d = (diag == 1) ? TpsvTbsvOne<T>() : TbsvElement<T>(a, k, lda, uplo, trans, i, i);
      x[i] = TpsvTbsvDiv<T>(sum, d);
    }
  } else {
    for (int i = n - 1; i >= 0; --i) {
      T sum = x[i];
      for (int j = i + 1; j < n; ++j) {
        sum = TpsvTbsvSub<T>(sum, TpsvTbsvMul<T>(TbsvElement<T>(a, k, lda, uplo, trans, i, j),
                                                 x[j]));
      }
      const T d = (diag == 1) ? TpsvTbsvOne<T>() : TbsvElement<T>(a, k, lda, uplo, trans, i, i);
      x[i] = TpsvTbsvDiv<T>(sum, d);
    }
  }
}

}  // namespace tpsvtbsv_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（8 个 = 2 操作 × 4 类型）。形参顺序 = 启动器 kernel_params。
// grid=(1,1,1), block=(1,1,1)（单线程顺序替换 —— 启动器保证；内核无 threadIdx）。
// ════════════════════════════════════════════════════════════════════════════

// ── tpsv solve（6 形参：ap, x, n, uplo, trans, diag）──
extern "C" __global__ void tpsv_solve_f32(const float* ap, float* x, int n, int uplo, int trans,
                                          int diag) {
  opencuda::kernels::tpsvtbsv_detail::TpsvSolveBody<float>(ap, x, n, uplo, trans, diag);
}
extern "C" __global__ void tpsv_solve_f64(const double* ap, double* x, int n, int uplo, int trans,
                                          int diag) {
  opencuda::kernels::tpsvtbsv_detail::TpsvSolveBody<double>(ap, x, n, uplo, trans, diag);
}
extern "C" __global__ void tpsv_solve_c32(const cuComplex* ap, cuComplex* x, int n, int uplo,
                                          int trans, int diag) {
  opencuda::kernels::tpsvtbsv_detail::TpsvSolveBody<cuComplex>(ap, x, n, uplo, trans, diag);
}
extern "C" __global__ void tpsv_solve_z64(const cuDoubleComplex* ap, cuDoubleComplex* x, int n,
                                          int uplo, int trans, int diag) {
  opencuda::kernels::tpsvtbsv_detail::TpsvSolveBody<cuDoubleComplex>(ap, x, n, uplo, trans, diag);
}

// ── tbsv solve（8 形参：a, x, n, k, lda, uplo, trans, diag）──
extern "C" __global__ void tbsv_solve_f32(const float* a, float* x, int n, int k, int lda,
                                          int uplo, int trans, int diag) {
  opencuda::kernels::tpsvtbsv_detail::TbsvSolveBody<float>(a, x, n, k, lda, uplo, trans, diag);
}
extern "C" __global__ void tbsv_solve_f64(const double* a, double* x, int n, int k, int lda,
                                          int uplo, int trans, int diag) {
  opencuda::kernels::tpsvtbsv_detail::TbsvSolveBody<double>(a, x, n, k, lda, uplo, trans, diag);
}
extern "C" __global__ void tbsv_solve_c32(const cuComplex* a, cuComplex* x, int n, int k, int lda,
                                          int uplo, int trans, int diag) {
  opencuda::kernels::tpsvtbsv_detail::TbsvSolveBody<cuComplex>(a, x, n, k, lda, uplo, trans, diag);
}
extern "C" __global__ void tbsv_solve_z64(const cuDoubleComplex* a, cuDoubleComplex* x, int n,
                                          int k, int lda, int uplo, int trans, int diag) {
  opencuda::kernels::tpsvtbsv_detail::TbsvSolveBody<cuDoubleComplex>(a, x, n, k, lda, uplo, trans,
                                                                     diag);
}
