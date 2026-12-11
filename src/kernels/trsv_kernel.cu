// OpenCuda · 自写内核 · trsv 三角求解（op(A)·x = b；x 既读（右端 b）既写（解））
//
// 任务：T-cublas-v1-l2-trsv · SA-0124（阶段 3 攻坚难尾首批：trsv 12 符号）
//
// ── 语义（全部 SA-0124 探针钉死，2026-12-11，~/sa0124/probe/ + out/）──────────────
//
//   trsv（uplo, trans, diag, n, A lda, x, incx）—— **无 alpha/beta**（签名同 trmv）：
//     解 op(A)·x = b，b 存于 x（in/out：入参 x=b，出参 x=解）。
//     op(A)(i,j)：trans=N → A(i,j)；T → A(j,i)；C → conj(A(j,i))（共轭转置 A^H）。
//       A(r,c) 存 slot = r + c*lda（列主序，lda ≥ n）。
//     **复数 trans=C = 共轭转置**（sem_C/Z 双解释对照：err_conjH~1e-7 vs noconj~0.3
//       —— 钉死 cuBLAS 用标准 A^H，非「仅转置」；SA-0121 geru 教训的值级对照）。
//       实数 trans=C：共轭=恒等 → 等价转置（sem_S/D trans=C 对照通过）。
//     三角内才有项：uplo=L → 存储下三角（i≥j）有意义；uplo=U → 上三角（i≤j）。
//     diag=UNIT → 对角系数 1（不读存储）；diag=NON_UNIT → 读存储（trans=C 时取共轭）。
//     **前代/回代方向**（op(A) 的三角性决定）：
//       forward（前代，i 升序）⟺ op(A) 下三角 ⟺ (uplo=L∧trans=N) ∨ (uplo=U∧trans≠N)；
//       backward（回代，i 降序）⟺ op(A) 上三角 ⟺ 其余。
//
// ── 奇异/零对角（探针 sing_* 钉死）──────────────────────────────────────────────
//
//   官方对零对角/奇异矩阵：**rc=0（不报错）**，x 含 inf/nan（S/D 实证：零对角 →
//   inf 传播）。trsv 无 info 出参 → 无奇异检测。本内核**朴素除法**自然复刻：
//   零对角 → IEEE 除零 → inf/nan（与官方同）。准入**不**拒奇异（奇异是合法输入，
//   官方也返回 rc=0）；共享套件只断言 rc（inf/nan 值比对无意义，报告 §诚实标注）。
//
// ── 并行与确定性（本文件的核心设计）────────────────────────────────────────────
//
//   三角求解是**串行递推**：x[i] 依赖 x[0..i-1]（前代）或 x[i+1..n-1]（回代）——
//   跨输出有依赖，block-per-output（matvec 模式）会竞态。方案：**单线程顺序替换**
//   （grid=1, block=1；thread 0 跑完整个递推）。
//     * in-place 天然安全：每步先读 x[i]（=b[i]，未覆写）再写 x[i]；读 x[j]（j<i）
//       已是解。单线程无跨线程竞态 → **无需 scratch**（异于 trmv 的两阶段）。
//     * 固定求和序（j 升序/降序逐项减）→ **跨运行逐位自洽**（探针 det_* 5 进程
//       逐位一致；本内核同源确定）。
//     * 复杂度 O(n²) 单线程 —— 性能非目标（§3.3）；observed=0（full_surface 实核，
//       无框架调用）。大 n 慢但正确；n/lda 超 int32 → 准入转发（dim_too_large）。
//   累加：S/C = fp32（朴素顺序；探针裕量 ≥70× rtol=1e-5）；D/Z = fp64（裕量 »1e-10）。
//   复数：re/im 分量序固定（Mul/Add/Sub/Div/Conj 逐分量）→ 确定性。
//
// ── 形参顺序 = 启动器 trsv_launcher.cc 的 kernel_params 顺序（逐字一致）──────────
//   extern "C" 必须（PTX 里是 C 名，cuModuleGetFunction 按 C 名找）。
//   注释风格：只用 // 行注释。
//   grid=(1,1,1), block=(1,1,1)（单线程）—— 启动器保证；内核无 threadIdx 依赖。

#include <cuComplex.h>  // cuComplex（=float2）/ cuDoubleComplex（=double2）

namespace opencuda {
namespace kernels {
namespace trsv_detail {

// ── 标量运算 traits（T = float / double / cuComplex / cuDoubleComplex）──────────
// 复数 = 分量运算（IEEE：除零 → inf/nan 传播 ✓ 奇异语义依赖）。

template <typename T>
__device__ __forceinline__ T TrsvZero() {
  return static_cast<T>(0);
}
template <>
__device__ __forceinline__ cuComplex TrsvZero<cuComplex>() {
  cuComplex z;
  z.x = 0.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrsvZero<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 0.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T TrsvOne() {
  return static_cast<T>(1);
}
template <>
__device__ __forceinline__ cuComplex TrsvOne<cuComplex>() {
  cuComplex z;
  z.x = 1.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrsvOne<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 1.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T TrsvMul(T a, T b) {
  return static_cast<T>(a * b);
}
template <>
__device__ __forceinline__ cuComplex TrsvMul<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrsvMul<cuDoubleComplex>(cuDoubleComplex a,
                                                                     cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}

template <typename T>
__device__ __forceinline__ T TrsvAdd(T a, T b) {
  return static_cast<T>(a + b);
}
template <>
__device__ __forceinline__ cuComplex TrsvAdd<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrsvAdd<cuDoubleComplex>(cuDoubleComplex a,
                                                                     cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}

template <typename T>
__device__ __forceinline__ T TrsvSub(T a, T b) {
  return static_cast<T>(a - b);
}
template <>
__device__ __forceinline__ cuComplex TrsvSub<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x - b.x;
  r.y = a.y - b.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrsvSub<cuDoubleComplex>(cuDoubleComplex a,
                                                                     cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x - b.x;
  r.y = a.y - b.y;
  return r;
}

template <typename T>
__device__ __forceinline__ T TrsvDiv(T a, T b) {
  return static_cast<T>(a / b);
}
template <>
__device__ __forceinline__ cuComplex TrsvDiv<cuComplex>(cuComplex a, cuComplex b) {
  // 复数除法：a/b = a·conj(b)/|b|²（分量序固定 → 确定性）。
  const float denom = b.x * b.x + b.y * b.y;
  cuComplex r;
  r.x = (a.x * b.x + a.y * b.y) / denom;
  r.y = (a.y * b.x - a.x * b.y) / denom;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrsvDiv<cuDoubleComplex>(cuDoubleComplex a,
                                                                     cuDoubleComplex b) {
  const double denom = b.x * b.x + b.y * b.y;
  cuDoubleComplex r;
  r.x = (a.x * b.x + a.y * b.y) / denom;
  r.y = (a.y * b.x - a.x * b.y) / denom;
  return r;
}

// 共轭（实数 = 恒等；复数 = 虚部取反）。trans=C 时对元素取共轭。
template <typename T>
__device__ __forceinline__ T TrsvConj(T v) {
  return v;
}
template <>
__device__ __forceinline__ cuComplex TrsvConj<cuComplex>(cuComplex v) {
  cuComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex TrsvConj<cuDoubleComplex>(cuDoubleComplex v) {
  cuDoubleComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}

// ── trsv 主体（单线程顺序前代/回代；x 既读既写 —— in-place 安全）───────────────
// uplo：0 = LOWER；1 = UPPER。trans：0 = N；1 = T；2 = C（共轭转置）。
// diag：0 = NON_UNIT（对角读存储）；1 = UNIT（对角系数 1，不读存储）。
// 方向：forward ⟺ (uplo=L∧trans=N) ∨ (uplo=U∧trans≠N)（op(A) 下三角）。

// op(A)(i,j) 的存储元素：trans=N → A(i,j)=a[i+j*lda]；T/C → A(j,i)=a[j+i*lda]；
// trans=C 再取共轭（实数共轭=恒等）。三角内才有项（替换的索引范围天然保证）。
template <typename T>
__device__ __forceinline__ T TrsvElement(const T* a, int lda, int trans, int i, int j) {
  const int r = (trans == 0) ? i : j;
  const int c = (trans == 0) ? j : i;
  T v = a[(size_t)r + (size_t)c * lda];
  if (trans == 2) {
    v = TrsvConj<T>(v);
  }
  return v;
}

template <typename T>
__device__ __forceinline__ void TrsvSolveBody(const T* a, T* x, int n, int lda, int uplo,
                                              int trans, int diag) {
  const bool forward = (uplo == 0 && trans == 0) || (uplo == 1 && trans != 0);
  if (forward) {
    // 前代：i 升序；x[i] 依赖 x[0..i-1]（已解）。先读 x[i]（=b[i]）后写。
    for (int i = 0; i < n; ++i) {
      T sum = x[i];  // b[i]（in-place：写前先读）
      for (int j = 0; j < i; ++j) {
        sum = TrsvSub<T>(sum, TrsvMul<T>(TrsvElement<T>(a, lda, trans, i, j), x[j]));
      }
      const T d = (diag == 1) ? TrsvOne<T>() : TrsvElement<T>(a, lda, trans, i, i);
      x[i] = TrsvDiv<T>(sum, d);
    }
  } else {
    // 回代：i 降序；x[i] 依赖 x[i+1..n-1]（已解）。先读 x[i]（=b[i]）后写。
    for (int i = n - 1; i >= 0; --i) {
      T sum = x[i];  // b[i]
      for (int j = i + 1; j < n; ++j) {
        sum = TrsvSub<T>(sum, TrsvMul<T>(TrsvElement<T>(a, lda, trans, i, j), x[j]));
      }
      const T d = (diag == 1) ? TrsvOne<T>() : TrsvElement<T>(a, lda, trans, i, i);
      x[i] = TrsvDiv<T>(sum, d);
    }
  }
}

}  // namespace trsv_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（4 个 = 4 类型）。形参顺序 = 启动器 kernel_params。
// grid=(1,1,1), block=(1,1,1)（单线程顺序替换 —— 启动器保证；内核无 threadIdx）。
// ════════════════════════════════════════════════════════════════════════════

// ── trsv solve（7 形参：a, x, n, lda, uplo, trans, diag）──
extern "C" __global__ void trsv_solve_f32(const float* a, float* x, int n, int lda, int uplo,
                                          int trans, int diag) {
  opencuda::kernels::trsv_detail::TrsvSolveBody<float>(a, x, n, lda, uplo, trans, diag);
}
extern "C" __global__ void trsv_solve_f64(const double* a, double* x, int n, int lda, int uplo,
                                          int trans, int diag) {
  opencuda::kernels::trsv_detail::TrsvSolveBody<double>(a, x, n, lda, uplo, trans, diag);
}
extern "C" __global__ void trsv_solve_c32(const cuComplex* a, cuComplex* x, int n, int lda, int uplo,
                                          int trans, int diag) {
  opencuda::kernels::trsv_detail::TrsvSolveBody<cuComplex>(a, x, n, lda, uplo, trans, diag);
}
extern "C" __global__ void trsv_solve_z64(const cuDoubleComplex* a, cuDoubleComplex* x, int n,
                                          int lda, int uplo, int trans, int diag) {
  opencuda::kernels::trsv_detail::TrsvSolveBody<cuDoubleComplex>(a, x, n, lda, uplo, trans, diag);
}
