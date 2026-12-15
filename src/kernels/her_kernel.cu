// OpenCuda · 自写内核 · her 族 Hermitian rank-update（her/her2/her2k/herk/herkx；
// **仅 C/Z 复数型** —— her/her2 原地更新 A；her2k/herk/herkx 写 C 的 uplo 三角）
//
// 任务：T-cublas-v1-l3-her · SA-0132（阶段 3 批 8：her 族 32 符号 W→T）
//
// ── 语义（全部 SA-0132 探针钉死，2026-12-15，~/sa0132/probe/ + out/）──────────────
//
//   **公式（hsem/h2sem/h2ksem/hksem/hkxsem 假设网格钉死 —— Z 逐位 / C fp 噪声）**：
//   her：  A(uplo) += α·x_i·conj(x_j)          —— α **real**（头文件 float*/double*
//           实核；conj 在 j 因子 = 标准 HER；h0 命中 Z 6.1e-17，h1(conj i)/h2/h3
//           (无共轭) 全不中 1.9e-4/2.1e-2）。**无 β**；原地。
//   her2： A(uplo) += α·x_i·conj(y_j) + conj(α)·y_i·conj(x_j)
//           —— α **complex**（cuComplex*；two=0 标准双项命中 e=0.0 逐位 ×2T，
//           单项/无 conj(α)/共轭互换变体全不中 6e-3..1.2e-2）。**无 β**；原地。
//           **累加序 = 参照序**（t1=α·(x_i·conj(y_j))；t2=conj(α)·(y_i·conj(x_j))；
//           acc=t1+t2；v=dst+acc —— h2sem Z e=0.0 逐位命中的关联序）。
//   her2k：C(uplo) = α·op(A)·op(B)ᴴ + conj(α)·op(B)·op(A)ᴴ + β·C
//           —— α complex、**β real**（float*/double*）。trans=N → op(A)=A（n×k）；
//           **trans=C ≡ T → 共轭 camp**（op(A)(i,l) = conj(A[l+i·lda])，存储 k×n；
//           h2ksem Z 逐位 1.0e-16；TN 不共轭变体不中 2.5e-2；**hkt 探针：T 接受
//           且 T≡C 逐位**）。双项序：acc1/acc2 分离累加（先 AB 项后 BA 项按 l 序）。
//   herk： C(uplo) = α·op(A)·op(A)ᴴ + β·C —— α/β **real**。trans=N → A·Aᴴ
//           （conj j 因子；hksem Z 逐位 3.2e-17）；trans=C → Aᴴ·A（**共轭 camp**
//           —— hksem Z 逐位 3.2e-17；TN 不共轭 8.6e-6 不中）。**≠ syrk 族
//           trans=C≡T 无共轭**（SA-0129）—— 逐族独立探针钉死，勿外推。
//   herkx：C(uplo) = α·op(A)·op(B)ᴴ + β·C —— α complex、β real。**单项**（two-term
//           变体不中 6.2e-2；hkxsem Z 逐位 4.6e-17 trans=N / 5.6e-17 trans=C）。
//           结果一般非 Hermitian（同 syrkx「对称性由调用方保证」），uplo 仍只写
//           单三角（otherUntouched=1 ×全 op）。
//
//   **对角虚部模型（本批核心 —— hsem/hdiag/htol 三重钉死）**：
//   - α≠0：out(tri) = α·acc [+ β·C 若 β≠0]，**对角 (i==j) 虚部强制 := +0.0**
//     （bitwise +0 —— DiagImClass bits==0 钉死）。**即使数学对角非实也强制**
//     （hdiag_C_hkx_nonreal：数学 (2,-2) → 官方 (2,0)）；**β·C 的对角 im 也被
//     清零**（hksem：β=0.7、C 对角 im=777 → 输出 im=0；htol 全矩阵确认对角 re
//     含 β·Re(C)）。
//   - α==0（精确零；复数 = 两分量皆零；-0.0 == 0）：
//     - her/her2（无 β）：**A 完全不动**（x/y 不读 —— a0xnan：x=NaN 输出仍不变；
//       a0sent/aneg0 同）。
//     - 矩阵 op：β==0 → **写零**（C 不读 —— a0b0cnan：C=NaN → 0；沿 syrk 先例）；
//       β≠0 → **out(tri) = β·C 原样（对角 im 保留！）**（hab a0_b1 unchanged=10
//       ×3 op；hdiag breal：C_ii=(5,777) → (5,777)）。
//   - α=NaN → 朴素 NaN 传播（anan：nan=10 —— NaN != 0 → 计算路径）。
//
//   **β 状态机（hab ×3 矩阵 op ×2T 钉死）**：β 项存在 ⟺ β ≠ 精确零（**NaN → 存在
//   → 朴素 NaN 传播** —— ⚠ β 是实标量但矩阵复数 → 分支跟**矩阵元素类型**（复数
//   朴素），不跟 β 存储类型）。β==0 → C 不读（b0cnan：C=NaN → 有限）。
//   inf → 存在（inf·C 朴素）。
//
//   **三角写入（全 op otherUntouched=1 ×2T 钉死）**：只写 uplo 三角（L：i≥j；
//   U：i≤j）；另一三角不读不写不动（BLAS 单三角语义 —— syrk 先例重验命中）。
//   **padding（hpad 哨兵探针 ×10 钉死）**：lda/ldb/ldc > 最小 → padding 不读不写
//   （哨兵 777 字节级保留）。
//
//   **incx/incy（hinc 钉死）**：≥1 标准 stride x[i·incx]（e=0.0 逐位 ×4）；
//   0/负 → family 层准入转发（incx=0 官方 rc=7 XERBLA param 5；负值官方接受但
//   读取模式非朴素 —— 不本地复刻）。
//
//   **混叠（halias 钉死）**：矩阵 op C==A/C==B → 官方 rc=0 **静默损坏**（e=1.0）
//   → family 层混叠转发（忠实官方含其 bug）；her/her2 x⊂A 重叠 → 官方计算正确
//   （e=0.0）但本内核「一线程一输出元素」在重叠下读写竞态 → family 层**范围重叠
//   检测转发**。x==y（同只读源）安全不拒。
//
// ── syrk_kernel 复用复核（任务书 §首 ⚠ 第 11 次纠正记录）─────────────────────────
//
//   PM 预判「syrk_kernel 扩展候选（共轭语义 + Hermitian 对角虚部归零）」。
//   **复核结论 = 独立实现**（三选一授权中的「独立」），理由：
//   ① her/her2 是**向量 rank-update + 原地 A**（incx/incy、无 β、无独立 C）——
//      SyrkProblem（矩阵 a/b/c + 矩阵类型 T 的 alpha/beta）不可表达；
//   ② **标量类型异构**：her/herk/Ex 的 α 是 real（float/double）而矩阵是复数 ——
//      syrk 内核 alpha 按矩阵类型 T 传值，类型系统不合；
//   ③ **共轭语义**：trans=C ≡ T = 共轭 camp（本族）vs syrk 无共轭（SA-0129 钉死）
//      —— syrk 内核无 Conj trait，扩展 = 改既有内核（红线禁止）；
//   ④ **对角 im 强制 + α==0 短路 passthrough**（breal (5,777)→(5,777)）是 syrk
//      内核没有的状态机面；
//   ⑤ her2k 双项带 conj(α) 第二项 —— syrk syr2k 双项无 conj(α)。
//   既有内核/启动器/实现文件零改动（syrk/trmm/symmhemm/lu_batched/trsv/gemm/
//   dgmmgeam 族全部只读）。结构模式（一元素一线程 grid-stride/固定序/PTX 内嵌）
//   沿 syrk_kernel.cu。
//
// ── 并行与确定性 ─────────────────────────────────────────────────────────────────
//
//   一输出元素一线程 grid-stride（total = n·n；C(i,j)/A(i,j) 只被拥有它的线程
//   读写 → 无竞态、无 scratch）。每元素固定序累加（l = 0..k-1；her2k 双项
//   acc1/acc2 分离、按 l 序交错入累加器 —— 与参照同序）→ 跨运行逐位自洽。
//   her/her2 原地：x/y 只读、A 逐元素先读后写同线程 → 安全（x⊂A 重叠由 family
//   层转发挡掉）。
//   累加：C = fp32（朴素顺序）；Z = fp64（re/im 分量序固定 → 确定性）。
//   n·n ≤ INT32_MAX 由 family 准入保证（C 跨度检查）→ int 索引安全。
//
// ── 形参顺序 = 启动器 her_launcher.cc 的 kernel_params 顺序（逐字一致）────────────
//   extern "C" 必须（PTX 里是 C 名，cuModuleGetFunction 按 C 名找）。
//   注释风格：只用 // 行注释。grid-stride：grid=min(ceil(n·n/256), 65535) block=256。

#include <cuComplex.h>  // cuComplex（=float2）/ cuDoubleComplex（=double2）

namespace opencuda {
namespace kernels {
namespace her_detail {

// ── 标量运算 traits（T = cuComplex / cuDoubleComplex）──────────────────────────
// 模式沿 syrk_kernel.cu（独立 traits —— 不改既有内核件）。
// ⚠ 本族**有共轭**（trans=C ≡ T = 共轭 camp + 公式 conj 在 j 因子/第二项
// conj(α)）—— 与 syrk 不同。

template <typename T>
__device__ __forceinline__ T HkZero() {
  return static_cast<T>(0);
}
template <>
__device__ __forceinline__ cuComplex HkZero<cuComplex>() {
  cuComplex z;
  z.x = 0.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex HkZero<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 0.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T HkMul(T a, T b) {
  return static_cast<T>(a * b);
}
template <>
__device__ __forceinline__ cuComplex HkMul<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex HkMul<cuDoubleComplex>(cuDoubleComplex a,
                                                                   cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}

template <typename T>
__device__ __forceinline__ T HkAdd(T a, T b) {
  return static_cast<T>(a + b);
}
template <>
__device__ __forceinline__ cuComplex HkAdd<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex HkAdd<cuDoubleComplex>(cuDoubleComplex a,
                                                                   cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}

template <typename T>
__device__ __forceinline__ T HkConj(T a) {
  return a;
}
template <>
__device__ __forceinline__ cuComplex HkConj<cuComplex>(cuComplex a) {
  cuComplex r;
  r.x = a.x;
  r.y = -a.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex HkConj<cuDoubleComplex>(cuDoubleComplex a) {
  cuDoubleComplex r;
  r.x = a.x;
  r.y = -a.y;
  return r;
}

// 复数精确零判别（α==0 短路 —— 两分量皆零；-0.0 == 0 IEEE；(0,NaN) → false →
// 计算路径朴素传播 —— aim5nan 钉死）。
template <typename T>
__device__ __forceinline__ bool HkIsZero(T v) {
  return v == static_cast<T>(0);
}
template <>
__device__ __forceinline__ bool HkIsZero<cuComplex>(cuComplex v) {
  return v.x == 0.0f && v.y == 0.0f;
}
template <>
__device__ __forceinline__ bool HkIsZero<cuDoubleComplex>(cuDoubleComplex v) {
  return v.x == 0.0 && v.y == 0.0;
}

// real 标量精确零（her/herk/Ex 的 α；**全矩阵 op 的 β 都是 real**）。
// NaN != 0 → false（β=NaN → 项存在 → 朴素传播 —— hab bnan 钉死）。
__device__ __forceinline__ bool HkRealIsZero(float v) { return v == 0.0f; }
__device__ __forceinline__ bool HkRealIsZero(double v) { return v == 0.0; }

// real 标量 × 复数（her/herk/Ex 的 α real；矩阵 op 的 β real）。
// T 与 RA 配对实例化（cuComplex↔float / cuDoubleComplex↔double）。
template <typename T, typename RA>
__device__ __forceinline__ T HkMulReal(T a, RA s);
template <>
__device__ __forceinline__ cuComplex HkMulReal<cuComplex, float>(cuComplex a, float s) {
  cuComplex r;
  r.x = a.x * s;
  r.y = a.y * s;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex HkMulReal<cuDoubleComplex, double>(
    cuDoubleComplex a, double s) {
  cuDoubleComplex r;
  r.x = a.x * s;
  r.y = a.y * s;
  return r;
}

// 对角 im 强制 +0.0（bitwise 正零 —— DiagImClass bits==0 钉死；非 -0.0/NaN）。
template <typename T>
__device__ __forceinline__ void HkForceDiagReal(T* v);
template <>
__device__ __forceinline__ void HkForceDiagReal<cuComplex>(cuComplex* v) {
  v->y = 0.0f;
}
template <>
__device__ __forceinline__ void HkForceDiagReal<cuDoubleComplex>(cuDoubleComplex* v) {
  v->y = 0.0;
}

// ── op(A)/op(B) 元素访问（trans 归一后 0=N / 1=共轭转置）────────────────────────
//   trans=N（0）：op(i,l) = X(i + l*ld)（X 存 lda×k，lda≥n）；
//   trans=1（T/C —— 共轭 camp 钉死）：op(i,l) = conj(X(l + i*ld))（X 存 lda×n，
//   lda≥k）。列主序：X(r,c) 存 slot = r + c*ld。
template <typename T>
__device__ __forceinline__ T HkOp(const T* x, int ld, int trans, int i, int l) {
  if (trans == 0) {
    return x[(size_t)i + (size_t)l * ld];
  }
  return HkConj<T>(x[(size_t)l + (size_t)i * ld]);
}

}  // namespace her_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（10 个 = 5 op × 2 类型；形参顺序 = 启动器 kernel_params）。
// ════════════════════════════════════════════════════════════════════════════

// ── her（rank-1；原地 A；α real；无 β）──────────────────────────────────────────
// α==0 → A 不动（x 不读 —— a0xnan 钉死）。α≠0 → A(tri) += α·x_i·conj(x_j)，
// 对角 im := +0。
#define HK_DEFINE_HER(SUF, T, RA)                                                          \
  extern "C" __global__ void herupd_##SUF(const T* x, int incx, RA alpha, int n, int lda,  \
                                          T* A, int uplo) {                                \
    namespace hd = opencuda::kernels::her_detail;                                          \
    const int total = n * n;                                                               \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                                 \
    const int stride = gridDim.x * blockDim.x;                                             \
    if (hd::HkRealIsZero(alpha)) return; /* α==0 → A 不动（x 不读） */                     \
    for (int idx = tid; idx < total; idx += stride) {                                      \
      const int i = idx % n;                                                               \
      const int j = idx / n;                                                               \
      if ((uplo == 0) ? (i >= j) : (i <= j)) {                                             \
        const T xi = x[(size_t)i * incx];                                                  \
        const T xj = x[(size_t)j * incx];                                                  \
        T& dst = A[(size_t)i + (size_t)j * lda];                                           \
        T v = hd::HkAdd<T>(dst, hd::HkMulReal<T, RA>(hd::HkMul<T>(xi, hd::HkConj<T>(xj)), \
                                                     alpha));                              \
        if (i == j) hd::HkForceDiagReal<T>(&v);                                            \
        dst = v;                                                                           \
      }                                                                                    \
    }                                                                                      \
  }

HK_DEFINE_HER(c32, cuComplex, float)
HK_DEFINE_HER(z64, cuDoubleComplex, double)
#undef HK_DEFINE_HER

// ── her2（rank-2；原地 A；α complex；无 β）──────────────────────────────────────
// α==0（两分量皆零）→ A 不动。α≠0 → A(tri) += α·x_i·conj(y_j) +
// conj(α)·y_i·conj(x_j)（**参照同序**：t1/t2 分离 → acc=t1+t2 → v=dst+acc ——
// h2sem Z e=0.0 逐位），对角 im := +0。
#define HK_DEFINE_HER2(SUF, T, RA)                                                         \
  extern "C" __global__ void her2upd_##SUF(const T* x, int incx, const T* y, int incy,     \
                                           T alpha, int n, int lda, T* A, int uplo) {      \
    namespace hd = opencuda::kernels::her_detail;                                          \
    const int total = n * n;                                                               \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                                 \
    const int stride = gridDim.x * blockDim.x;                                             \
    if (hd::HkIsZero<T>(alpha)) return; /* α==0 → A 不动（x/y 不读） */                    \
    for (int idx = tid; idx < total; idx += stride) {                                      \
      const int i = idx % n;                                                               \
      const int j = idx / n;                                                               \
      if ((uplo == 0) ? (i >= j) : (i <= j)) {                                             \
        const T xi = x[(size_t)i * incx];                                                  \
        const T xj = x[(size_t)j * incx];                                                  \
        const T yi = y[(size_t)i * incy];                                                  \
        const T yj = y[(size_t)j * incy];                                                  \
        const T t1 = hd::HkMul<T>(alpha, hd::HkMul<T>(xi, hd::HkConj<T>(yj)));             \
        const T t2 = hd::HkMul<T>(hd::HkConj<T>(alpha),                                    \
                                  hd::HkMul<T>(yi, hd::HkConj<T>(xj)));                    \
        const T acc = hd::HkAdd<T>(t1, t2);                                                \
        T v = hd::HkAdd<T>(A[(size_t)i + (size_t)j * lda], acc);                           \
        if (i == j) hd::HkForceDiagReal<T>(&v);                                            \
        A[(size_t)i + (size_t)j * lda] = v;                                                \
      }                                                                                    \
    }                                                                                      \
  }

HK_DEFINE_HER2(c32, cuComplex, float)
HK_DEFINE_HER2(z64, cuDoubleComplex, double)
#undef HK_DEFINE_HER2

// ── her2k（矩阵；α complex；β real）─────────────────────────────────────────────
// α==0：β==0 → 写零（C 不读）；β≠0 → out(tri) = β·C 原样（**对角 im 保留** ——
// hdiag breal 钉死）。α≠0：C(tri) = α·acc1 + conj(α)·acc2 [+ β·C 若 β≠0]，
// 对角 im := +0。acc1/acc2 分离累加（与参照同序）。
#define HK_DEFINE_HER2K(SUF, T, RA)                                                        \
  extern "C" __global__ void her2kupd_##SUF(const T* A, int lda, const T* B, int ldb,      \
                                            T alpha, RA beta, int n, int k, int trans,     \
                                            int uplo, T* C, int ldc) {                     \
    namespace hd = opencuda::kernels::her_detail;                                          \
    const int total = n * n;                                                               \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                                 \
    const int stride = gridDim.x * blockDim.x;                                             \
    if (hd::HkIsZero<T>(alpha)) {                                                          \
      if (hd::HkRealIsZero(beta)) {                                                        \
        for (int idx = tid; idx < total; idx += stride) {                                  \
          const int i = idx % n;                                                           \
          const int j = idx / n;                                                           \
          if ((uplo == 0) ? (i >= j) : (i <= j))                                           \
            C[(size_t)i + (size_t)j * ldc] = hd::HkZero<T>();                              \
        }                                                                                  \
        return;                                                                            \
      }                                                                                    \
      for (int idx = tid; idx < total; idx += stride) {                                    \
        const int i = idx % n;                                                             \
        const int j = idx / n;                                                             \
        if ((uplo == 0) ? (i >= j) : (i <= j)) {                                           \
          T& dst = C[(size_t)i + (size_t)j * ldc];                                         \
          dst = hd::HkMulReal<T, RA>(dst, beta); /* β·C 原样（对角 im 保留） */             \
        }                                                                                  \
      }                                                                                   \
      return;                                                                              \
    }                                                                                      \
    for (int idx = tid; idx < total; idx += stride) {                                      \
      const int i = idx % n;                                                               \
      const int j = idx / n;                                                               \
      if ((uplo == 0) ? (i >= j) : (i <= j)) {                                             \
        T acc1 = hd::HkZero<T>();                                                          \
        T acc2 = hd::HkZero<T>();                                                          \
        for (int l = 0; l < k; ++l) {                                                      \
          const T ai = hd::HkOp<T>(A, lda, trans, i, l);                                   \
          const T bj = hd::HkOp<T>(B, ldb, trans, j, l);                                   \
          acc1 = hd::HkAdd<T>(acc1, hd::HkMul<T>(ai, hd::HkConj<T>(bj)));                  \
          const T bi = hd::HkOp<T>(B, ldb, trans, i, l);                                   \
          const T aj = hd::HkOp<T>(A, lda, trans, j, l);                                   \
          acc2 = hd::HkAdd<T>(acc2, hd::HkMul<T>(bi, hd::HkConj<T>(aj)));                  \
        }                                                                                  \
        T v = hd::HkMul<T>(alpha, acc1);                                                   \
        v = hd::HkAdd<T>(v, hd::HkMul<T>(hd::HkConj<T>(alpha), acc2));                     \
        if (!hd::HkRealIsZero(beta)) {                                                     \
          const T dst0 = C[(size_t)i + (size_t)j * ldc];                                   \
          v = hd::HkAdd<T>(v, hd::HkMulReal<T, RA>(dst0, beta));                           \
        }                                                                                  \
        if (i == j) hd::HkForceDiagReal<T>(&v);                                            \
        C[(size_t)i + (size_t)j * ldc] = v;                                                \
      }                                                                                    \
    }                                                                                      \
  }

HK_DEFINE_HER2K(c32, cuComplex, float)
HK_DEFINE_HER2K(z64, cuDoubleComplex, double)
#undef HK_DEFINE_HER2K

// ── herk（矩阵单操作数；α/β real）───────────────────────────────────────────────
// α==0：同 her2k 规则。α≠0：C(tri) = α·Σ opA(i,l)·conj(opA(j,l)) [+ β·C]，
// 对角 im := +0。
#define HK_DEFINE_HERK(SUF, T, RA)                                                         \
  extern "C" __global__ void herkupd_##SUF(const T* A, int lda, RA alpha, RA beta, int n,  \
                                           int k, int trans, int uplo, T* C, int ldc) {    \
    namespace hd = opencuda::kernels::her_detail;                                          \
    const int total = n * n;                                                               \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                                 \
    const int stride = gridDim.x * blockDim.x;                                             \
    if (hd::HkRealIsZero(alpha)) {                                                         \
      if (hd::HkRealIsZero(beta)) {                                                        \
        for (int idx = tid; idx < total; idx += stride) {                                  \
          const int i = idx % n;                                                           \
          const int j = idx / n;                                                           \
          if ((uplo == 0) ? (i >= j) : (i <= j))                                           \
            C[(size_t)i + (size_t)j * ldc] = hd::HkZero<T>();                              \
        }                                                                                  \
        return;                                                                            \
      }                                                                                    \
      for (int idx = tid; idx < total; idx += stride) {                                    \
        const int i = idx % n;                                                             \
        const int j = idx / n;                                                             \
        if ((uplo == 0) ? (i >= j) : (i <= j)) {                                           \
          T& dst = C[(size_t)i + (size_t)j * ldc];                                         \
          dst = hd::HkMulReal<T, RA>(dst, beta);                                           \
        }                                                                                  \
      }                                                                                   \
      return;                                                                              \
    }                                                                                      \
    for (int idx = tid; idx < total; idx += stride) {                                      \
      const int i = idx % n;                                                               \
      const int j = idx / n;                                                               \
      if ((uplo == 0) ? (i >= j) : (i <= j)) {                                             \
        T acc = hd::HkZero<T>();                                                           \
        for (int l = 0; l < k; ++l) {                                                      \
          const T ai = hd::HkOp<T>(A, lda, trans, i, l);                                   \
          const T aj = hd::HkOp<T>(A, lda, trans, j, l);                                   \
          acc = hd::HkAdd<T>(acc, hd::HkMul<T>(ai, hd::HkConj<T>(aj)));                    \
        }                                                                                  \
        T v = hd::HkMulReal<T, RA>(acc, alpha);                                            \
        if (!hd::HkRealIsZero(beta)) {                                                     \
          const T dst0 = C[(size_t)i + (size_t)j * ldc];                                   \
          v = hd::HkAdd<T>(v, hd::HkMulReal<T, RA>(dst0, beta));                           \
        }                                                                                  \
        if (i == j) hd::HkForceDiagReal<T>(&v);                                            \
        C[(size_t)i + (size_t)j * ldc] = v;                                                \
      }                                                                                    \
    }                                                                                      \
  }

HK_DEFINE_HERK(c32, cuComplex, float)
HK_DEFINE_HERK(z64, cuDoubleComplex, double)
#undef HK_DEFINE_HERK

// ── herkx（矩阵双操作数单项；α complex；β real）─────────────────────────────────
// α==0：同 her2k 规则。α≠0：C(tri) = α·Σ opA(i,l)·conj(opB(j,l)) [+ β·C]，
// 对角 im := +0（**即使数学对角非实 —— hdiag nonreal 钉死**）。
#define HK_DEFINE_HERKX(SUF, T, RA)                                                        \
  extern "C" __global__ void herkxupd_##SUF(const T* A, int lda, const T* B, int ldb,      \
                                            T alpha, RA beta, int n, int k, int trans,     \
                                            int uplo, T* C, int ldc) {                     \
    namespace hd = opencuda::kernels::her_detail;                                          \
    const int total = n * n;                                                               \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                                 \
    const int stride = gridDim.x * blockDim.x;                                             \
    if (hd::HkIsZero<T>(alpha)) {                                                          \
      if (hd::HkRealIsZero(beta)) {                                                        \
        for (int idx = tid; idx < total; idx += stride) {                                  \
          const int i = idx % n;                                                           \
          const int j = idx / n;                                                           \
          if ((uplo == 0) ? (i >= j) : (i <= j))                                           \
            C[(size_t)i + (size_t)j * ldc] = hd::HkZero<T>();                              \
        }                                                                                  \
        return;                                                                            \
      }                                                                                    \
      for (int idx = tid; idx < total; idx += stride) {                                    \
        const int i = idx % n;                                                             \
        const int j = idx / n;                                                             \
        if ((uplo == 0) ? (i >= j) : (i <= j)) {                                           \
          T& dst = C[(size_t)i + (size_t)j * ldc];                                         \
          dst = hd::HkMulReal<T, RA>(dst, beta);                                           \
        }                                                                                  \
      }                                                                                   \
      return;                                                                              \
    }                                                                                      \
    for (int idx = tid; idx < total; idx += stride) {                                      \
      const int i = idx % n;                                                               \
      const int j = idx / n;                                                               \
      if ((uplo == 0) ? (i >= j) : (i <= j)) {                                             \
        T acc = hd::HkZero<T>();                                                           \
        for (int l = 0; l < k; ++l) {                                                      \
          const T ai = hd::HkOp<T>(A, lda, trans, i, l);                                   \
          const T bj = hd::HkOp<T>(B, ldb, trans, j, l);                                   \
          acc = hd::HkAdd<T>(acc, hd::HkMul<T>(ai, hd::HkConj<T>(bj)));                    \
        }                                                                                  \
        T v = hd::HkMul<T>(alpha, acc);                                                    \
        if (!hd::HkRealIsZero(beta)) {                                                     \
          const T dst0 = C[(size_t)i + (size_t)j * ldc];                                   \
          v = hd::HkAdd<T>(v, hd::HkMulReal<T, RA>(dst0, beta));                           \
        }                                                                                  \
        if (i == j) hd::HkForceDiagReal<T>(&v);                                            \
        C[(size_t)i + (size_t)j * ldc] = v;                                                \
      }                                                                                    \
    }                                                                                      \
  }

HK_DEFINE_HERKX(c32, cuComplex, float)
HK_DEFINE_HERKX(z64, cuDoubleComplex, double)
#undef HK_DEFINE_HERKX