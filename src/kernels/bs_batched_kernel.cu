// OpenCuda · 自写内核 · batched solvers（geqrf/gels/matinv Batched · Householder QR + LU 求逆）
//
// 任务：T-cublas-v1-l3-batched-solvers · SA-0133（阶段 3 批 9：12 符号 = 10 T + 2 EP）
//
// ── 本文件覆盖的入口（10 个 = geqrf S/D + gels ×4 + matinv ×4）──────────────────
//
//   **geqrf C/Z = EP（转发，无强定义）** —— 复数 Householder 约定未完全钉死：
//   官方 step0 = kRealSignBeta（cplx_22 beta/tau/v 三要素逐位匹配）但 step≥1 与两种
//   候选约定都分歧（cplx_33 dRS 1e-3..O(1)）+ 跳步 tau 行为 2×2/3×3 不一致
//   （~/sa0133/out/ + micro3 cplx_22/cplx_33_dd）。值级无法忠实复现 → EP（证据链在报告）。
//   **geqrf 实数（S/D）= 本地**：约定 = LAPACK（beta = -sign(alpha)·r，sign(0)=+1；
//   xnorm2==0 → 跳过：tau=0、列不动、**不翻号**）—— htol_S 2.4e-7 / htol_D 4.4e-16 /
//   d42_exact（tall 真 batch=2）2.2e-16 / pad_exact（lda>m）0.0 + NaN padding 逐位保留 /
//   zerocol（零列 → tau=0 列不动）全过（~/sa0133/out/ + micro4）。
//   **m < n（wide）官方堆损坏崩溃**（geqrf_S_24 abort，隔离探针）→ family 准入转发（忠实）。
//
// ── gels（4 类型全本地）─────────────────────────────────────────────────────────
//   解 = 真最小二乘 min‖CX−A·X‖（官方 sol_err 全 fp 档：S 5.1e-8 / D 5.6e-17 /
//   C 1.4e-7 / Z 8.3e-17；一致系统精确解 [1,1]；htol 全过）—— 最小二乘解唯一
//   （满秩）→ **与 QR 约定无关** → 复数解也匹配官方。
//   A_after = QR 因子（R 上三角 + v 下三角）：实数与官方逐位/容差匹配；
//   **复数 A_after 与官方约定分歧**（step≥1，同 geqrf C/Z EP 原因）→ 申报差异面。
//   devInfo：R(i,i)==0（精确零）→ devInfo=i+1（1-based）；否则 0 —— 官方 zero_col
//   devinfo=2 / sing_dup（近奇异 fp 非精确零）devinfo=0 双证。
//   C 尾行（n..m-1）= Q^H·B 对应行（官方尾行被改写非原样非清零 —— gels_tall_A 实证；
//   我们的 in-place 反射施加自然产生 Q^H·B 尾行）。
//   **nrhs=0 官方段错误**（gels_nrhs0 exit=139，隔离）→ family 准入转发（忠实）。
//   **m<n / trans≠N 官方 rc=15 NOT_SUPPORTED** → family 准入转发。
//
// ── matinv（4 类型全本地）────────────────────────────────────────────────────────
//   ≟ getri∘getrf 值级判别：matinv ≡ getri(getrf(A)) 数学相等（maxdiff 1.1e-16 fp64 /
//   非逐位 —— minv_chain）→ 本地 = 部分主元 LU（第一最大 |a|，平手取第一，镜像 getrf）
//   + Method-B 逐列求逆（SA-0125 getri 同款）。**A 只读**（官方 A_survives=1）→
//   栈上 LU 副本（n≤32 准入保证；Z 型 16KB 局部存储 —— 正确性优先，性能非目标 §3.3）。
//   info = 设备数组[batchSize]（getrf 风格：第一零主元列 k → info=k+1 1-based，停止分解）。
//   **奇异 Ainv 值 = 文档未指定面**（官方有限值 [.., 0,0,1]-ish ≠ getri 的 inf/nan；
//   我们 = 朴素除零结果）→ 申报：奇异只比 rc+info，不比 Ainv 值。
//   **n>32 官方 rc=7**（minv_n33 实证；文档「doesn't work if n>32」）→ family 准入转发。
//
// ── 容差（探针标定，逐操作）──────────────────────────────────────────────────────
//   geqrf：fp32 ≤2.4e-7 / fp64 ≤4.4e-16 → rtol 1e-5 / 1e-10（≥41× / »1e5×）。
//   gels（解）：fp32 ≤1.4e-7 / fp64 ≤8.3e-17 → rtol 1e-5 / 1e-10（≥70×）。
//   matinv：fp32 ≤7.0e-8 / fp64 ≤1.2e-16 → rtol 1e-5 / 1e-10（≥140×）。
//   不追求 bitwise（§7.3）；复数对照必须容差（SA-0118 坑#2）。
//
// ── 并行与确定性 ───────────────────────────────────────────────────────────────
//   一矩阵一线程 grid-stride（矩阵间并行；矩阵内串行递推 —— SA-0124 坑#6）。
//   固定求和序 → 跨运行逐位自洽（geqrf_det bitwise_same=1）。
//
// ── 形参顺序 = 启动器 bs_batched_launcher.cc 的 kernel_params 顺序（逐字一致）──────
//   extern "C" 必须（PTX 里是 C 名）。注释只用 // 行注释。

#include <cuComplex.h>  // cuComplex（=float2）/ cuDoubleComplex（=double2）
#include <cmath>        // std::sqrt（device 代码 nvcc 支持）

namespace opencuda {
namespace kernels {
namespace bs_detail {

// ── 标量运算 traits（T = float / double / cuComplex / cuDoubleComplex）──────────
// 复数 = 分量运算（IEEE：除零 → inf/nan 传播 ✓ 奇异语义依赖）。
// （形态沿 lu_batched_kernel.cu 的 luqr_detail —— 只读参照，不改它；新命名空间独立一份。）

template <typename T>
__device__ __forceinline__ T BsZero() {
  return static_cast<T>(0);
}
template <>
__device__ __forceinline__ cuComplex BsZero<cuComplex>() {
  cuComplex z;
  z.x = 0.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex BsZero<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 0.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T BsOne() {
  return static_cast<T>(1);
}
template <>
__device__ __forceinline__ cuComplex BsOne<cuComplex>() {
  cuComplex z;
  z.x = 1.0f;
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex BsOne<cuDoubleComplex>() {
  cuDoubleComplex z;
  z.x = 1.0;
  z.y = 0.0;
  return z;
}

template <typename T>
__device__ __forceinline__ T BsMul(T a, T b) {
  return static_cast<T>(a * b);
}
template <>
__device__ __forceinline__ cuComplex BsMul<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex BsMul<cuDoubleComplex>(cuDoubleComplex a,
                                                                  cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}

template <typename T>
__device__ __forceinline__ T BsAdd(T a, T b) {
  return static_cast<T>(a + b);
}
template <>
__device__ __forceinline__ cuComplex BsAdd<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex BsAdd<cuDoubleComplex>(cuDoubleComplex a,
                                                                  cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}

template <typename T>
__device__ __forceinline__ T BsSub(T a, T b) {
  return static_cast<T>(a - b);
}
template <>
__device__ __forceinline__ cuComplex BsSub<cuComplex>(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x - b.x;
  r.y = a.y - b.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex BsSub<cuDoubleComplex>(cuDoubleComplex a,
                                                                  cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x - b.x;
  r.y = a.y - b.y;
  return r;
}

template <typename T>
__device__ __forceinline__ T BsDiv(T a, T b) {
  return static_cast<T>(a / b);
}
template <>
__device__ __forceinline__ cuComplex BsDiv<cuComplex>(cuComplex a, cuComplex b) {
  const float denom = b.x * b.x + b.y * b.y;
  cuComplex r;
  r.x = (a.x * b.x + a.y * b.y) / denom;
  r.y = (a.y * b.x - a.x * b.y) / denom;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex BsDiv<cuDoubleComplex>(cuDoubleComplex a,
                                                                  cuDoubleComplex b) {
  const double denom = b.x * b.x + b.y * b.y;
  cuDoubleComplex r;
  r.x = (a.x * b.x + a.y * b.y) / denom;
  r.y = (a.y * b.x - a.x * b.y) / denom;
  return r;
}

// 共轭（实数 = 恒等；复数 = 虚部取反）。v^H 施加用。
template <typename T>
__device__ __forceinline__ T BsConj(T v) {
  return v;
}
template <>
__device__ __forceinline__ cuComplex BsConj<cuComplex>(cuComplex v) {
  cuComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}
template <>
__device__ __forceinline__ cuDoubleComplex BsConj<cuDoubleComplex>(cuDoubleComplex v) {
  cuDoubleComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}

// 平方模 |a|²（pivot/范数比较用；保序等价，避 sqrt 舍入；统一返回 double 防溢出）。
__device__ __forceinline__ double BsMag2(float v) {
  return static_cast<double>(v) * static_cast<double>(v);
}
__device__ __forceinline__ double BsMag2(double v) {
  return v * v;
}
__device__ __forceinline__ double BsMag2(cuComplex v) {
  return static_cast<double>(v.x) * v.x + static_cast<double>(v.y) * v.y;
}
__device__ __forceinline__ double BsMag2(cuDoubleComplex v) {
  return v.x * v.x + v.y * v.y;
}

// ── beta 辅助（**必须在 BsQrSolveBody 之前定义**）。
// ⚠ LuMag2 教训（lu_batched_kernel.cu）：**推导调用**的函数模板全特化 nvcc 可能不选取
//    → BsRe/BsFromDouble 一律用**非模板重载**（重载决议可靠）；显式 <T> 调用的特化
//    （BsZero<T> 等）沿 lu 内核已验证模式保留。
__device__ __forceinline__ double BsRe(float v) {
  return static_cast<double>(v);
}
__device__ __forceinline__ double BsRe(double v) {
  return v;
}
__device__ __forceinline__ double BsRe(cuComplex v) {
  return static_cast<double>(v.x);
}
__device__ __forceinline__ double BsRe(cuDoubleComplex v) {
  return v.x;
}

// 实数 double → T（复数 = 实部赋值、虚部 0 —— kRealSignBeta 的**实数 beta**）。
// ⚠ 模板 + **显式 <T> 调用**（BsZero<T> 同款已验证模式）—— 不能用同参数类型重载
//    （4 个重载参数都是 double → 返回类型不参与决议 → 歧义/误选，首轮编译实证）。
template <typename T>
__device__ __forceinline__ T BsMakeT(double v) {
  return static_cast<T>(v);
}
template <>
__device__ __forceinline__ cuComplex BsMakeT<cuComplex>(double v) {
  cuComplex z;
  z.x = static_cast<float>(v);
  z.y = 0.0f;
  return z;
}
template <>
__device__ __forceinline__ cuDoubleComplex BsMakeT<cuDoubleComplex>(double v) {
  cuDoubleComplex z;
  z.x = v;
  z.y = 0.0;
  return z;
}

// ── QR 主体（Householder；geqrf 与 gels 共用）──────────────────────────────────
// A：m×n 列主序（slot (i,j)=i+j*lda，lda≥max(1,m)），原地改写为 R（上三角）+ v（下三角）。
// tau_out：geqrf → 设备 tau 向量[b]（长度 k=min(m,n)，逐元素写含跳过 0）；gels → nullptr。
// Carray/ldc/nrhs：gels → C 原地 in/out（m×nrhs，ldc）；geqrf → nullptr/0/0。
// devInfo：gels → 设备 int[batchSize]（R(i,i)==0 精确零 → i+1，否则 0）；geqrf → nullptr。
//
// 约定（探针钉死，见文件头）：
//   实数：beta = -sign(alpha)·r（sign(0)=+1 → alpha≥0 取 -r）；xnorm2==0 → 跳过
//         （tau=0、列不动、不翻号、不尾随更新、不施加 C）。
//   复数：beta = -sign(Re alpha)·r（**实数 beta**，kRealSignBeta —— cplx_22 逐位匹配）；
//         tau = (beta-alpha)/beta（复）；跳过规则同实数。
//   尾随更新 + C 施加：s_j = A[c,j] + Σ_{r>c} conj(v̂[r])·A[r,j]；
//         A[c,j] -= tau·s_j；A[r,j] -= tau·v̂[r]·s_j（C 同理，v^H 用 conj）。
template <typename T>
__device__ __forceinline__ void BsQrSolveBody(const T* const* Aarray, T* const* TauArray,
                                              T* const* Carray, int* devInfo, int m, int n,
                                              int nrhs, int lda, int ldc, int b) {
  T* A = const_cast<T*>(Aarray[b]);
  T* tau = (TauArray != nullptr) ? TauArray[b] : nullptr;
  T* C = (Carray != nullptr) ? Carray[b] : nullptr;
  const int k = (m < n) ? m : n;
  for (int c = 0; c < k; ++c) {
    // ── 反射子（列 c）──
    const T alpha = A[c + (size_t)c * lda];
    double xnorm2 = 0.0;
    for (int r = c + 1; r < m; ++r) {
      xnorm2 += BsMag2(A[r + (size_t)c * lda]);
    }
    if (xnorm2 == 0.0) {
      if (tau != nullptr) tau[c] = BsZero<T>();  // 跳过：tau=0 照写（官方 K/lda_big 实证）
      continue;                                    // 列不动、不翻号
    }
    // r_norm = sqrt(|alpha|² + xnorm2)
    const double r_norm = std::sqrt(BsMag2(alpha) + xnorm2);
    // beta = **kPhaseBeta**：-alpha/|alpha|·r（|alpha|≠0）；-r（alpha=0）。
    // ⚠⚠ SA-0133 坑#7（正规方程参照钉死）：初版 kRealSignBeta（实 beta=-sign(Re alpha)·r）
    //   + tau=(beta-alpha)/beta —— 该 tau 公式**仅对 kPhaseBeta 正确**（正确 tau =
    //   (alpha-beta)/(alpha+xnorm2/conj(alpha-beta))，kPhaseBeta 时 = (r+|alpha|)/r 实数；
    //   kRealSignBeta 时 ≠ (beta-alpha)/beta → tau 错 → H 非合法反射子 → 因子无效 →
    //   复数解错 e~4e-2）。改 kPhaseBeta 后 tau=(beta-alpha)/beta=(r+|alpha|)/r **实数** →
    //   因子合法（H 酉且 Hermitian）→ 解正确（解唯一匹配官方；A_after 约定与官方分歧已申报
    //   —— geqrf C/Z=EP 同根因）。**实数：kPhaseBeta ≡ kRealSignBeta**（alpha 实 →
    //   -alpha/|alpha|·r = -sign(alpha)·r）→ S/D 全过实证不受影响。
    const double aabs = std::sqrt(BsMag2(alpha));
    const T beta = (aabs == 0.0)
                       ? BsMakeT<T>(-r_norm)
                       : BsMul<T>(alpha, BsMakeT<T>(-r_norm / aabs));
    const T tau_c = BsDiv<T>(BsSub<T>(beta, alpha), beta);  // kPhaseBeta → 实数 (r+|alpha|)/r
    const T div = BsSub<T>(alpha, beta);
    // v̂[r] = A[r,c]/div（r>c）；v[c]=1 隐式
    for (int r = c + 1; r < m; ++r) {
      A[r + (size_t)c * lda] = BsDiv<T>(A[r + (size_t)c * lda], div);
    }
    // ── 尾随更新（A 列 c+1..n-1）+ C 施加（行 c..m-1）──
    for (int j = c + 1; j < n; ++j) {
      T s = A[c + (size_t)j * lda];
      for (int r = c + 1; r < m; ++r) {
        s = BsAdd<T>(s, BsMul<T>(BsConj<T>(A[r + (size_t)c * lda]), A[r + (size_t)j * lda]));
      }
      A[c + (size_t)j * lda] = BsSub<T>(A[c + (size_t)j * lda], BsMul<T>(tau_c, s));
      for (int r = c + 1; r < m; ++r) {
        A[r + (size_t)j * lda] =
            BsSub<T>(A[r + (size_t)j * lda],
                     BsMul<T>(BsMul<T>(tau_c, A[r + (size_t)c * lda]), s));
      }
    }
    // C 施加 = P·B = H_{k-1}···H_0·B（= Q_A^H·B；Q_A = H_0^H···H_{k-1}^H，gels 推导见
    //   文件头）—— 逐列先施 H_0，H_c = I - tau_c·v_c·v_c^H 用 **tau_c**（kPhaseBeta tau 实
    //   → H_c^H = H_c，conj 与否等价）。A 侧尾随更新与 C 侧同用 tau_c。
    //   ⚠ SA-0133 坑#7 演进：初版 kRealSignBeta（tau 复）下曾试 conj(tau_c)「修复」——
    //   治标（4.4e-2→4.4e-3）不治本；正解 = kPhaseBeta（tau 实、因子合法）→ 本处 tau_c 即对。
    if (C != nullptr) {
      for (int j = 0; j < nrhs; ++j) {
        T* col = C + (size_t)j * ldc;
        T s = col[c];
        for (int r = c + 1; r < m; ++r) {
          s = BsAdd<T>(s, BsMul<T>(BsConj<T>(A[r + (size_t)c * lda]), col[r]));
        }
        col[c] = BsSub<T>(col[c], BsMul<T>(tau_c, s));
        for (int r = c + 1; r < m; ++r) {
          col[r] = BsSub<T>(col[r],
                            BsMul<T>(BsMul<T>(tau_c, A[r + (size_t)c * lda]), s));
        }
      }
    }
    if (tau != nullptr) tau[c] = tau_c;
    A[c + (size_t)c * lda] = beta;
  }
  // ── devInfo（gels）：R(i,i)==0 精确零 → i+1（1-based），否则 0 ──
  if (devInfo != nullptr) {
    int di = 0;
    for (int i = 0; i < n; ++i) {
      if (BsMag2(A[i + (size_t)i * lda]) == 0.0) { di = i + 1; break; }
    }
    devInfo[b] = di;
  }
  // ── 回代求解（gels）：R[:n,:n]·X = C[0..n-1,:]（朴素除零 → 奇异 inf/nan）──
  if (C != nullptr) {
    for (int j = 0; j < nrhs; ++j) {
      T* col = C + (size_t)j * ldc;
      for (int i = n - 1; i >= 0; --i) {
        T s = col[i];
        for (int mm = i + 1; mm < n; ++mm) {
          s = BsSub<T>(s, BsMul<T>(A[i + (size_t)mm * lda], col[mm]));
        }
        col[i] = BsDiv<T>(s, A[i + (size_t)i * lda]);
      }
    }
  }
}

// ── matinv 主体（部分主元 LU + Method-B 逐列求逆；A 只读 → 栈 LU 副本）──────────
// A：n×n 列主序（lda≥n），**只读**。Ainv：n×n（lda_inv≥n），输出逆。
// infoArray：设备 int[batchSize]（getrf 风格：第一零主元列 k → k+1，停止分解；否则 0）。
// **n≤32 由 family 准入保证**（官方 n>32 → rc=7）→ 栈 lu[32·32] + ipiv[32]。
// pivot = 第一最大 |a|（平方模比较，平手取先到 —— 镜像 getrf/lu_batched_kernel 语义）。
template <typename T>
__device__ __forceinline__ void BsMatinvBody(const T* const* Aarray, T* const* AinvArray,
                                             int* infoArray, int n, int lda, int lda_inv,
                                             int b) {
  const T* A = Aarray[b];
  T* Ainv = AinvArray[b];
  T lu[32 * 32];   // 栈副本（n≤32；Z 型 16KB 局部存储 —— 正确性优先）
  int ipiv[32];    // 1-based（内部；matinv 不输出 pivot）
  int info = 0;
  // 拷贝 A → lu（lda 步距 → n 步距紧密）
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      lu[i + (size_t)j * n] = A[i + (size_t)j * lda];
    }
  }
  // 部分主元 LU（原地 lu；奇异停 + info=k+1）
  for (int kk = 0; kk < n; ++kk) {
    int p = kk;
    double best = BsMag2(lu[kk + (size_t)kk * n]);
    for (int i = kk + 1; i < n; ++i) {
      const double v = BsMag2(lu[i + (size_t)kk * n]);
      if (v > best) { best = v; p = i; }
    }
    ipiv[kk] = p + 1;  // 1-based
    if (best == 0.0) { info = kk + 1; break; }  // 奇异（1-based），停止分解
    if (p != kk) {
      for (int j = 0; j < n; ++j) {
        const T tmp = lu[kk + (size_t)j * n];
        lu[kk + (size_t)j * n] = lu[p + (size_t)j * n];
        lu[p + (size_t)j * n] = tmp;
      }
    }
    const T inv = BsDiv<T>(BsOne<T>(), lu[kk + (size_t)kk * n]);
    for (int i = kk + 1; i < n; ++i) {
      lu[i + (size_t)kk * n] = BsMul<T>(lu[i + (size_t)kk * n], inv);
      const T f = lu[i + (size_t)kk * n];
      for (int j = kk + 1; j < n; ++j) {
        lu[i + (size_t)j * n] =
            BsSub<T>(lu[i + (size_t)j * n], BsMul<T>(f, lu[kk + (size_t)j * n]));
      }
    }
  }
  infoArray[b] = info;
  // Method-B：逐列解 A·x = e_j（P·A=L·U → L·U·x = P·e_j；SA-0125 getri 同款）
  T col[32];
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      col[i] = (i == j) ? BsOne<T>() : BsZero<T>();
    }
    // 施加 P（k=0..n-1 交换 col[k], col[ipiv[k]-1]）
    for (int kk = 0; kk < n; ++kk) {
      const int q = ipiv[kk] - 1;
      const T tmp = col[kk];
      col[kk] = col[q];
      col[q] = tmp;
    }
    // 前代 L（单位对角；升序原地）
    for (int i = 1; i < n; ++i) {
      T s = col[i];
      for (int mm = 0; mm < i; ++mm) {
        s = BsSub<T>(s, BsMul<T>(lu[i + (size_t)mm * n], col[mm]));
      }
      col[i] = s;
    }
    // 回代 U（降序原地；朴素除零 → 奇异 inf/nan）
    for (int i = n - 1; i >= 0; --i) {
      T s = col[i];
      for (int mm = i + 1; mm < n; ++mm) {
        s = BsSub<T>(s, BsMul<T>(lu[i + (size_t)mm * n], col[mm]));
      }
      col[i] = BsDiv<T>(s, lu[i + (size_t)i * n]);
    }
    for (int i = 0; i < n; ++i) {
      Ainv[i + (size_t)j * lda_inv] = col[i];
    }
  }
}

}  // namespace bs_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（10 个）。形参顺序 = 启动器 kernel_params。
// grid-stride：一矩阵一线程（thread t 处理矩阵 t, t+stride, ...）。
// ════════════════════════════════════════════════════════════════════════════

#define BS_DEFINE_GEQRF(SUF, T)                                                        \
  extern "C" __global__ void bs_geqrf_##SUF(const T* const* Aarray, T* const* TauArray, \
                                            int m, int n, int lda, int batchSize) {     \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                              \
    const int stride = gridDim.x * blockDim.x;                                          \
    for (int b = tid; b < batchSize; b += stride) {                                     \
      opencuda::kernels::bs_detail::BsQrSolveBody<T>(Aarray, TauArray, nullptr,         \
                                                     nullptr, m, n, 0, lda, 0, b);      \
    }                                                                                    \
  }

#define BS_DEFINE_GELS(SUF, T)                                                                  \
  extern "C" __global__ void bs_gels_##SUF(const T* const* Aarray, T* const* Carray,           \
                                           int* devInfo, int m, int n, int nrhs, int lda,      \
                                           int ldc, int batchSize) {                           \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                                     \
    const int stride = gridDim.x * blockDim.x;                                                 \
    for (int b = tid; b < batchSize; b += stride) {                                            \
      opencuda::kernels::bs_detail::BsQrSolveBody<T>(Aarray, nullptr, Carray, devInfo, m, n,   \
                                                     nrhs, lda, ldc, b);                       \
    }                                                                                          \
  }

#define BS_DEFINE_MATINV(SUF, T)                                                                       \
  extern "C" __global__ void bs_matinv_##SUF(const T* const* Aarray, T* const* AinvArray,             \
                                             int* infoArray, int n, int lda, int lda_inv,            \
                                             int batchSize) {                                         \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                                           \
    const int stride = gridDim.x * blockDim.x;                                                       \
    for (int b = tid; b < batchSize; b += stride) {                                                  \
      opencuda::kernels::bs_detail::BsMatinvBody<T>(Aarray, AinvArray, infoArray, n, lda, lda_inv,   \
                                                    b);                                              \
    }                                                                                                \
  }

BS_DEFINE_GEQRF(f32, float)
BS_DEFINE_GEQRF(f64, double)

BS_DEFINE_GELS(f32, float)
BS_DEFINE_GELS(f64, double)
BS_DEFINE_GELS(c32, cuComplex)
BS_DEFINE_GELS(z64, cuDoubleComplex)

BS_DEFINE_MATINV(f32, float)
BS_DEFINE_MATINV(f64, double)
BS_DEFINE_MATINV(c32, cuComplex)
BS_DEFINE_MATINV(z64, cuDoubleComplex)

#undef BS_DEFINE_GEQRF
#undef BS_DEFINE_GELS
#undef BS_DEFINE_MATINV
