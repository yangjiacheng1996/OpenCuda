// OpenCuda · 自写内核 · rank-k update 族（ger/gerc/geru rank-1 + syr/syr2 对称
// rank-1/2 + hpr/hpr2 hermitian packed rank-1/2）
//
// 任务：T-cublas-v1-l2-rankk-update · SA-0121（阶段 1 批次 2/3：V1 L2 rank-k
// update 50 符号）。
//
// ── 语义（全部 SA-0121 探针钉死，2026-12-10，~/sa0121/probe/ + out/；cuBLAS
//    13.x 文档 §2.6.3/§2.6.9/§2.6.10/§2.6.22/§2.6.23 + 值级三重锚定）──────────
//
//   ger（variant, m, n, alpha, x, y, A lda）：
//     A(i,j) += alpha · X(i) · Y(j)，X/Y 按 variant：0=plain(x,y)；1=conj(y)
//     （gerc）；2=conj(x)（geru v2）。**v1 geru 走 variant 0（无共轭）** ——
//     v1 legacy 怪癖（探针 v1 geru_z_dump：x=1+2i,y=1+i → 官方 = x·y = -1+3i，
//     非 conj(x)·y；Cgeru 同）。全 m×n 更新（无三角）。A in-place 固有。
//   syr（uplo, n, alpha, x, A lda）：
//     A(i,j) += alpha · x(i) · x(j)，**只更新 uplo 三角**（L: i>=j；U: i<=j）；
//     另一三角不读不写（NaN 毒化 other_tri_untouched=1 全族确认）。
//     **复数无共轭**（对称 A=A^T，非 Hermitian —— C 族双解释 e_sym≈4e-6 /
//     e_herm≈0.74 钉死）。
//   syr2（uplo, n, alpha, x, y, A lda）：
//     A(i,j) += alpha · (x(i)·y(j) + y(i)·x(j))，只更新 uplo 三角。
//   hpr（uplo, n, alpha_real, x, AP）—— **packed，无 lda**：
//     AP(i,j) += alpha · x(i) · conj(x(j))（Hermitian rank-1；alpha **实数**）。
//     packed 布局（0-based，LAPACK 公式，脉冲探针 4/4 命中 + 文档概念锚定）：
//       lower（i>=j）：slot = i + j*(2n-j-1)/2；upper（i<=j）：slot = j(j+1)/2 + i。
//     **对角虚部 → 强制 0**（探针 imag_in=7 → imag_out=0 + 文档 §2.6.22
//     「The imaginary parts of the diagonal elements are assumed and set to
//     zero」双证）；对角实部 = A_re + alpha·|x_i|²；offdiag 虚部累加保留。
//   hpr2（uplo, n, alpha_cplx, x, y, AP）—— packed：
//     AP(i,j) += alpha · x(i)·conj(y(j)) + conj(alpha) · y(i)·conj(x(j))
//     （Hermitian rank-2；alpha **复数**；第二项 conj(alpha) —— 干净探针
//     max_err_conjalpha=0 / noconj=403 钉死）。对角虚部 → 强制 0；
//     对角实部 = A_re + alpha_re·(|x_i|² + |y_i|²)。
//
// ── FMA 结构（实数族逐位口径的依据；探针 100% 命中，wide-exponent 随机扫描）──
//
//   ger：  fma(alpha*x(i), y(j), A)            —— 3072/3072 × 3 扫描（S+D）
//   syr：  fma(alpha, x(i)*x(j), A)            —— 528/528（S+D）
//   syr2： fma(alpha*y(i), x(j), fma(alpha*x(i), y(j), A)) —— 528/528（S+D）
//   **三族结构互不相同**（ger 先乘 alpha 进 fma；syr 先乘 x*x 再 fma(alpha,·)；
//   syr2 嵌套 fma）—— 逐族扫描钉死，不可外推（SA-0120 坑#2 纪律的 update 版）。
//   复数 / hpr / hpr2：数据复数 → 分量朴素乘加（容差口径；结构未逐位钉死，
//   SA-0118 坑#2 纪律：复数对照必须容差，不赌）。
//
// ── 状态机（五族逐族探针钉死 —— 恰好一致，但与 matvec symv 不同）──────────────
//
//   **alpha==0 → A/AP 完全不动**（不读 x/y、不写 —— sm_* 探针：alpha=0 + 毒化
//   x/y → 输出干净 + changed=0；毒化 A → changed=0）。与 matvec symv（alpha==0
//   也恒读 A/x）不同！与 gemv（alpha==0 短路）同侧。内核：alpha==0 早退。
//
// ── 并行与确定性 ──────────────────────────────────────────────────────────────
//
//   update 是**元素级**（每元素单次乘加，无 K 维归约）→ 无归约树、无累加序
//   歧义。ger = grid-stride 全 m×n（i = idx % m, j = idx / m，列主序）；
//   syr/syr2/hpr/hpr2 = **column-per-block**（grid = n；block 内线程走该列三角
//   元素）→ 每元素恰一个线程读改写 → **无跨元素竞态**（A in-place 固有安全；
//   x==A 别名有竞态 → 调用方准入转发）。det 探针：7 值 case × 5 进程全部
//   逐位稳定（含复数）。
//   注释风格：只用 // 行注释（gen_forwarders 扫描纪律）。
// ── 形参顺序 = 启动器 update_rankk_launcher.cc 的 kernel_params 顺序（逐字一致）──

#include <cuComplex.h>  // cuComplex（=float2）/ cuDoubleComplex（=double2）

namespace opencuda {
namespace kernels {
namespace update_rankk_detail {

constexpr int kUpdateBlockThreads = 256;

// ── 复数分量工具（朴素；tolerance 口径）───────────────────────────────────────
__device__ __forceinline__ cuComplex UpdCMul(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}
__device__ __forceinline__ cuComplex UpdCAdd(cuComplex a, cuComplex b) {
  cuComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}
__device__ __forceinline__ cuDoubleComplex UpdZMul(cuDoubleComplex a, cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x * b.x - a.y * b.y;
  r.y = a.x * b.y + a.y * b.x;
  return r;
}
__device__ __forceinline__ cuDoubleComplex UpdZAdd(cuDoubleComplex a, cuDoubleComplex b) {
  cuDoubleComplex r;
  r.x = a.x + b.x;
  r.y = a.y + b.y;
  return r;
}

// ── 零判定（alpha==0 状态机早退用；复数无 int→float2 转换，用重载）────────────
__device__ __forceinline__ bool UpdZero(float v) { return v == 0.0f; }
__device__ __forceinline__ bool UpdZero(double v) { return v == 0.0; }
__device__ __forceinline__ bool UpdZero(cuComplex v) { return v.x == 0.0f && v.y == 0.0f; }
__device__ __forceinline__ bool UpdZero(cuDoubleComplex v) { return v.x == 0.0 && v.y == 0.0; }

// ── 共轭（实数 = 恒等；复数 = 变号虚部）───────────────────────────────────────
__device__ __forceinline__ float UpdConj(float v) { return v; }
__device__ __forceinline__ double UpdConj(double v) { return v; }
__device__ __forceinline__ cuComplex UpdConj(cuComplex v) {
  cuComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}
__device__ __forceinline__ cuDoubleComplex UpdConj(cuDoubleComplex v) {
  cuDoubleComplex r;
  r.x = v.x;
  r.y = -v.y;
  return r;
}

// ── 单元素更新（FMA 结构逐族钉死 —— 实数逐位；复数分量朴素 = 容差）───────────
// ger：A + alpha*x*y
__device__ __forceinline__ float UpdGerElem(float old, float alpha, float xv, float yv) {
  return fmaf(alpha * xv, yv, old);
}
__device__ __forceinline__ double UpdGerElem(double old, double alpha, double xv, double yv) {
  return fma(alpha * xv, yv, old);
}
__device__ __forceinline__ cuComplex UpdGerElem(cuComplex old, cuComplex alpha, cuComplex xv,
                                                 cuComplex yv) {
  return UpdCAdd(old, UpdCMul(alpha, UpdCMul(xv, yv)));
}
__device__ __forceinline__ cuDoubleComplex UpdGerElem(cuDoubleComplex old, cuDoubleComplex alpha,
                                                       cuDoubleComplex xv, cuDoubleComplex yv) {
  return UpdZAdd(old, UpdZMul(alpha, UpdZMul(xv, yv)));
}

// syr：A + alpha*x*x
__device__ __forceinline__ float UpdSyrElem(float old, float alpha, float xi, float xj) {
  return fmaf(alpha, xi * xj, old);
}
__device__ __forceinline__ double UpdSyrElem(double old, double alpha, double xi, double xj) {
  return fma(alpha, xi * xj, old);
}
__device__ __forceinline__ cuComplex UpdSyrElem(cuComplex old, cuComplex alpha, cuComplex xi,
                                                 cuComplex xj) {
  return UpdCAdd(old, UpdCMul(alpha, UpdCMul(xi, xj)));
}
__device__ __forceinline__ cuDoubleComplex UpdSyrElem(cuDoubleComplex old, cuDoubleComplex alpha,
                                                       cuDoubleComplex xi, cuDoubleComplex xj) {
  return UpdZAdd(old, UpdZMul(alpha, UpdZMul(xi, xj)));
}

// syr2：A + alpha*(x*y) + alpha*(y*x)（嵌套 fma；内层 = 第一项）
__device__ __forceinline__ float UpdSyr2Elem(float old, float alpha, float xi, float xj, float yi,
                                             float yj) {
  return fmaf(alpha * yi, xj, fmaf(alpha * xi, yj, old));
}
__device__ __forceinline__ double UpdSyr2Elem(double old, double alpha, double xi, double xj,
                                               double yi, double yj) {
  return fma(alpha * yi, xj, fma(alpha * xi, yj, old));
}
__device__ __forceinline__ cuComplex UpdSyr2Elem(cuComplex old, cuComplex alpha, cuComplex xi,
                                                  cuComplex xj, cuComplex yi, cuComplex yj) {
  return UpdCAdd(old, UpdCMul(alpha, UpdCAdd(UpdCMul(xi, yj), UpdCMul(yi, xj))));
}
__device__ __forceinline__ cuDoubleComplex UpdSyr2Elem(cuDoubleComplex old, cuDoubleComplex alpha,
                                                        cuDoubleComplex xi, cuDoubleComplex xj,
                                                        cuDoubleComplex yi, cuDoubleComplex yj) {
  return UpdZAdd(old, UpdZMul(alpha, UpdZAdd(UpdZMul(xi, yj), UpdZMul(yi, xj))));
}

// ── ger 主体（grid-stride 全 m×n；variant：0=plain 1=conj(y) 2=conj(x)）──────
template <typename T>
__device__ __forceinline__ void UpdGerBody(T* a, const T* x, const T* y, int m, int n, int lda,
                                           int variant, T alpha) {
  if (UpdZero(alpha)) {
    return;  // 状态机（五族探针钉死）：alpha==0 → A 完全不动。
  }
  const int total = m * n;  // 准入保证 <= INT32_MAX
  const int stride = gridDim.x * kUpdateBlockThreads;
  for (int idx = blockIdx.x * kUpdateBlockThreads + threadIdx.x; idx < total; idx += stride) {
    const int i = idx % m;
    const int j = idx / m;
    T xv = x[i];
    T yv = y[j];
    if (variant == 1) {
      yv = UpdConj(yv);  // gerc：共轭在 y
    } else if (variant == 2) {
      xv = UpdConj(xv);  // geru：共轭在 x（v1 geru 不走这里 —— variant 0）
    }
    size_t off = (size_t)i + (size_t)j * lda;
    a[off] = UpdGerElem(a[off], alpha, xv, yv);
  }
}

// ── syr 主体（column-per-block：grid = n；block 走该列三角）───────────────────
template <typename T>
__device__ __forceinline__ void UpdSyrBody(T* a, const T* x, int n, int lda, int uplo, T alpha) {
  if (UpdZero(alpha)) {
    return;
  }
  const int j = static_cast<int>(blockIdx.x);
  if (j >= n) {
    return;
  }
  const int i_lo = (uplo == 0) ? j : 0;      // L: i >= j；U: i <= j
  const int i_hi = (uplo == 0) ? n : j + 1;  // 上界（开区间）
  for (int i = i_lo + threadIdx.x; i < i_hi; i += kUpdateBlockThreads) {
    size_t off = (size_t)i + (size_t)j * lda;
    a[off] = UpdSyrElem(a[off], alpha, x[i], x[j]);
  }
}

// ── syr2 主体（column-per-block）──────────────────────────────────────────────
template <typename T>
__device__ __forceinline__ void UpdSyr2Body(T* a, const T* x, const T* y, int n, int lda, int uplo,
                                            T alpha) {
  if (UpdZero(alpha)) {
    return;
  }
  const int j = static_cast<int>(blockIdx.x);
  if (j >= n) {
    return;
  }
  const int i_lo = (uplo == 0) ? j : 0;
  const int i_hi = (uplo == 0) ? n : j + 1;
  for (int i = i_lo + threadIdx.x; i < i_hi; i += kUpdateBlockThreads) {
    size_t off = (size_t)i + (size_t)j * lda;
    a[off] = UpdSyr2Elem(a[off], alpha, x[i], x[j], y[i], y[j]);
  }
}

// ── packed 索引（0-based LAPACK 公式；脉冲探针 4/4 命中）──────────────────────
__device__ __forceinline__ int UpdPackedSlot(int i, int j, int n, int uplo) {
  if (uplo == 0) {
    return i + j * (2 * n - j - 1) / 2;  // lower（i >= j）
  }
  return j * (j + 1) / 2 + i;  // upper（i <= j）
}

// ── hpr 主体（packed；alpha 实数；Hermitian rank-1；对角虚部 → 0）────────────
// C 型（cuComplex + float alpha）
__device__ __forceinline__ void UpdHprBodyC(cuComplex* ap, const cuComplex* x, int n, int uplo,
                                            float alpha) {
  if (alpha == 0.0f) {
    return;
  }
  const int j = static_cast<int>(blockIdx.x);
  if (j >= n) {
    return;
  }
  const int i_lo = (uplo == 0) ? j : 0;
  const int i_hi = (uplo == 0) ? n : j + 1;
  for (int i = i_lo + threadIdx.x; i < i_hi; i += kUpdateBlockThreads) {
    const int slot = UpdPackedSlot(i, j, n, uplo);
    cuComplex old = ap[slot];
    cuComplex xi = x[i];
    if (i == j) {
      cuComplex v;
      v.x = old.x + alpha * (xi.x * xi.x + xi.y * xi.y);
      v.y = 0.0f;  // 对角虚部强制 0（探针 + 文档双证）
      ap[slot] = v;
    } else {
      cuComplex xj = x[j];
      cuComplex upd;
      upd.x = alpha * (xi.x * xj.x + xi.y * xj.y);
      upd.y = alpha * (xi.y * xj.x - xi.x * xj.y);
      ap[slot] = cuComplex{old.x + upd.x, old.y + upd.y};
    }
  }
}
// Z 型（cuDoubleComplex + double alpha）
__device__ __forceinline__ void UpdHprBodyZ(cuDoubleComplex* ap, const cuDoubleComplex* x, int n,
                                            int uplo, double alpha) {
  if (alpha == 0.0) {
    return;
  }
  const int j = static_cast<int>(blockIdx.x);
  if (j >= n) {
    return;
  }
  const int i_lo = (uplo == 0) ? j : 0;
  const int i_hi = (uplo == 0) ? n : j + 1;
  for (int i = i_lo + threadIdx.x; i < i_hi; i += kUpdateBlockThreads) {
    const int slot = UpdPackedSlot(i, j, n, uplo);
    cuDoubleComplex old = ap[slot];
    cuDoubleComplex xi = x[i];
    if (i == j) {
      cuDoubleComplex v;
      v.x = old.x + alpha * (xi.x * xi.x + xi.y * xi.y);
      v.y = 0.0;
      ap[slot] = v;
    } else {
      cuDoubleComplex xj = x[j];
      cuDoubleComplex upd;
      upd.x = alpha * (xi.x * xj.x + xi.y * xj.y);
      upd.y = alpha * (xi.y * xj.x - xi.x * xj.y);
      ap[slot] = cuDoubleComplex{old.x + upd.x, old.y + upd.y};
    }
  }
}

// ── hpr2 主体（packed；alpha 复数；Hermitian rank-2；对角虚部 → 0）───────────
__device__ __forceinline__ void UpdHpr2BodyC(cuComplex* ap, const cuComplex* x, const cuComplex* y,
                                             int n, int uplo, cuComplex alpha) {
  if (alpha.x == 0.0f && alpha.y == 0.0f) {
    return;
  }
  const int j = static_cast<int>(blockIdx.x);
  if (j >= n) {
    return;
  }
  const int i_lo = (uplo == 0) ? j : 0;
  const int i_hi = (uplo == 0) ? n : j + 1;
  for (int i = i_lo + threadIdx.x; i < i_hi; i += kUpdateBlockThreads) {
    const int slot = UpdPackedSlot(i, j, n, uplo);
    cuComplex old = ap[slot];
    cuComplex xi = x[i];
    cuComplex yi = y[i];
    if (i == j) {
      // 对角（探针 sem_hpr2 err=0 钉死）：t1 = x_i·conj(y_i)；
      // ur = Re(alpha·t1) + Re(conj(alpha)·conj(t1)) = 2·Re(alpha·t1)；虚部强制 0。
      const float t1r = xi.x * yi.x + xi.y * yi.y;
      const float t1i = xi.y * yi.x - xi.x * yi.y;
      cuComplex v;
      v.x = old.x + 2.0f * (alpha.x * t1r - alpha.y * t1i);
      v.y = 0.0f;
      ap[slot] = v;
    } else {
      cuComplex xj = x[j];
      cuComplex yj = y[j];
      // t1 = alpha * (x_i * conj(y_j))；t2 = conj(alpha) * (y_i * conj(x_j))
      cuComplex cyj;
      cyj.x = yj.x;
      cyj.y = -yj.y;
      cuComplex cjx;
      cjx.x = xj.x;
      cjx.y = -xj.y;
      cuComplex ca;
      ca.x = alpha.x;
      ca.y = -alpha.y;
      cuComplex t1 = UpdCMul(alpha, UpdCMul(xi, cyj));
      cuComplex t2 = UpdCMul(ca, UpdCMul(yi, cjx));
      ap[slot] = cuComplex{old.x + t1.x + t2.x, old.y + t1.y + t2.y};
    }
  }
}
__device__ __forceinline__ void UpdHpr2BodyZ(cuDoubleComplex* ap, const cuDoubleComplex* x,
                                             const cuDoubleComplex* y, int n, int uplo,
                                             cuDoubleComplex alpha) {
  if (alpha.x == 0.0 && alpha.y == 0.0) {
    return;
  }
  const int j = static_cast<int>(blockIdx.x);
  if (j >= n) {
    return;
  }
  const int i_lo = (uplo == 0) ? j : 0;
  const int i_hi = (uplo == 0) ? n : j + 1;
  for (int i = i_lo + threadIdx.x; i < i_hi; i += kUpdateBlockThreads) {
    const int slot = UpdPackedSlot(i, j, n, uplo);
    cuDoubleComplex old = ap[slot];
    cuDoubleComplex xi = x[i];
    cuDoubleComplex yi = y[i];
    if (i == j) {
      // 对角（探针 sem_hpr2 err=0 钉死）：t1 = x_i·conj(y_i)；
      // ur = Re(alpha·t1) + Re(conj(alpha)·conj(t1)) = 2·Re(alpha·t1)；虚部强制 0。
      const double t1r = xi.x * yi.x + xi.y * yi.y;
      const double t1i = xi.y * yi.x - xi.x * yi.y;
      cuDoubleComplex v;
      v.x = old.x + 2.0 * (alpha.x * t1r - alpha.y * t1i);
      v.y = 0.0;
      ap[slot] = v;
    } else {
      cuDoubleComplex xj = x[j];
      cuDoubleComplex yj = y[j];
      cuDoubleComplex cyj;
      cyj.x = yj.x;
      cyj.y = -yj.y;
      cuDoubleComplex cjx;
      cjx.x = xj.x;
      cjx.y = -xj.y;
      cuDoubleComplex ca;
      ca.x = alpha.x;
      ca.y = -alpha.y;
      cuDoubleComplex t1 = UpdZMul(alpha, UpdZMul(xi, cyj));
      cuDoubleComplex t2 = UpdZMul(ca, UpdZMul(yi, cjx));
      ap[slot] = cuDoubleComplex{old.x + t1.x + t2.x, old.y + t1.y + t2.y};
    }
  }
}

}  // namespace update_rankk_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（16 个）。grid：ger = ceil(m*n/256)（grid-stride）；
// syr/syr2/hpr/hpr2 = n（column-per-block）。block = 256。
// ════════════════════════════════════════════════════════════════════════════

// ── ger（8 形参：a, x, y, m, n, lda, variant, alpha）──
extern "C" __global__ __launch_bounds__(256) void
upd_ger_f32(float* a, const float* x, const float* y, int m, int n, int lda, int variant,
            float alpha) {
  opencuda::kernels::update_rankk_detail::UpdGerBody<float>(a, x, y, m, n, lda, variant, alpha);
}
extern "C" __global__ __launch_bounds__(256) void
upd_ger_f64(double* a, const double* x, const double* y, int m, int n, int lda, int variant,
            double alpha) {
  opencuda::kernels::update_rankk_detail::UpdGerBody<double>(a, x, y, m, n, lda, variant, alpha);
}
extern "C" __global__ __launch_bounds__(256) void
upd_ger_c32(cuComplex* a, const cuComplex* x, const cuComplex* y, int m, int n, int lda,
            int variant, cuComplex alpha) {
  opencuda::kernels::update_rankk_detail::UpdGerBody<cuComplex>(a, x, y, m, n, lda, variant, alpha);
}
extern "C" __global__ __launch_bounds__(256) void
upd_ger_z64(cuDoubleComplex* a, const cuDoubleComplex* x, const cuDoubleComplex* y, int m, int n,
            int lda, int variant, cuDoubleComplex alpha) {
  opencuda::kernels::update_rankk_detail::UpdGerBody<cuDoubleComplex>(a, x, y, m, n, lda, variant,
                                                                      alpha);
}

// ── syr（6 形参：a, x, n, lda, uplo, alpha）──
extern "C" __global__ __launch_bounds__(256) void
upd_syr_f32(float* a, const float* x, int n, int lda, int uplo, float alpha) {
  opencuda::kernels::update_rankk_detail::UpdSyrBody<float>(a, x, n, lda, uplo, alpha);
}
extern "C" __global__ __launch_bounds__(256) void
upd_syr_f64(double* a, const double* x, int n, int lda, int uplo, double alpha) {
  opencuda::kernels::update_rankk_detail::UpdSyrBody<double>(a, x, n, lda, uplo, alpha);
}
extern "C" __global__ __launch_bounds__(256) void
upd_syr_c32(cuComplex* a, const cuComplex* x, int n, int lda, int uplo, cuComplex alpha) {
  opencuda::kernels::update_rankk_detail::UpdSyrBody<cuComplex>(a, x, n, lda, uplo, alpha);
}
extern "C" __global__ __launch_bounds__(256) void
upd_syr_z64(cuDoubleComplex* a, const cuDoubleComplex* x, int n, int lda, int uplo,
            cuDoubleComplex alpha) {
  opencuda::kernels::update_rankk_detail::UpdSyrBody<cuDoubleComplex>(a, x, n, lda, uplo, alpha);
}

// ── syr2（7 形参：a, x, y, n, lda, uplo, alpha）──
extern "C" __global__ __launch_bounds__(256) void
upd_syr2_f32(float* a, const float* x, const float* y, int n, int lda, int uplo, float alpha) {
  opencuda::kernels::update_rankk_detail::UpdSyr2Body<float>(a, x, y, n, lda, uplo, alpha);
}
extern "C" __global__ __launch_bounds__(256) void
upd_syr2_f64(double* a, const double* x, const double* y, int n, int lda, int uplo, double alpha) {
  opencuda::kernels::update_rankk_detail::UpdSyr2Body<double>(a, x, y, n, lda, uplo, alpha);
}
extern "C" __global__ __launch_bounds__(256) void
upd_syr2_c32(cuComplex* a, const cuComplex* x, const cuComplex* y, int n, int lda, int uplo,
             cuComplex alpha) {
  opencuda::kernels::update_rankk_detail::UpdSyr2Body<cuComplex>(a, x, y, n, lda, uplo, alpha);
}
extern "C" __global__ __launch_bounds__(256) void
upd_syr2_z64(cuDoubleComplex* a, const cuDoubleComplex* x, const cuDoubleComplex* y, int n,
             int lda, int uplo, cuDoubleComplex alpha) {
  opencuda::kernels::update_rankk_detail::UpdSyr2Body<cuDoubleComplex>(a, x, y, n, lda, uplo,
                                                                       alpha);
}

// ── hpr（5 形参：ap, x, n, uplo, alpha_real）──
extern "C" __global__ __launch_bounds__(256) void
upd_hpr_c32(cuComplex* ap, const cuComplex* x, int n, int uplo, float alpha) {
  opencuda::kernels::update_rankk_detail::UpdHprBodyC(ap, x, n, uplo, alpha);
}
extern "C" __global__ __launch_bounds__(256) void
upd_hpr_z64(cuDoubleComplex* ap, const cuDoubleComplex* x, int n, int uplo, double alpha) {
  opencuda::kernels::update_rankk_detail::UpdHprBodyZ(ap, x, n, uplo, alpha);
}

// ── hpr2（6 形参：ap, x, y, n, uplo, alpha_cplx）──
extern "C" __global__ __launch_bounds__(256) void
upd_hpr2_c32(cuComplex* ap, const cuComplex* x, const cuComplex* y, int n, int uplo,
             cuComplex alpha) {
  opencuda::kernels::update_rankk_detail::UpdHpr2BodyC(ap, x, y, n, uplo, alpha);
}
extern "C" __global__ __launch_bounds__(256) void
upd_hpr2_z64(cuDoubleComplex* ap, const cuDoubleComplex* x, const cuDoubleComplex* y, int n,
             int uplo, cuDoubleComplex alpha) {
  opencuda::kernels::update_rankk_detail::UpdHpr2BodyZ(ap, x, y, n, uplo, alpha);
}