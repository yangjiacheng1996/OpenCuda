// OpenCuda · 自写内核 · 复数 GEMM 3m（Karatsuba 3-multiply）的辅助内核
//
// 任务：T-cublas-gemm3m-localization · SA-0116（EP→real 质量批）
//
// ── 这个文件里有什么 ─────────────────────────────────────────────────────────
//
// 3m = Karatsuba 3-multiply 分解（SA-0115 probe_3m_karat 钉死：官方 3m = 标准
// 分解；SA-0116 probe_3m_shape 在 4 形状 × 4 trans × 双 dtype 复核成立）：
//
//   M1 = Ar·Br,  M2 = Ai·Bi,  M3 = (Ar+Ai)·(Br+Bi)
//   P_re = M1 − M2,  P_im = M3 − M1 − M2
//   D = alpha·(P_re + i·P_im) + beta·C
//
// 其中 Ar/Ai/Br/Bi 是 op(A)/op(B) 的实部/虚部。**transpose 与 deinterleave
// 可交换**：op(Ar_stored) = Re(op(A))（转置作用在存储布局上，拆部作用在元素
// 上，两者独立）→ 本文件只做「拆部 + 求和」，transpose 由 M1/M2/M3 的**实数
// GEMM 内核**（LaunchGemmFp32/Fp64，既有已验收内核）携带 trans 标志处理。
//
// 四颗内核（全部 grid-stride 元素级 —— 无 tile，内存带宽型）：
//   gemm_3m_split_fp32cplx    cuComplex   → (ar, ai, u=ar+ai)   实数 float
//   gemm_3m_split_fp64cplx    cuDoubleComplex → (ar, ai, u)     实数 double
//   gemm_3m_combine_fp32cplx  (m1,m2,m3) + C → D（复数标量乘写回，in-place）
//   gemm_3m_combine_fp64cplx  同上（double）
//
// 实部/虚部缓冲**紧凑列主序**（ld = rows）：split 内核把存储布局（ld = lda_in）
// 拆成紧凑布局 → 实数 GEMM 用紧凑 ld（= 存储行数）+ trans 标志 → 与
// Re(op(A))·Re(op(B)) 等价的实数乘。
//
// ── 口径（任务书红线 A）：3m = 容差 rtol=1e-2 ────────────────────────────────
//
//   3m 误差 > 4m 是算法固有（SA-0115 §3；SA-0116 探针：fp32 max|karat−3m|
//   ≤1.22e-4 @128×96×72、fp64 ≤4.26e-13）。单测容差：C 族 rtol=1e-2/atol=1e-3
//   （≥8× 裕量）；Z 族 rtol=1e-10/atol=1e-11（≥23× 裕量，fp64 档位）。
//   跨运行自洽保留（同内核同输入 → 逐位）。
//
// ── alpha == (0,0) 的 BLAS「不读」约定 ───────────────────────────────────────
//
//   combine 内核在 alpha==(0,0) 时**不读 m1/m2/m3**（编排层同时跳过 split 与
//   实数 GEMM —— 此时 m1/m2/m3 未初始化，读 NaN 位模式 × 0 = NaN 会污染结果；
//   与 4m 内核（gemm_complex_kernel.cu）的 alpha_nonzero 约定同款）。
//   beta==(0,0) → 不读 C（同 4m 约定）。
//
// ── in-place（d == c）────────────────────────────────────────────────────────
//
//   combine 逐元素「先读 c[i] 再写 d[i]」—— 同一线程同一元素，d==c 安全。
//
// extern "C" 必须（PTX 里要是 C 名，cuModuleGetFunction 才找得到）。
// 注释风格：只用 // 行注释。

#include <cuComplex.h>  // cuComplex（=float2）/ cuDoubleComplex（=double2）

// ── split 内核的启动几何（与启动器一致）──────────────────────────────────────
#define OPENCUDA_GEMM_3M_BLOCK 256

// ════════════════════════════════════════════════════════════════════════════
// gemm_3m_split_fp32cplx —— cuComplex 拆部（+ 求和 u = ar + ai）
//
// 输入：a 是存储矩阵（rows × cols 列主序，ld = lda_in ≥ rows）。
// 输出：ar / ai / u 都是紧凑列主序（rows × cols，ld = rows）。
// 下标：元素 (r, c) → 入 c*lda_in + r；出 t = r + c*rows（连续线程 → 连续
//       地址 —— 读写都合并访存）。
// ════════════════════════════════════════════════════════════════════════════
extern "C" __global__ void gemm_3m_split_fp32cplx(
    const cuComplex* __restrict__ a,
    float* __restrict__ ar,
    float* __restrict__ ai,
    float* __restrict__ u,
    int rows,
    int cols,
    int lda_in) {
  const long long total = static_cast<long long>(rows) * cols;
  const long long stride =
      static_cast<long long>(gridDim.x) * OPENCUDA_GEMM_3M_BLOCK;
  for (long long t = static_cast<long long>(blockIdx.x) * OPENCUDA_GEMM_3M_BLOCK +
                       threadIdx.x;
       t < total; t += stride) {
    const int r = static_cast<int>(t % rows);
    const int c = static_cast<int>(t / rows);
    const cuComplex z = a[static_cast<long long>(c) * lda_in + r];
    const float re = z.x;
    const float im = z.y;
    ar[t] = re;
    ai[t] = im;
    u[t] = re + im;
  }
}

// ════════════════════════════════════════════════════════════════════════════
// gemm_3m_split_fp64cplx —— cuDoubleComplex 拆部（+ 求和）
// ════════════════════════════════════════════════════════════════════════════
extern "C" __global__ void gemm_3m_split_fp64cplx(
    const cuDoubleComplex* __restrict__ a,
    double* __restrict__ ar,
    double* __restrict__ ai,
    double* __restrict__ u,
    int rows,
    int cols,
    int lda_in) {
  const long long total = static_cast<long long>(rows) * cols;
  const long long stride =
      static_cast<long long>(gridDim.x) * OPENCUDA_GEMM_3M_BLOCK;
  for (long long t = static_cast<long long>(blockIdx.x) * OPENCUDA_GEMM_3M_BLOCK +
                       threadIdx.x;
       t < total; t += stride) {
    const int r = static_cast<int>(t % rows);
    const int c = static_cast<int>(t / rows);
    const cuDoubleComplex z = a[static_cast<long long>(c) * lda_in + r];
    const double re = z.x;
    const double im = z.y;
    ar[t] = re;
    ai[t] = im;
    u[t] = re + im;
  }
}

// ════════════════════════════════════════════════════════════════════════════
// gemm_3m_combine_fp32cplx —— 重组 + 复数标量乘写回
//
// 输入：m1 / m2 / m3 都是 m × n 紧凑列主序（ld = m）；c 是 m × n（ld = ldc）。
// 输出：d（通常 == c，in-place）。
//   P_re = m1 − m2;  P_im = m3 − m1 − m2;  d = alpha·P + beta·c。
// 下标：线性 t → (i, j) = (t % m, t / m)；m1/m2/m3 用 t（紧凑），c/d 用
//       j*ldc + i —— 连续线程 → 连续地址（合并访存）。
// ════════════════════════════════════════════════════════════════════════════
extern "C" __global__ void gemm_3m_combine_fp32cplx(
    const float* __restrict__ m1,
    const float* __restrict__ m2,
    const float* __restrict__ m3,
    const cuComplex* __restrict__ c,
    cuComplex* __restrict__ d,
    int m,
    int n,
    int ldc,
    cuComplex alpha,
    cuComplex beta) {
  const long long total = static_cast<long long>(m) * n;
  const long long stride =
      static_cast<long long>(gridDim.x) * OPENCUDA_GEMM_3M_BLOCK;
  const bool alpha_nonzero = (alpha.x != 0.0f || alpha.y != 0.0f);
  const bool beta_nonzero = (beta.x != 0.0f || beta.y != 0.0f);
  for (long long t = static_cast<long long>(blockIdx.x) * OPENCUDA_GEMM_3M_BLOCK +
                       threadIdx.x;
       t < total; t += stride) {
    const int i = static_cast<int>(t % m);
    const int j = static_cast<int>(t / m);
    float p_re = 0.0f;
    float p_im = 0.0f;
    if (alpha_nonzero) {
      // alpha == 0 时**不读** m1/m2/m3（未初始化缓冲 —— 见文件头）。
      p_re = m1[t] - m2[t];
      p_im = m3[t] - m1[t] - m2[t];
    }
    float c_re = 0.0f;
    float c_im = 0.0f;
    const long long c_index = static_cast<long long>(j) * ldc + i;
    if (beta_nonzero) {
      c_re = c[c_index].x;
      c_im = c[c_index].y;
    }
    cuComplex value;
    value.x = alpha.x * p_re - alpha.y * p_im;
    value.y = alpha.x * p_im + alpha.y * p_re;
    if (beta_nonzero) {
      value.x += beta.x * c_re - beta.y * c_im;
      value.y += beta.x * c_im + beta.y * c_re;
    }
    d[c_index] = value;
  }
}

// ════════════════════════════════════════════════════════════════════════════
// gemm_3m_combine_fp64cplx —— 同上（double / cuDoubleComplex）
// ════════════════════════════════════════════════════════════════════════════
extern "C" __global__ void gemm_3m_combine_fp64cplx(
    const double* __restrict__ m1,
    const double* __restrict__ m2,
    const double* __restrict__ m3,
    const cuDoubleComplex* __restrict__ c,
    cuDoubleComplex* __restrict__ d,
    int m,
    int n,
    int ldc,
    cuDoubleComplex alpha,
    cuDoubleComplex beta) {
  const long long total = static_cast<long long>(m) * n;
  const long long stride =
      static_cast<long long>(gridDim.x) * OPENCUDA_GEMM_3M_BLOCK;
  const bool alpha_nonzero = (alpha.x != 0.0 || alpha.y != 0.0);
  const bool beta_nonzero = (beta.x != 0.0 || beta.y != 0.0);
  for (long long t = static_cast<long long>(blockIdx.x) * OPENCUDA_GEMM_3M_BLOCK +
                       threadIdx.x;
       t < total; t += stride) {
    const int i = static_cast<int>(t % m);
    const int j = static_cast<int>(t / m);
    double p_re = 0.0;
    double p_im = 0.0;
    if (alpha_nonzero) {
      p_re = m1[t] - m2[t];
      p_im = m3[t] - m1[t] - m2[t];
    }
    double c_re = 0.0;
    double c_im = 0.0;
    const long long c_index = static_cast<long long>(j) * ldc + i;
    if (beta_nonzero) {
      c_re = c[c_index].x;
      c_im = c[c_index].y;
    }
    cuDoubleComplex value;
    value.x = alpha.x * p_re - alpha.y * p_im;
    value.y = alpha.x * p_im + alpha.y * p_re;
    if (beta_nonzero) {
      value.x += beta.x * c_re - beta.y * c_im;
      value.y += beta.x * c_im + beta.y * c_re;
    }
    d[c_index] = value;
  }
}
