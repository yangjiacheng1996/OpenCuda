// OpenCuda · 自写内核 · hermitian packed matrix-vector（Chpmv/Zhpmv 两数值域）
//
// 任务：T-cublas-v1-l1-ex-family · SA-0117（类 (iii) 爬坡第八 batch）
//
// ── 语义（官方公开文档 + 头文件 + **值级探针**钉死，2026-12-10 ~/sa0117/probe/）──
//
//   y := alpha·A·x + beta·y，A 为 hermitian packed（紧存储 n(n+1)/2 元素，无 lda
//   参数 —— 官方签名 cublas_api.h CUDA 13.0 实核）：
//   * packed 布局（basic_l/basic_u 探钉）：
//       uplo=L：col j 存 A[j..n-1][j]，col j 起点 = j·n − j(j−1)/2；
//       uplo=U：col j 存 A[0..j][j]，col j 起点 = j(j+1)/2；
//   * hermitian 补全（basic_u 探针钉死共轭方向）：未存储侧 = conj(转置元素)
//     —— U 模式 x=[1,0,0]、A01=-i → y1=+i（conj(A01)），非原值 -i；
//   * 对角**只取实部**（diag_imag 探针：A00=(2,5) → y0=(2,0) —— 虚部丢弃，
//     BLAS hermitian 规范「对角为实」的实现口径）；
//   * alpha/beta 短状态机（**与 beta 耦合** —— 2026-12-10 探针 5 观察钉死，
//     alpha0_notread / alpha0_beta0 / a0b0_clean / a0b0_anan / a0b0_xnan /
//     beta0_notread_clean）：
//       beta != 0：alpha==0 → 短路（acc:=0，A/x 不读；NaN 垃圾不传播）；
//                  alpha!=0 → 正常全读。y 读。
//       beta == 0：**无 alpha 短路**（A/x 恒读 —— A 或 x 的 NaN 经 0·acc 传播到
//                  y（GPU 0·NaN=NaN，IEEE）；acc 干净 → y 写零）。y **不读**
//                  （y=NaN 垃圾下输出干净）。y = alpha·acc。
//     本内核复刻此 observable 行为（NaN 传播路径 + 读/写约定）—— 非内部实现
//     细节复刻（官方内部大概率按标量值分派路径，同 SA-0114「按 n 分档」）。
//   * 步长：incx/incy > 0 准入（负步长官方「跨度内反向」约定 —— 本批转发，
//     negstride 探针实证与 SA-0111 copy 同款但族内不同 → 沿先例转发不赌）。
//
// ── 容差口径（gemm 先例：matvec 累加序天然实现相关 → 容差而非逐位）──────────────
//
//   官方 hpmv **逐位确定**（det 探针 2 trial 一致）但累加序净室不可复刻
//   （= SA-0114 dot/nrm2 同款签名：序固定 ≠ 序可复刻）→ 本地内核用**自己的固定序**
//   （c 升序逐行），与官方用容差对照（探针实测：fp32 官方 vs fp32 CPU 顺序参考
//   relerr=2.7e-7 / vs fp64 参考 1.9e-7；fp64 官方 vs fp64 参考 4.2e-16 →
//   单测容差 fp32 rtol=1e-5（≥35× 裕量）/ fp64 rtol=1e-10）；**跨运行自洽保留**
//   （同内核同输入逐位一致 —— 固定循环序，单测断言）。
//
// ── 内核结构 ─────────────────────────────────────────────────────────────────
//
//   每线程算一行：r = blockIdx·256 + tid；内层 c 升序读 A[r][c]（packed 索引 +
//   hermitian 补全 + 对角实部）× x[c] 复数乘加；y[r] = alpha·acc + beta·y[r]。
//   grid = ceil(n/256)（n 大 → 多块并行）；无共享内存（行独立）；无 atomics。
//   alpha/beta：HOST 指针模式（准入保证）→ 主机侧读复数标量 → 分量拆 float/double
//   传值入内核（DEVICE 模式一律转发 —— SA-0113 d3 政策）。
//   复数布局：cuComplex = float2、cuDoubleComplex = double2（re 在 2i、im 在 2i+1）
//   —— 内核把 AP/x/y 当 T*（分量指针）按 2·slot / 2·slot+1 索引（reduce_kernel 同款）。
//
// ── GLOB+PTX 模式（照 reduce_kernel.cu 先例）────────────────────────────────
//   本文件只有 __global__ 内核，由 CMake 编成 PTX 内嵌进产物；运行时驱动
//   cuModuleLoadData 加载。extern "C" 入口名 = 启动器 hpmv_launcher.cc 里
//   cuModuleGetFunction 的查找名。

#include <cuda_runtime.h>

namespace opencuda {
namespace kernels {
namespace hpmv_detail {

// 复数乘加（acc += a·v）：re' = re + ar·vr − ai·vi；im' = im + ar·vi + ai·vr。
template <typename T>
__device__ __forceinline__ void CplxAcc(T& acc_re, T& acc_im, T ar, T ai, T vr, T vi) {
  acc_re += ar * vr - ai * vi;
  acc_im += ar * vi + ai * vr;
}

// hermitian packed 矩阵元 A[r][c] 提取（布局 + 补全 + 对角实部 —— 探针钉死）。
//   uplo：0 = lower，1 = upper。返回 (re, im)。
template <typename T>
__device__ __forceinline__ void PackedAt(const T* AP, long long n, int uplo, long long r,
                                         long long c, T* re, T* im) {
  if (r == c) {
    // 对角：L → col r 起点（offset 0）；U → col r 起点 + r。**只取实部**。
    const size_t k = uplo
        ? ((size_t)r * (size_t)(r + 1) / 2 + (size_t)r)
        : ((size_t)r * (size_t)n - (size_t)r * (size_t)(r - 1) / 2);
    *re = AP[2 * k];
    *im = T(0);
  } else if (r > c) {
    if (!uplo) {
      // L：下三角直存 —— col c 起点 + (r − c)。
      const size_t k = (size_t)c * (size_t)n - (size_t)c * (size_t)(c - 1) / 2
                       + (size_t)(r - c);
      *re = AP[2 * k];
      *im = AP[2 * k + 1];
    } else {
      // U：A[r][c]（r>c）未存 → conj(A[c][r])，A[c][r] 上三角存 col r offset c。
      const size_t k = (size_t)r * (size_t)(r + 1) / 2 + (size_t)c;
      *re = AP[2 * k];
      *im = -AP[2 * k + 1];
    }
  } else {
    // r < c
    if (uplo) {
      // U：上三角直存 —— col c 起点 + r。
      const size_t k = (size_t)c * (size_t)(c + 1) / 2 + (size_t)r;
      *re = AP[2 * k];
      *im = AP[2 * k + 1];
    } else {
      // L：A[r][c]（r<c）未存 → conj(A[c][r])，A[c][r] 下三角存 col r offset (c−r)。
      const size_t k = (size_t)r * (size_t)n - (size_t)r * (size_t)(r - 1) / 2
                       + (size_t)(c - r);
      *re = AP[2 * k];
      *im = -AP[2 * k + 1];
    }
  }
}

// hpmv body：y[r] = alpha·Σ_c A[r][c]·x[c] + beta·y[r]（每线程一行；c 升序固定序）。
//
// ── alpha/beta 短状态机（2026-12-10 探针钉死，5 观察全吻合 —— **与 beta 耦合**）──
//
//   beta != 0：alpha==0 → **短路**（acc:=0，A/x 不读 —— alpha0_notread 探针：
//              NaN 垃圾下 y=beta·y 不变）；alpha!=0 → 正常全读。y 读。
//   beta == 0：**无 alpha 短路**（A/x 恒读 —— a0b0_anan/a0b0_xnan 探针：A 或 x
//              的 NaN 经 0·acc 传播到 y（GPU 0·NaN=NaN，IEEE）；a0b0_clean 探针：
//              acc 干净 → y=0 写零）。y **不读**（beta0_notread_clean 探针：y=NaN
//              垃圾下输出干净）。y = alpha·acc。
//   ⚠ 这是「可观察行为」复刻（NaN 传播路径 + 读/写约定），非内部实现细节 ——
//     官方内部大概率是按 (alpha==0, beta==0) 分派的 kernel/路径（同 SA-0114
//     「按 n 分档」的标量值版），我们只钉 observable 行为。
template <typename T>
__device__ __forceinline__ void HpmvBody(const T* AP, long long n, int uplo, T ar, T ai,
                                         const T* x, long long incx, T br, T bi, T* y,
                                         long long incy) {
  const long long r = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
  if (r >= n) return;
  const bool alpha_zero = (ar == T(0) && ai == T(0));
  const bool beta_zero = (br == T(0) && bi == T(0));
  const long long slot = r * incy;
  T acc_re = T(0), acc_im = T(0);
  if (beta_zero) {
    // beta==0 路径：acc = A·x 恒算（A/x 读，NaN 经 0·acc 传播）；y 不读。
    for (long long c = 0; c < n; ++c) {
      T a_re, a_im;
      PackedAt<T>(AP, n, uplo, r, c, &a_re, &a_im);
      const long long xslot = c * incx;
      CplxAcc<T>(acc_re, acc_im, a_re, a_im, x[2 * xslot], x[2 * xslot + 1]);
    }
    y[2 * slot] = ar * acc_re - ai * acc_im;
    y[2 * slot + 1] = ar * acc_im + ai * acc_re;
  } else {
    // beta!=0 路径：alpha==0 短路 A/x（acc 保持 0）；y 读。
    if (!alpha_zero) {
      for (long long c = 0; c < n; ++c) {
        T a_re, a_im;
        PackedAt<T>(AP, n, uplo, r, c, &a_re, &a_im);
        const long long xslot = c * incx;
        CplxAcc<T>(acc_re, acc_im, a_re, a_im, x[2 * xslot], x[2 * xslot + 1]);
      }
    }
    const T yr = y[2 * slot], yi = y[2 * slot + 1];
    y[2 * slot] = ar * acc_re - ai * acc_im + (br * yr - bi * yi);
    y[2 * slot + 1] = ar * acc_im + ai * acc_re + (br * yi + bi * yr);
  }
}

}  // namespace hpmv_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（2 个）。名字 = 启动器 cuModuleGetFunction 的查找名。
// AP/x/y 用 T*（分量指针；re 在 2i、im 在 2i+1）。alpha/beta 分量传值。
// blockDim 由启动器固定为 256。
// ════════════════════════════════════════════════════════════════════════════

using opencuda::kernels::hpmv_detail::HpmvBody;

// ── hpmv · c32（Chpmv；cuComplex 分量）────────────────────────────────────────
extern "C" __global__ void op_hpmv_c32(const float* AP, long long n, int uplo, float ar,
                                       float ai, const float* x, long long incx, float br,
                                       float bi, float* y, long long incy) {
  HpmvBody<float>(AP, n, uplo, ar, ai, x, incx, br, bi, y, incy);
}
// ── hpmv · c64（Zhpmv；cuDoubleComplex 分量）──────────────────────────────────
extern "C" __global__ void op_hpmv_c64(const double* AP, long long n, int uplo, double ar,
                                       double ai, const double* x, long long incx, double br,
                                       double bi, double* y, long long incy) {
  HpmvBody<double>(AP, n, uplo, ar, ai, x, incx, br, bi, y, incy);
}
