// OpenCuda · 自写内核 · tpttr/trttp 三角 packed↔full 转换（SA-0136）
//
// 任务：T-cublas-v1-l3-smallconv · SA-0136（阶段 3 批 12：tpttr/trttp 8 符号）
//
// ── 语义（全部 SA-0136 探针钉死，2026-12-15，~/sa0136/probe/probe_conv.cc）──────
//
//   **packed 布局 H0（SA-0134/0135 同款，本批独立重验）**：
//     uplo=L（0）：列主序下三角，列 j 存 rows j..n-1，
//       slot(i,j) = i + j*(2n-j-1)/2（i>=j）；
//     uplo=U（1）：列主序上三角，列 j 存 rows 0..j，
//       slot(i,j) = j*(j+1)/2 + i（i<=j）。
//     证据：layout 探针 4 类型 × 2 uplo × n{1,2,5} × lda{n,n+2}：
//     H0 bad=0；竞争映射 H1（行主序）bad=10、swap（三角互换）bad=13 —— 全分离。
//
//   **tpttr（AP packed → A full）**：只写 uplo 三角；非 uplo 三角**原样保留**
//     （sentinel 探针：other_same=全部，zero=0，other_other=0）；lda padding
//     （rows n..lda-1）**原样保留**（padwrite=0）。纯搬运 → 逐位。
//   **trttp（A full → AP packed）**：只读 uplo 三角。纯搬运 → 逐位。
//   **round-trip**：trttp(tpttr(A)) 的 uplo 三角 ≡ A；tpttr(trttp(p)) ≡ p
//     （8 组合 tri_diff=0 / p_same=1 逐位）。
//
//   **in-place**：官方支持 A==AP（inplace 探针 4 类型 bad=0）。本内核不表达
//   混叠（family 层 overlap 判据拒绝 → 转发官方，忠实保持官方 in-place 行为）。
//
// ── 并行与确定性 ────────────────────────────────────────────────────────────
//
//   纯 element-wise 搬运：grid-stride 一元素一线程（total = n*lda，含 padding
//   行；非三角/padding 不写）。固定索引序 → 跨运行逐位自洽。无累加、无舍入、
//   无 FMA → 理论逐位 = 官方（探针证实）。
//
// ── 形参顺序 = 启动器 tpttr_trttp_launcher.cc 的 kernel_params（逐字一致）──────
//   extern "C" 必须（PTX 里是 C 名，cuModuleGetFunction 按 C 名找）。
//   注释风格：只用 // 行注释。

#include <cuComplex.h>  // cuComplex / cuDoubleComplex

namespace opencuda {
namespace kernels {
namespace tpttrtrttp_detail {

// 统一转换主体。packed_to_full=true → tpttr（AP→A）；false → trttp（A→AP）。
// src/dst 的元素类型由 T 决定；索引按 full 侧 n*lda 展开（padding 行跳过）。
template <typename T>
__device__ __forceinline__ void ConvertBody(const T* src, T* dst, int n, int lda, int uplo,
                                            bool packed_to_full) {
  const int total = n * lda;
  const int stride = gridDim.x * blockDim.x;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    const int j = idx / lda;  // 列（0..n-1）
    const int i = idx % lda;  // 行（0..lda-1；i>=n 为 padding，跳过）
    if (i >= n) continue;
    const bool in_tri = (uplo == 0) ? (i >= j) : (i <= j);
    if (!in_tri) continue;
    int slot;
    if (uplo == 0) {
      slot = i + j * (2 * n - j - 1) / 2;
    } else {
      slot = j * (j + 1) / 2 + i;
    }
    const int full = i + j * lda;
    if (packed_to_full) {
      dst[full] = src[slot];
    } else {
      dst[slot] = src[full];
    }
  }
}

}  // namespace tpttrtrttp_detail
}  // namespace kernels
}  // namespace opencuda

// ════════════════════════════════════════════════════════════════════════════
// extern "C" 入口（8 个 = 2 操作 × 4 类型）。形参顺序 = 启动器 kernel_params。
// grid-stride（启动器配置）；内核无固定 grid 假设。
// ════════════════════════════════════════════════════════════════════════════

// ── tpttr（AP packed → A full；5 形参：ap, a, n, lda, uplo）──
extern "C" __global__ void tpttr_f32(const float* ap, float* a, int n, int lda, int uplo) {
  opencuda::kernels::tpttrtrttp_detail::ConvertBody<float>(ap, a, n, lda, uplo, true);
}
extern "C" __global__ void tpttr_f64(const double* ap, double* a, int n, int lda, int uplo) {
  opencuda::kernels::tpttrtrttp_detail::ConvertBody<double>(ap, a, n, lda, uplo, true);
}
extern "C" __global__ void tpttr_c32(const cuComplex* ap, cuComplex* a, int n, int lda, int uplo) {
  opencuda::kernels::tpttrtrttp_detail::ConvertBody<cuComplex>(ap, a, n, lda, uplo, true);
}
extern "C" __global__ void tpttr_z64(const cuDoubleComplex* ap, cuDoubleComplex* a, int n, int lda,
                                     int uplo) {
  opencuda::kernels::tpttrtrttp_detail::ConvertBody<cuDoubleComplex>(ap, a, n, lda, uplo, true);
}

// ── trttp（A full → AP packed；5 形参：a, ap, n, lda, uplo）──
extern "C" __global__ void trttp_f32(const float* a, float* ap, int n, int lda, int uplo) {
  opencuda::kernels::tpttrtrttp_detail::ConvertBody<float>(a, ap, n, lda, uplo, false);
}
extern "C" __global__ void trttp_f64(const double* a, double* ap, int n, int lda, int uplo) {
  opencuda::kernels::tpttrtrttp_detail::ConvertBody<double>(a, ap, n, lda, uplo, false);
}
extern "C" __global__ void trttp_c32(const cuComplex* a, cuComplex* ap, int n, int lda, int uplo) {
  opencuda::kernels::tpttrtrttp_detail::ConvertBody<cuComplex>(a, ap, n, lda, uplo, false);
}
extern "C" __global__ void trttp_z64(const cuDoubleComplex* a, cuDoubleComplex* ap, int n, int lda,
                                     int uplo) {
  opencuda::kernels::tpttrtrttp_detail::ConvertBody<cuDoubleComplex>(a, ap, n, lda, uplo, false);
}
