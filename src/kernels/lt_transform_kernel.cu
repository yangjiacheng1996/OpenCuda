// OpenCuda · 自写内核 · cublasLtMatrixTransform 的 fp32 布局转换核
// （C = alpha·op(A) + beta·op(B) —— 逐元素，内存序/转置由 flags 描述）
//
// 任务：T-cublaslt-matrixtransform · SA-0153
//
// ── 这个文件里有什么 / 没有什么 ─────────────────────────────────────────────
//
// 有：**只有** `__global__` 内核。
// 没有：任何 host 代码 —— host 代码在 lt_transform_launcher.cc（CUDA 驱动 API）。
// 内核被编译成 PTX（nvcc -ptx -arch=compute_80），运行时由驱动 cuModuleLoadData
// 加载（与 gemm_kernel.cu 同一套机制，见 CMakeLists.txt「自写内核」一节）。
//
// ── 语义（探针钉死，SA-0153 ~/sa0153/probe_out/sem.log：64 组合全 bitwise）──
//
// 逻辑矩阵形状 = Cdesc 的 rows × cols（与内存序无关）；op(A)/op(B) 必须同形。
//
//   op(A)(r, c) = trans_a ? A_stored(c, r) : A_stored(r, c)
//   op(B)(r, c) = trans_b ? B_stored(c, r) : B_stored(r, c)
//   C_stored(r, c) = 结果（按 Cdesc 的内存序存放）
//
// 存储下标（与 gemm_kernel.cu 的「记忆法」一致：转置对调下标分量）：
//   存储坐标 (sr, sc)：ROW → idx = sr*ld + sc；COL → idx = sc*ld + sr。
//
// ── NaN「不读」语义（探针钉死，tol.log 的 N1–N4）───────────────────────────
//
//   * alpha == 0 → **不读 A**（官方 N1：A 全 NaN 时输出干净 = beta·op(B)）；
//   * beta  == 0 → **不读 B**（官方 N2：同构）；
//   * alpha == 0 且 beta == 0 → 输出 **0.0**（官方 N3：C 预填 7.0 → 输出 0，
//     即 C 也不读、全零写入）；
//   * **C 永不读**（官方 N4：C 预填 NaN → 输出干净；C 是纯输出）。
//
// ── 算术（确定性优先）───────────────────────────────────────────────────────
//
// av = alpha*a; bv = beta*b; out = av + bv —— **分开三条语句**：
// 不写成 alpha*a + beta*b 的单表达式 → 编译器（nvcc -fmad=true / gcc
// -ffp-contract=fast）不会收缩成 FMA → 与「分开舍入」的参照逐位可对齐，
// 且本内核**无 atomic、求和序固定**（逐元素独立）→ 重跑 bitwise 全等。
// 与官方（可能用 FMA）的差异 ≤ 1–2 ulp → fp32 容差档余量巨大（tol.log：
// 官方自身 vs double 参照 maxAbs ≤ 2.9e-6 @ 值域 ~10）。

#include "lt_transform_launcher.h"

// 标志位**唯一来源** = lt_transform_launcher.h 的 LtTransformFlag 枚举
// （gemm_kernel.cu 同款：内核与启动器两个翻译单元共用一份定义，值不可能漂移）。

// extern "C" 是**必须**的：否则 PTX 里是 mangled 名，cuModuleGetFunction
// 按 C 名找不到（gemm_kernel.cu 的同款坑，PM 实测）。
extern "C" __global__ void lt_transform_fp32(const float* a, const float* b, float* c,
                                             int rows, int cols, long long lda,
                                             long long ldb, long long ldc, int flags,
                                             float alpha, float beta) {
  const long long total = (long long)rows * (long long)cols;
  const long long stride = (long long)gridDim.x * (long long)blockDim.x;
  const bool trans_a = (flags & opencuda::kernels::kLtTransformFlagTransA) != 0;
  const bool trans_b = (flags & opencuda::kernels::kLtTransformFlagTransB) != 0;
  const bool row_a = (flags & opencuda::kernels::kLtTransformFlagRowA) != 0;
  const bool row_b = (flags & opencuda::kernels::kLtTransformFlagRowB) != 0;
  const bool row_c = (flags & opencuda::kernels::kLtTransformFlagRowC) != 0;

  for (long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
       idx < total; idx += stride) {
    const int r = (int)(idx / (long long)cols);
    const int cc = (int)(idx % (long long)cols);

    // op(A)(r, cc) 的存储下标（转置对调分量；ROW/COL 决定 ld 乘谁）。
    const int as_r = trans_a ? cc : r;
    const int as_c = trans_a ? r : cc;
    const long long a_idx =
        row_a ? (long long)as_r * lda + (long long)as_c : (long long)as_c * lda + (long long)as_r;

    const int bs_r = trans_b ? cc : r;
    const int bs_c = trans_b ? r : cc;
    const long long b_idx =
        row_b ? (long long)bs_r * ldb + (long long)bs_c : (long long)bs_c * ldb + (long long)bs_r;

    const long long c_idx =
        row_c ? (long long)r * ldc + (long long)cc : (long long)cc * ldc + (long long)r;

    float av = 0.0f;
    float bv = 0.0f;
    if (alpha != 0.0f) {
      av = alpha * a[a_idx];  // alpha==0 → 不读 A（官方 N1 钉死）
    }
    if (beta != 0.0f) {
      bv = beta * b[b_idx];  // beta==0 → 不读 B（官方 N2 钉死）
    }
    // alpha==beta==0 → av+bv = 0.0（官方 N3 钉死）；C 只写不读（N4）。
    c[c_idx] = av + bv;
  }
}
