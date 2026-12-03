// OpenCuda · 自写内核 · im2col（把卷积的输入摊平成 GEMM 需要的矩阵）
//
// 任务：T-m3-cudnn-conv-own · SA-0029
//
// ── 这个文件里有什么 / 没有什么 ──────────────────────────────────────────────
//
// 有：**只有** `__global__` 内核。
// 没有：任何 host 代码 —— host 代码在 im2col_launcher.cc（CUDA 驱动 API）。
//
// 内核被编译成 **PTX**（nvcc -ptx -arch=compute_80），运行时由 CUDA 驱动
// 用 cuModuleLoadData 加载 —— 与 gemm_kernel.cu 同一套机制（理由见
// CMakeLists.txt「自写内核」一节）。
//
// ── 语义（与 cudnn_conv_plan.h 里的纯函数逐字对齐）─────────────────────────
//
// cuDNN 的 CROSS_CORRELATION（PyTorch 的 Conv2d 就是它）：
//
//   Y[n,k,p,q] = alpha * Σ_{c,r,s} X[n, c, p*sh + r*dh - ph, q*sw + s*dw - pw]
//                            * W[k,c,r,s]
//              + beta * Y_old[n,k,p,q]
//
// im2col 把上式里的「输入片段」摊平成一个矩阵 **col[J][P*Q]**：
//
//   j       = c*R*S + r*S + s          （J = C*R*S 列）
//   pq      = p*Q + q                  （P*Q 行）
//   col[j][pq] = X[batch, c, p*sh + r*dh - ph, q*sw + s*dw - pw]
//                （越界 → 0，这就是 padding）
//
// 于是卷积变成一次 GEMM（**每个 batch 一份**）：
//
//   Y[batch] = alpha * W[K][J] * col[J][P*Q] + beta * Y_old[batch]
//
//   m = K, n = P*Q, k = J；A = W（行主序 lda=J）；B = col（行主序 ldb=P*Q）；
//   C = D = Y + batch*K*P*Q（行主序 ldd=P*Q）。
//
// ⚠️ **j 的排布顺序很关键**：j = c*R*S + r*S + s 意味着 GEMM 的 K 维累加顺序
//    是「c 外层、r 中层、s 内层」—— 与直接卷积的累加顺序**逐字一致**
//    → 同样的浮点结果（单测里用「容差 0」逐元素比对，见
//    tests/unit/cudnn/test_cudnn_conv_plan.cc）。
//
// ── 并行化 ──────────────────────────────────────────────────────────────────
//
// 一维网格 + grid-stride loop：总元素数 = J * P * Q（最大约 1.8M，实测形状）。
// 每个线程算一个元素 → 完全无冲突、无共享内存。
//
// ⚠️ **索引用 64 位**：J*P*Q 用 int32 在极端形状下会溢出（虽然实测不会），
//    而 long long 在 sm_80 上只是一对寄存器运算，代价可忽略。

extern "C" __global__ void im2col_kernel(
    const float* x_ptr,
    float* col_ptr,
    int c_count,
    int h_size,
    int w_size,
    int r_size,
    int s_size,
    int p_size,
    int q_size,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int batch_index,
    long long total) {
  const long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
  const long long start = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

  const long long pq_count = static_cast<long long>(p_size) * q_size;
  const long long rs_count = static_cast<long long>(r_size) * s_size;

  for (long long index = start; index < total; index += stride) {
    // 线性下标 → (j, pq)
    const long long j = index / pq_count;
    const long long pq = index - j * pq_count;

    // pq → (p, q)
    const long long p = pq / q_size;
    const long long q = pq - p * q_size;

    // j → (c, r, s)
    const long long c = j / rs_count;
    const long long rs = j - c * rs_count;
    const long long r = rs / s_size;
    const long long s = rs - r * s_size;

    // 源坐标（可能越界 → 写 0，这就是 padding 的实现）
    const long long ih = p * stride_h + r * dilation_h - pad_h;
    const long long iw = q * stride_w + s * dilation_w - pad_w;

    float value = 0.0f;
    if (ih >= 0 && ih < h_size && iw >= 0 && iw < w_size) {
      const long long x_index =
          (((static_cast<long long>(batch_index) * c_count + c) * h_size + ih) * w_size + iw);
      value = x_ptr[x_index];
    }
    col_ptr[index] = value;
  }
}
