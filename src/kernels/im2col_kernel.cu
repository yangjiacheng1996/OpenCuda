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

// ── SA-0138 · N 维 im2col（2D/3D × fp32/fp16/bf16 的统一内核）────────────────
//
// 与上面 fp32-2D 内核的关系：**公式逐字同源**（cudnn_conv_plan.h 的
// SplitIm2ColColumn/SplitIm2ColRow/Im2ColSourceIndex 与 3D 平行公式），
// 差异只有三点：
//
//   1. **元素是字节搬运**（element_size = 2 或 4）：im2col 只做「收集」不做
//      算术 → fp16/bf16 的位模式原样搬运即可（GEMM 内核按自己的类型解读）；
//      fp32 走同一内核时行为与类型化读取一致（4 字节整体拷贝）；
//   2. **spatial_dims 参数化**（2 或 3）：2D 分支的下标分解与上面内核**逐字
//      一致**；3D 分支按 cudnn_conv_plan.h 的 3D 公式（j = (c*T+t)*R*S + r*S+s，
//      pq = (pd*PH+ph)*PW + pw）；
//   3. 既有 fp32+2D 生产路径**不用本内核**（cudnn_conv_exec.cc 对
//      fp32+2D 仍走上面的 im2col_kernel —— 零行为改变红线）。
//
// ⚠️ 索引一律 64 位（与上面内核同一理由：J*PQ 极端形状下 int32 会溢出）。
// ⚠️ x/col 的对齐：元素边界天然对齐（框架张量的 data_ptr 至少按元素大小对齐；
//    col 来自 cuMemAlloc）→ uint16/uint32 读写安全。
extern "C" __global__ void im2col_nd_kernel(
    const void* x_ptr,
    void* col_ptr,
    int spatial_dims,     // 2 或 3（启动器校验；2 时 d/t/pd 参数不被读取）
    int element_size,     // 2 或 4（启动器校验）
    int c_count,
    int d_size,           // X 深度（3D；2D 传 1 占位）
    int h_size,
    int w_size,
    int t_size,           // W kernel 深度（3D；2D 传 1 占位）
    int r_size,
    int s_size,
    int pd_size,          // Y 深度（3D；2D 传 1 占位）
    int p_size,
    int q_size,
    int stride_d,
    int stride_h,
    int stride_w,
    int pad_d,
    int pad_h,
    int pad_w,
    int dilation_d,
    int dilation_h,
    int dilation_w,
    int batch_index,
    long long total) {     // J * PQ
  const long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
  const long long start = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

  const bool is_3d = (spatial_dims == 3);

  // J 与 PQ（64 位）
  const long long rs_count = static_cast<long long>(r_size) * s_size;
  const long long j_per_c = is_3d ? static_cast<long long>(t_size) * rs_count : rs_count;
  const long long hw_count = static_cast<long long>(p_size) * q_size;
  const long long pq_count = is_3d ? static_cast<long long>(pd_size) * hw_count : hw_count;

  const char* x_bytes = static_cast<const char*>(x_ptr);
  char* col_bytes = static_cast<char*>(col_ptr);

  for (long long index = start; index < total; index += stride) {
    // 线性下标 → (j, pq)
    const long long j = index / pq_count;
    const long long pq = index - j * pq_count;

    long long c = 0;
    long long t = 0;
    long long r = 0;
    long long s = 0;
    long long pd = 0;
    long long ph = 0;
    long long pw = 0;

    if (is_3d) {
      // j → (c, t, r, s)：j = (c*T + t)*R*S + r*S + s（cudnn_conv_plan.h 逐字）
      const long long trs = j_per_c;
      c = j / trs;
      const long long rest = j - c * trs;
      t = rest / rs_count;
      const long long rest2 = rest - t * rs_count;
      r = rest2 / s_size;
      s = rest2 - r * s_size;
      // pq → (pd, ph, pw)：pq = (pd*PH + ph)*PW + pw
      pd = pq / hw_count;
      const long long rest3 = pq - pd * hw_count;
      ph = rest3 / q_size;
      pw = rest3 - ph * q_size;
    } else {
      // 2D：与上面 im2col_kernel 逐字一致
      c = j / rs_count;
      const long long rs = j - c * rs_count;
      r = rs / s_size;
      s = rs - r * s_size;
      ph = pq / q_size;
      pw = pq - ph * q_size;
    }

    // 源坐标（越界 → 写 0，这就是 padding 的实现）
    const long long ih = ph * stride_h + r * dilation_h - pad_h;
    const long long iw = pw * stride_w + s * dilation_w - pad_w;
    long long id = 0;
    bool valid;
    if (is_3d) {
      id = pd * stride_d + t * dilation_d - pad_d;
      valid = (id >= 0 && id < d_size) && (ih >= 0 && ih < h_size) &&
              (iw >= 0 && iw < w_size);
    } else {
      valid = (ih >= 0 && ih < h_size) && (iw >= 0 && iw < w_size);
    }

    const long long out_offset = index * element_size;
    if (valid) {
      const long long x_index = is_3d
          ? ((((static_cast<long long>(batch_index) * c_count + c) * d_size + id) * h_size +
              ih) * w_size + iw)
          : (((static_cast<long long>(batch_index) * c_count + c) * h_size + ih) * w_size + iw);
      const long long in_offset = x_index * element_size;
      // 字节搬运（element_size ∈ {2,4}；按字宽整体读写 —— 对齐已保证）。
      if (element_size == 4) {
        unsigned int value = 0;
        __builtin_memcpy(&value, x_bytes + in_offset, 4);
        __builtin_memcpy(col_bytes + out_offset, &value, 4);
      } else {
        unsigned short value = 0;
        __builtin_memcpy(&value, x_bytes + in_offset, 2);
        __builtin_memcpy(col_bytes + out_offset, &value, 2);
      }
    } else {
      // 越界 → 全零（padding 的实现；与类型化内核的 value=0 逐字节一致）。
      for (int b = 0; b < element_size; ++b) {
        col_bytes[out_offset + b] = 0;
      }
    }
  }
}
