// OpenCuda · 自写内核 · BatchNormalization 推理（elementwise，fp32）
//
// 任务：T-cudnn-observed-ops · SA-0102（cudnn 观测面算子批 W→T 第一批）
//
// ── 这个文件里有什么 / 没有什么 ──────────────────────────────────────────────
//
// 有：**只有** `__global__` 内核。
// 没有：任何 host 代码 —— host 代码在 bn_inference_launcher.cc（CUDA 驱动 API）。
//
// 内核被编译成 **PTX**（nvcc -ptx -arch=compute_80），运行时由 CUDA 驱动
// 用 cuModuleLoadData 加载 —— 与 im2col_kernel.cu 同一套机制。
//
// ── 语义（官方公开头 cudnn_ops_v9.h 的文档公式 + SA-0102 差分探针实测）──────
//
//   cudnnBatchNormalizationForwardInference 的文档公式：
//     y[i] = bnScale[k]*(x[i]-estimatedMean[k])/sqrt(epsilon+estimatedVariance[k])
//            + bnBias[k]        （k 按 mode 索引，见下）
//
//   准入面（cudnn_bn_inference.cc）已把 alpha/beta 钉死为 1.0/0.0
//   （官方实测：alpha/beta 是 **const float***，完整语义是
//     y = alpha*(norm + bias) + beta*y_old；alpha=1/beta=0 时退化为上式），
//   所以本内核**不含** alpha/beta  blend —— 那是准入面的事，不是内核的事。
//
//   k 的索引（mode，官方枚举 cudnnBatchNormMode_t）：
//     * SPATIAL(1)      ：stats 形状 [1,C,1,1] → k = c（每通道一份统计量）；
//     * PER_ACTIVATION(0)：stats 形状 [1,C,H,W] → k = c*H*W + h*W + w
//                          （= 线性下标对 C*H*W 取模；stats 对 N 广播）。
//
//   ⚠️ **只支持 fp32**：官方 legacy API 实测拒绝一切 HALF 组合
//   （全 HALF 描述符 → rc=2000；half-x + float-stats → rc=2000，SA-0102 探针）。
//   非 FLOAT 的调用由准入面转发放行（官方自己回 2000，行为一致）。
//
// ── 布局与并行化 ────────────────────────────────────────────────────────────
//
//   x/y 都是 **NCHW 连续**（准入面核对 stride）；stats 四个张量按其描述符
//   形状连续存放（SPATIAL：C 个元素；PER_ACTIVATION：C*H*W 个元素）。
//
//   一维网格 + grid-stride loop（im2col_kernel.cu 同款）：每线程一个输出元素，
//   完全无冲突、无共享内存。**不用 __restrict__**（y 可能与 x 别名 ——
//   in-place 推理合法；同下标先读后写，别名安全）。
//
//   索引用 64 位（N*C*H*W 极端形状下 int32 会溢出；sm_80 上代价可忽略）。
//
// ── 数值（红线 A：容差档 = tolerance.json 的 libcudnn 库级档 1e-5/1e-5）──────
//
//   fp32 逐步算术：t = (x - mean) / sqrt(var + eps)；y = scale*t + bias。
//   SA-0102 探针实测：官方输出 vs 主机 double 参考的最大绝对差 ≤ 2.6e-6
//   （fp32 舍入量级）→ 本内核同量级，档内。

extern "C" __global__ void bn_inference_kernel(
    const float* x_ptr,
    float* y_ptr,
    const float* scale_ptr,
    const float* bias_ptr,
    const float* mean_ptr,
    const float* var_ptr,
    int c_count,
    int h_size,
    int w_size,
    int per_activation,   // 1 = PER_ACTIVATION（k 含空间维）；0 = SPATIAL（k=c）
    float epsilon,
    long long total) {
  const long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
  const long long start = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

  const long long chw = static_cast<long long>(c_count) * h_size * w_size;

  for (long long index = start; index < total; index += stride) {
    // 线性下标 → (n 丢弃, 通道内偏移 rem)；NCHW 连续 → rem = c*H*W + h*W + w
    const long long rem = index % chw;

    long long k;
    if (per_activation) {
      // stats [1,C,H,W] 连续 → k 就是 rem（stats 对 N 广播）
      k = rem;
    } else {
      // stats [1,C,1,1] → k = c
      k = rem / (static_cast<long long>(h_size) * w_size);
    }

    const float centered = x_ptr[index] - mean_ptr[k];
    const float denom = sqrtf(var_ptr[k] + epsilon);
    y_ptr[index] = scale_ptr[k] * (centered / denom) + bias_ptr[k];
  }
}