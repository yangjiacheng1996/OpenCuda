// OpenCuda · 自写内核 · BatchNormalization 训练族（SA-0143 · T-cudnn-v1-c2a-bntraining）
//
// ── 这个文件里有什么 / 没有什么 ──────────────────────────────────────────────
//
// 有：**只有** `__global__` 内核（3 个）。
// 没有：任何 host 代码 —— host 代码在 bn_training_launcher.cc（CUDA 驱动 API）。
//
// 内核被编译成 **PTX**（nvcc -ptx），运行时由 CUDA 驱动 cuModuleLoadData 加载
// —— 与 bn_inference_kernel.cu 同一套机制。
//
// ── 三个内核的分工（前向失败窗口语义的最小化设计）────────────────────────────
//
//   1. bn_training_stats_kernel    ：每通道归约 → batch mean / **biased** variance
//                                    （只写 scratch；**不碰** running/save ——
//                                    失败窗口分析见 launcher.h）；
//   2. （归一化 y = **复用** bn_inference_kernel —— 值级判别已钉死：训练 y ==
//      推理 y[batch stats]（SA-0143 reuse 探针：max_abs 6e-8 = fp32 舍入级）→
//      归一化计算体复用既有启动器 LaunchBnInference，不改任何既有文件）；
//   3. bn_training_finalize_kernel ：running stats EMA 更新 + saveMean/saveInvStd
//                                    写出（**最后一个**入队 —— 它入队失败时
//                                    running 未被我们碰过，转发安全）；
//   4. bn_backward_kernel          ：反向（dx/dscale/dbias；saved 缺省时从 x
//                                    重算 stats —— 官方重算路径已探针钉死：
//                                    biased variance + invstd=1/sqrt(var+eps)）。
//
// ── 语义 grounding（官方公开头 cudnn_ops_v9.h + SA-0143 探针实测）───────────
//
//   * 归一化（= bn_inference 同款公式，复用判别已钉死）：
//       y[i] = scale[k]*(x[i]-mean[k])/sqrt(var[k]+eps) + bias[k]，k=c（SPATIAL）；
//       mean/var = **batch** 统计（SPATIAL：每通道在 N*H*W 上归约）。
//   * batch variance = **biased**（1/m）—— fwd_basic A 探针：y 与 biased 参照
//     mismatch=0、与 unbiased 参照 mismatch=80 → 钉死。
//   * running 更新（头文件公式 + 6 轮多因子迭代探针钉死方向）：
//       runMean_new = f*batchMean + (1-f)*runMean_old          （fp64 算，fp32 存）
//       runVar_new  = f*batchVarU  + (1-f)*runVar_old          ← **无偏方差**
//                     batchVarU = var*m/(m-1)（m>1；m==1 不准入 → 转发）
//     （run_var 用无偏 —— A/F 探针钉死：f=1 时 run_var == batch_var_u，
//      max_abs 9e-8；用 biased 则 mismatch=3。）
//   * resultSaveMean = batch mean；resultSaveInvVariance = **逆标准差**
//     1/sqrt(var_biased+eps)（名字骗人！A/E 探针钉死：与 1/sqrt(var+eps)
//     mismatch=0、与 1/var mismatch=3；eps=1e-5 与 0.5 两档均验）。
//   * 反向（公开标准公式；A/B/E 探针对官方 mismatch=0）：
//       xhat = (x-mean)*invstd；m = N*H*W
//       dscale[c] = Σ dy*xhat；dbias[c] = Σ dy
//       dx[i] = scale[c]*invstd * (dy[i] - dbias[c]/m - xhat[i]*dscale[c]/m)
//     savedMean/savedInvVariance 缺省（NULL）→ 官方从 x 重算（biased + eps，
//     B 探针钉死）；提供时**按逆标准差消费**（A 探针：dx/dscale 与 invstd 语义
//     的参照 mismatch=0 —— 与前向 save 的约定闭环）。
//
// ── 数值（红线 A：容差档 = tolerance.json models.cudnn_conv.fp32 1e-5/1e-4）──
//
//   归约（mean/var/s1/s2）用 **fp64 累加**（每线程部分和 + 共享内存树归约）：
//   参照（CPU double）即 double 域 —— 双独立互证的一翼。官方内部累加精度未公开，
//   探针尺度（m=40）下官方 vs host-double 参照差 ~2.5e-7（fp32 舍入级）→
//   大 m 下与官方的差随累加序增长 —— 敏感度在交付报告申报（observed=0 legacy
//   爬坡面，差分按探针尺度 + 中等尺度验证）。
//
// ── 布局与并行化 ────────────────────────────────────────────────────────────
//
//   x/y/dx/dy 均 **NCHW 连续**（准入面核对 stride）；stats 张量 [1,C,1,1] 连续。
//   stats/finalize/backward 内核：**一线程一通道块**（grid.x = C，block = 256）
//   —— 块内对 N*H*W 做 grid-stride 归约 + 树归约；finalize 一线程一通道。
//   索引用 64 位（极端形状 int32 溢出防御；sm_80 代价可忽略）。
//   **不用 __restrict__**（y 可与 x 别名 —— in-place 训练合法，D 探针 byte 级
//   一致实证；同下标先读后写，别名安全）。

extern "C" __global__ void bn_training_stats_kernel(
    const float* x_ptr, float* scratch_mean, float* scratch_var,
    int n_count, int c_count, int h_size, int w_size, long long m) {
  // 一线程一通道：blockIdx.x = c；块内归约 N*H*W 个元素。
  const int c = static_cast<int>(blockIdx.x);
  const long long hw = static_cast<long long>(h_size) * w_size;

  // ── pass 1：sum → mean（fp64 累加）─────────────────────────────────────────
  double sum = 0.0;
  for (long long i = static_cast<long long>(threadIdx.x); i < m;
       i += blockDim.x) {
    const long long n = i / hw;
    const long long p = i % hw;
    sum += static_cast<double>(
        x_ptr[(static_cast<long long>(n) * c_count + c) * hw + p]);
  }
  __shared__ double sh_sum[256];
  sh_sum[threadIdx.x] = sum;
  __syncthreads();
  for (int s = static_cast<int>(blockDim.x) >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < static_cast<unsigned>(s)) {
      sh_sum[threadIdx.x] += sh_sum[threadIdx.x + s];
    }
    __syncthreads();
  }
  const double mean = sh_sum[0] / static_cast<double>(m);

  // ── pass 2：Σ(x-mean)² → biased variance（fp64 累加）──────────────────────
  double var_sum = 0.0;
  for (long long i = static_cast<long long>(threadIdx.x); i < m;
       i += blockDim.x) {
    const long long n = i / hw;
    const long long p = i % hw;
    const double d = static_cast<double>(
                         x_ptr[(static_cast<long long>(n) * c_count + c) * hw + p]) -
                     mean;
    var_sum += d * d;
  }
  __shared__ double sh_var[256];
  sh_var[threadIdx.x] = var_sum;
  __syncthreads();
  for (int s = static_cast<int>(blockDim.x) >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < static_cast<unsigned>(s)) {
      sh_var[threadIdx.x] += sh_var[threadIdx.x + s];
    }
    __syncthreads();
  }
  const double var = sh_var[0] / static_cast<double>(m);

  if (threadIdx.x == 0) {
    scratch_mean[c] = static_cast<float>(mean);
    scratch_var[c] = static_cast<float>(var);
  }
}

extern "C" __global__ void bn_training_finalize_kernel(
    const float* scratch_mean, const float* scratch_var, float* run_mean,
    float* run_var, float* save_mean, float* save_invstd, int c_count,
    double factor, double eps, int m) {
  // 一线程一通道（grid-stride）。fp64 算、fp32 存（探针：与 host-double 参照
  // mismatch=0 @1e-6 —— 官方即此精度画像）。
  const long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
  for (long long c = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       c < c_count; c += stride) {
    const int ci = static_cast<int>(c);
    const double mean = static_cast<double>(scratch_mean[ci]);
    const double var = static_cast<double>(scratch_var[ci]);
    // 无偏方差（m>1；准入面已核 m ≥ 2）
    const double var_u =
        var * static_cast<double>(m) / static_cast<double>(m - 1);
    // running 更新（头文件公式：new = f*batch + (1-f)*old；方向已多轮探针钉死）
    const double old_mean = static_cast<double>(run_mean[ci]);
    const double old_var = static_cast<double>(run_var[ci]);
    run_mean[ci] = static_cast<float>(factor * mean + (1.0 - factor) * old_mean);
    run_var[ci] =
        static_cast<float>(factor * var_u + (1.0 - factor) * old_var);
    // save（可选；saveInvStd 实为**逆标准差** —— 名字骗人，探针钉死）
    if (save_mean != nullptr) {
      save_mean[ci] = static_cast<float>(mean);
    }
    if (save_invstd != nullptr) {
      save_invstd[ci] =
          static_cast<float>(1.0 / sqrt(var + static_cast<double>(eps)));
    }
  }
}

extern "C" __global__ void bn_backward_kernel(
    const float* x_ptr, const float* dy_ptr, float* dx_ptr,
    const float* scale_ptr, const float* saved_mean,
    const float* saved_invstd, float* dscale_ptr, float* dbias_ptr,
    int n_count, int c_count, int h_size, int w_size, float epsilon,
    long long m) {
  // 一线程一通道：blockIdx.x = c。
  const int c = static_cast<int>(blockIdx.x);
  const long long hw = static_cast<long long>(h_size) * w_size;
  const double m_d = static_cast<double>(m);

  // ── mean / invstd：saved 提供则消费（逆标准差语义），否则从 x 重算 ────────
  double mean = 0.0;
  double invstd = 0.0;
  if (saved_mean != nullptr) {
    mean = static_cast<double>(saved_mean[c]);
    invstd = static_cast<double>(saved_invstd[c]);
  } else {
    // pass 1：sum → mean（fp64）
    double sum = 0.0;
    for (long long i = static_cast<long long>(threadIdx.x); i < m;
         i += blockDim.x) {
      const long long n = i / hw;
      const long long p = i % hw;
      sum += static_cast<double>(
          x_ptr[(static_cast<long long>(n) * c_count + c) * hw + p]);
    }
    __shared__ double sh_b[256];
    sh_b[threadIdx.x] = sum;
    __syncthreads();
    for (int s = static_cast<int>(blockDim.x) >> 1; s > 0; s >>= 1) {
      if (threadIdx.x < static_cast<unsigned>(s)) {
        sh_b[threadIdx.x] += sh_b[threadIdx.x + s];
      }
      __syncthreads();
    }
    mean = sh_b[0] / m_d;
    // pass 2：biased variance → invstd（重算路径 = biased + eps，B 探针钉死）
    double var_sum = 0.0;
    for (long long i = static_cast<long long>(threadIdx.x); i < m;
         i += blockDim.x) {
      const long long n = i / hw;
      const long long p = i % hw;
      const double d = static_cast<double>(
                           x_ptr[(static_cast<long long>(n) * c_count + c) * hw + p]) -
                       mean;
      var_sum += d * d;
    }
    __shared__ double sh_c[256];
    sh_c[threadIdx.x] = var_sum;
    __syncthreads();
    for (int s = static_cast<int>(blockDim.x) >> 1; s > 0; s >>= 1) {
      if (threadIdx.x < static_cast<unsigned>(s)) {
        sh_c[threadIdx.x] += sh_c[threadIdx.x + s];
      }
      __syncthreads();
    }
    const double var = sh_c[0] / m_d;
    invstd = 1.0 / sqrt(var + static_cast<double>(epsilon));
  }

  // ── 归约：s1 = Σ dy*xhat；s2 = Σ dy（fp64）────────────────────────────────
  double s1 = 0.0;
  double s2 = 0.0;
  for (long long i = static_cast<long long>(threadIdx.x); i < m;
       i += blockDim.x) {
    const long long n = i / hw;
    const long long p = i % hw;
    const long long addr =
        (static_cast<long long>(n) * c_count + c) * hw + p;
    const double xhat =
        (static_cast<double>(x_ptr[addr]) - mean) * invstd;
    const double dyv = static_cast<double>(dy_ptr[addr]);
    s1 += dyv * xhat;
    s2 += dyv;
  }
  __shared__ double sh_s1[256];
  __shared__ double sh_s2[256];
  sh_s1[threadIdx.x] = s1;
  sh_s2[threadIdx.x] = s2;
  __syncthreads();
  for (int s = static_cast<int>(blockDim.x) >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < static_cast<unsigned>(s)) {
      sh_s1[threadIdx.x] += sh_s1[threadIdx.x + s];
      sh_s2[threadIdx.x] += sh_s2[threadIdx.x + s];
    }
    __syncthreads();
  }
  const double S1 = sh_s1[0];
  const double S2 = sh_s2[0];

  if (threadIdx.x == 0) {
    dscale_ptr[c] = static_cast<float>(S1);
    dbias_ptr[c] = static_cast<float>(S2);
  }
  __syncthreads();  // dx pass 用 S1/S2（寄存器副本已安全；sync 防御写序）

  // ── dx pass：dx[i] = scale*invstd * (dy[i] - S2/m - xhat[i]*S1/m) ─────────
  const double g = static_cast<double>(scale_ptr[c]) * invstd;
  for (long long i = static_cast<long long>(threadIdx.x); i < m;
       i += blockDim.x) {
    const long long n = i / hw;
    const long long p = i % hw;
    const long long addr =
        (static_cast<long long>(n) * c_count + c) * hw + p;
    const double xhat =
        (static_cast<double>(x_ptr[addr]) - mean) * invstd;
    const double dyv = static_cast<double>(dy_ptr[addr]);
    dx_ptr[addr] = static_cast<float>(
        g * (dyv - S2 / m_d - xhat * S1 / m_d));
  }
}
