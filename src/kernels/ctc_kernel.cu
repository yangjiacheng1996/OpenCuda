// OpenCuda · 自写内核 · cuDNN legacy CTC 损失（SA-0148 · T-cudnn-v1-xl-ctc）
//
// ── 这个文件里有什么 / 没有什么 ──────────────────────────────────────────────
//
// 有：**只有** `__global__` 内核（1 个：ctc_loss_kernel）+ 设备侧 helper。
//     没有：任何 host 代码（在 ctc_launcher.cc，驱动 API）。
//
// 内核被编译成 **PTX**（nvcc -ptx，compute_80），运行时由 CUDA 驱动
// cuModuleLoadData 加载 —— 与 mha_kernel.cu / stf_sampler_kernel.cu 同一套机制。
//
// ── 语义 grounding（SA-0148 探针全表见 docs/reports/surface/SA-0148.md）──────
//
//   CTC forward-backward（净室参照 = 公开算法 Graves 2006；自动机 + 边规则 +
//   公式见 ctc_launcher.h 文件头）。blank = **0**（探针钉死）；折叠序 =
//   runs-first；接受态 {2U-1, 2U}；「直接前进」边仅当 y[k+1] != y[k]（fx2）。
//
//   cost = -log Z（NONE：p 原样；SOFTMAX：p = softmax(logits)）。
//   梯度（NONE）：grad(t,a) = g(t,a) + p_t(a)·1[g == 0]（修正项 = 官方行为，
//     经验规则 + 结构验证 —— 机制未解释，见 launcher.h 文件头）。
//   梯度（SOFTMAX）：grad = p·(g - Σ_b p_b·g_b)（Jacobian∘g；零后验类自动得 p）。
//
//   写入域：costs[n]；gradients 仅 t < inputLengths[n]（t ≥ L 槽位官方不碰 ——
//   本地内核同）。OOB 样本不进本地路径（准入拒绝 → 转发）。
//
// ── 数值 ─────────────────────────────────────────────────────────────────────
//
//   fp32 存储 + **double 累加**（Z / M / D）—— 与官方干净 fp32 路径差 ~1e-6
//   （容差档 models.cudnn_conv.fp32 覆盖；MHA 同款判据）。
//   Z ≤ 0（fp32 下溢，准入域外罕见）→ cost = +inf、梯度不写（**未探官方行为 ——
//   已知限制，报告申报**）。
//
// ── 并行化（blockDim = 256；block = 样本 n）──────────────────────────────────
//
//   t 循环串行（CTC 递推本质）；t 内：forward 线程映射状态 s'（S ≤ 511，
//   O(1) 入边和）；backward 线程映射状态 s（出边 ≤ 3）+ 线程映射类 a（grad，
//   O(S) 扫描边）；SOFTMAX 的 D 归约 = 线程 0 串行（A ≤ 256，v1 从简）。
//   Z 由**所有线程各自串行求和**（同输入同顺序 → bitwise 一致；免广播同步）。
//   共享内存：pRow[A] + gRow[A] + yArr[Umax] + alphaCur/Next[Smax] +
//   betaCur/Next[Smax] + dSlot[1] ≤ (2·256 + 255 + 4·511 + 1) float
//   = 2812·4 ≈ 11.2KB（静态 48KB 内）。
//   alpha 全层存 workspace（N·T·Smax float）；beta 滚动两代。
//   确定性：无 atomic、顺序循环 → 同输入 bitwise 可复现（det 探针钉死）。
//
// ── 同步纪律 ─────────────────────────────────────────────────────────────────
//
//   所有 __syncthreads() 都在 block 一致路径上（L/U 每 block 一致 —— 一个
//   block 一个样本；wantGrad / Z>0 检查 block 一致）。

#include "kernels/ctc_launcher.h"

#include <cuda_runtime.h>

namespace opencuda {
namespace kernels {
namespace {

// blank 索引（探针钉死：blank = 0）。
constexpr int kBlank = 0;

// 共享内存布局（float 计）：pRow[A] + gRow[A] + yArr[Umax] + 4·Smax + dSlot[1]
// = 2A + Umax + 4·Smax + 1。launcher 按同一公式算 smem 字节数（本 .cu 只被
// nvcc -ptx 编译，无 host 目标）。

// ── 自动机边目标（发符号 a 从状态 s → s'；-1 = 无此边）───────────────────────
// 规则（ctc_launcher.h 文件头逐条对应）：
//   s = 2U   ：a=B → 2U（**无回入边**）。
//   s = 2k   ：a=B → 2k；a=y[k] → 2k+1（k<U；y[k] != B 由准入保证）。
//   s = 2k+1 ：a=y[k] → 2k+1；a=B → 2k+2；a=y[k+1] 且 y[k+1]!=y[k] → 2k+3。
__device__ __forceinline__ int ctc_edge_target(int s, int a, const float* y, int U) {
  if (s == 2 * U) {
    return (a == kBlank) ? 2 * U : -1;
  }
  if (s & 1) {  // s = 2k+1
    const int k = s >> 1;
    if (a == (int)y[k]) return s;
    if (a == kBlank) return s + 1;
    if (k + 1 < U && a == (int)y[k + 1] && y[k + 1] != y[k]) return s + 2;
    return -1;
  }
  // s = 2k（k < U）
  const int k = s >> 1;
  if (a == kBlank) return s;
  if (a == (int)y[k]) return s + 1;
  return -1;
}

}  // namespace

// ⚠️ __global__ 必须在匿名命名空间**外** + extern "C"（PTX 符号名 = 函数名 ——
// mha_kernel.cu 同款；匿名命名空间内的 __global__ 符号名不可被 cuModuleGetFunction
// 按名解析）。
extern "C" __global__ void ctc_loss_kernel(CtcConfig cfg) {
  extern __shared__ float sm[];
  // 共享内存布局（yArr 以 float 承载标签值 < 256 → 精确）
  float* pRow = sm;                        // [A]
  float* gRow = pRow + cfg.A;              // [A]（SOFTMAX 的 g 暂存）
  float* yArr = gRow + cfg.A;              // [Umax]
  float* alphaCur = yArr + cfg.Umax;       // [Smax]
  float* alphaNext = alphaCur + cfg.Smax;  // [Smax]
  float* betaCur = alphaNext + cfg.Smax;   // [Smax]
  float* betaNext = betaCur + cfg.Smax;    // [Smax]
  float* dSlot = betaNext + cfg.Smax;      // [1]（SOFTMAX 的 D）

  const int n = blockIdx.x;
  if (n >= cfg.N) return;

  // ── 本样本的标签 / 长度（所有线程各自算偏移 —— N ≤ 64，廉价且确定）──────────
  int labelOffset = 0;
  for (int i = 0; i < n; ++i) labelOffset += cfg.labelLengthsDev[i];
  const int L = cfg.inputLengthsDev[n];
  const int U = cfg.labelLengthsDev[n];
  const int S = 2 * U + 1;

  // 加载标签到 yArr
  for (int i = threadIdx.x; i < U; i += blockDim.x) {
    yArr[i] = static_cast<float>(cfg.labelsDev[labelOffset + i]);
  }
  __syncthreads();

  // probs 行基址：probs[(t·N + n)·A + a]
  const float* pBase = cfg.probs + (long long)n * cfg.A;
  const long long pStride = (long long)cfg.N * cfg.A;

  // ── forward：alpha_0 → slot 0；m = 0..L-1：alpha_{m+1} = step(alpha_m, p(m))
  //    存 slot m+1（m+1 ≤ L-1）；Z 由最后一步后的 alphaCur（= alpha_L）求。
  float* alphaBase = cfg.alphaWs + (long long)n * cfg.T * cfg.Smax;
  for (int s = threadIdx.x; s < cfg.Smax; s += blockDim.x) {
    alphaCur[s] = (s == 0) ? 1.0f : 0.0f;
    alphaBase[s] = alphaCur[s];  // slot 0
  }
  __syncthreads();

  for (int m = 0; m < L; ++m) {
    // 加载 p 行（NONE：原样；SOFTMAX：softmax —— 线程 0 串行，A ≤ 256，v1 从简）
    if (threadIdx.x < cfg.A) {
      pRow[threadIdx.x] = pBase[(long long)m * pStride + threadIdx.x];
    }
    __syncthreads();
    if (cfg.logSpace && threadIdx.x == 0) {
      float mx = pRow[0];
      for (int a = 1; a < cfg.A; ++a) mx = mx > pRow[a] ? mx : pRow[a];
      float sum = 0.0f;
      for (int a = 0; a < cfg.A; ++a) sum += expf(pRow[a] - mx);
      for (int a = 0; a < cfg.A; ++a) pRow[a] = expf(pRow[a] - mx) / sum;
    }
    __syncthreads();
    // 步：alphaNext[s'] = 入边和 · p(a(s'))（线程 s' < S）
    for (int sp = threadIdx.x; sp < S; sp += blockDim.x) {
      float v;
      if ((sp & 1) == 0) {
        // 偶数 2k：入边 (2k,B,2k) + [k≥1] (2k-1,B,2k)
        const int k = sp >> 1;
        v = (alphaCur[sp] + (k >= 1 ? alphaCur[sp - 1] : 0.0f)) * pRow[kBlank];
      } else {
        // 奇数 2k+1：入边 (2k+1,y[k]) + (2k,y[k]) + [k≥1 且 y[k]!=y[k-1]] (2k-1,y[k])
        const int k = sp >> 1;
        const float py = pRow[(int)yArr[k]];
        v = (alphaCur[sp] + alphaCur[sp - 1]) * py;
        if (k >= 1 && yArr[k] != yArr[k - 1]) v += alphaCur[sp - 2] * py;
      }
      alphaNext[sp] = v;
    }
    // 存 alpha_{m+1} 到 slot m+1（仅 m+1 ≤ L-1；最后一步的 alpha_L 不存）
    if (m + 1 <= L - 1) {
      for (int sp = threadIdx.x; sp < S; sp += blockDim.x) {
        alphaBase[(long long)(m + 1) * cfg.Smax + sp] = alphaNext[sp];
      }
    }
    __syncthreads();
    // 交换（仅 s < S —— s ≥ S 槽位保持初值 0，确定性）
    for (int sp = threadIdx.x; sp < S; sp += blockDim.x) {
      alphaCur[sp] = alphaNext[sp];
    }
    __syncthreads();
  }

  // Z = Σ_{accept} alpha_L（所有线程各自串行求和 —— 同顺序 → bitwise 一致）
  double Z = 0.0;
  for (int s = 0; s < S; ++s) {
    if (s == 2 * U - 1 || s == 2 * U) Z += alphaCur[s];
  }
  if (threadIdx.x == 0) {
    cfg.costs[n] = (Z > 0.0) ? static_cast<float>(-log(Z)) : INFINITY;
  }
  if (!cfg.wantGrad) return;
  if (!(Z > 0.0)) return;  // Z ≤ 0：梯度不写（已知限制）

  // ── backward：beta_L = 接受指示；j = L-1..0：grad(j,·) 用 alpha_j(slot j) +
  //    beta_{j+1}(betaNext)；然后 beta_j = bwdStep(beta_{j+1}, p(j))。
  for (int s = threadIdx.x; s < cfg.Smax; s += blockDim.x) {
    betaNext[s] = (s == 2 * U - 1 || s == 2 * U) ? 1.0f : 0.0f;
  }
  __syncthreads();

  for (int j = L - 1; j >= 0; --j) {
    // 重载 p(j) 行
    if (threadIdx.x < cfg.A) {
      pRow[threadIdx.x] = pBase[(long long)j * pStride + threadIdx.x];
    }
    __syncthreads();
    if (cfg.logSpace && threadIdx.x == 0) {
      float mx = pRow[0];
      for (int a = 1; a < cfg.A; ++a) mx = mx > pRow[a] ? mx : pRow[a];
      float sum = 0.0f;
      for (int a = 0; a < cfg.A; ++a) sum += expf(pRow[a] - mx);
      for (int a = 0; a < cfg.A; ++a) pRow[a] = expf(pRow[a] - mx) / sum;
    }
    __syncthreads();

    const float* alphaJ = alphaBase + (long long)j * cfg.Smax;
    // grad(j,a)：M = Σ_{(s,a,s')} alphaJ[s]·betaNext[s']（线程 a < A，扫 s）
    if (threadIdx.x < cfg.A) {
      const int a = threadIdx.x;
      double M = 0.0;
      for (int s = 0; s < S; ++s) {
        const int tgt = ctc_edge_target(s, a, yArr, U);
        if (tgt >= 0) M += static_cast<double>(alphaJ[s]) * betaNext[tgt];
      }
      const double g = -(1.0 / Z) * M;
      if (cfg.logSpace) {
        gRow[a] = static_cast<float>(g);  // SOFTMAX：先存 g，再归约 D
      } else {
        // NONE：official = g + p·1[g==0]（修正项 —— 官方行为，见 launcher.h）
        const float out = (g == 0.0) ? pRow[a] : static_cast<float>(g);
        cfg.grads[((long long)j * cfg.N + n) * cfg.A + a] = out;
      }
    }
    __syncthreads();
    if (cfg.logSpace) {
      // SOFTMAX：D = Σ_a p·g（线程 0 串行，A ≤ 256）；grad = p·(g - D)
      if (threadIdx.x == 0) {
        double D = 0.0;
        for (int a = 0; a < cfg.A; ++a) D += pRow[a] * gRow[a];
        *dSlot = static_cast<float>(D);
      }
      __syncthreads();
      const float D = *dSlot;
      if (threadIdx.x < cfg.A) {
        const float out = pRow[threadIdx.x] * (gRow[threadIdx.x] - D);
        cfg.grads[((long long)j * cfg.N + n) * cfg.A + threadIdx.x] = out;
      }
      __syncthreads();
    }
    // beta 步：betaCur[s] = Σ_{出边(s,a,s')} p(j,a)·betaNext[s']
    for (int s = threadIdx.x; s < S; s += blockDim.x) {
      float bv;
      if (s == 2 * U) {
        bv = pRow[kBlank] * betaNext[s];
      } else if ((s & 1) == 0) {
        const int k = s >> 1;
        bv = pRow[kBlank] * betaNext[s] + pRow[(int)yArr[k]] * betaNext[s + 1];
      } else {
        const int k = s >> 1;
        bv = pRow[(int)yArr[k]] * betaNext[s] + pRow[kBlank] * betaNext[s + 1];
        if (k + 1 < U && yArr[k + 1] != yArr[k])
          bv += pRow[(int)yArr[k + 1]] * betaNext[s + 2];
      }
      betaCur[s] = bv;
    }
    __syncthreads();
    for (int s = threadIdx.x; s < S; s += blockDim.x) {
      betaNext[s] = betaCur[s];
    }
    __syncthreads();
  }
}

// 注意：本 .cu 只被 nvcc -ptx 编译（无 host 目标）—— 共享内存字节数由
// ctc_launcher.cc 按同一公式计算：(2A + Umax + 4·Smax + 1) · sizeof(float)。

}  // namespace kernels
}  // namespace opencuda