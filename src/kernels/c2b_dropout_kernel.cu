// OpenCuda · 自写内核 · 批 C2b DropoutBackward（SA-0144 · T-cudnn-v1-c2b-misc）
//
// 有：**只有** 1 个 `__global__` 内核。host 代码在 c2b_dropout_launcher.cc。
//
// ── 语义 grounding（SA-0144 探针全表见 docs/reports/surface/SA-0144.md）──────
//
//   * dx[i] = dy[i]·mask[i]·scale，scale = 1/(1−p)（drop_bwd / drop_bwd2
//     探针钉死：p=0.5 → dx = dy·mask·2.0 逐位 256/256；p=0.25/0.75 双容差
//     256/256；zero-reserve → dx 全 0）。
//   * **mask 格式 H1（钉死）**：reserveSpace = 位掩码，1 bit/元素，
//     64-bit 小端字，bit=1 → keep；字节视角等价于 reserve[i/8] 的第 i%8 位
//     （drop_fmt：H1-agree 256/256，其余假设 ≤138/256；drop_bwd2 fmt-recheck
//     seed=7777 p=0.3 n=99：99/99；**注入复核**：全 0xFF → 全 keep 256/256，
//     全 0x00 → 全 0 256/256 —— 两个独立配置 + 注入双向证实）。
//   * scale 的精度面：官方 vs double 1/(1−p) 参照在 fp32 容差内全对
//     （float-exact 计数受探针侧 dy 量化影响 —— 纪律⑧：先疑参照）；
//     内核用 float scale = 1.0f/(1.0f−p)（p 经官方 getter cudnnGetDropoutDescriptor
//     读回 float）。
//   * 全写语义（sentinels 探针：dx 预填 777 → drop 位写 0，0 残留）→
//     单内核逐元素全写，失败后转发安全（官方全量覆写）。
//   * BF16 官方 3000（fwd/bwd 同）；DOUBLE/HALF 官方值级全对（64/64）——
//     v1 只准入 FLOAT（fp32 内核；掩码格式与 dtype 无关，扩 dtype 是
//     后续批次的事）。
//   * rank：2/3/4/5 官方 rc=0 且 rank-2 值级全对（48/48）；rank-1 官方
//     **abort**（free(): invalid pointer —— drop_rank2 探针）→ 准入面
//     rank ∈ [2,5]，其余转发（转发即忠实：官方自己 abort）。
//   * reserveSize：官方接受 ≥ 期望值（+64 超配 rc=0；一半 → 2000）→
//     准入面 reserveSize ≥ cudnnDropoutGetReserveSpaceSize(xdesc) 期望值。
//
// ── 布局与并行化 ────────────────────────────────────────────────────────────
//
//   逐元素（rank 无关）；每线程一个元素；total ≤ int32（准入面已核）；
//   block = 256；无原子、无 scratch。

#include <cuda_runtime.h>

// dx[i] = dy[i]·bit(reserve, i)·scale（全写）。
extern "C" __global__ void c2b_drop_bwd_kernel(
    const float* __restrict__ dy, float* __restrict__ dx,
    const unsigned char* __restrict__ reserve, float scale, long long total) {
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  // H1 位掩码的字节视角：bit (i%64) of word (i/64) == bit (i%8) of byte (i/8)
  // （64-bit 小端字 → 字节 j 承载 bit 8j..8j+7）。只读 reserve[i/8] ——
  // 不越界（i/8 < ceil(total/8) ≤ reserveSize，准入面已核）。
  const int bit = (reserve[tid >> 3] >> (tid & 7)) & 1;
  dx[tid] = bit ? dy[tid] * scale : 0.0f;
}
