// OpenCuda · 自写内核 · cuDNN persistent RNN 反向（SA-0152 · T-cudnn-v1-rnn-bwd）
// 的主机侧启动器接口（cudnnRNNBackwardData_v8 / cudnnRNNBackwardWeights_v8）
//
// ── 语义 grounding（SA-0152 探针全表见 docs/reports/surface/SA-0152.md）──────
//
//   投影 LSTM 反向（净室 = 公开 LSTM 方程的 BPTT 展开 + SA-0152 复步长有限
//   差分参照逐元素验证 ~1e-8，dwfit_id/dwfit_proj/dwfit_id_big 三配置全绿）：
//
//   前向中间量（私有 reserve 载荷，SA-0152 出路 (b)；rnn_fwd_launcher.h
//   「私有 reserve 格式」）每实步 (t < len) 存 [i | f | g | o | c] 5·H float。
//   反向（t = len-1 → 0，fp32 存储 + double 累加，与 fwd 核同款数值策略）：
//
//     g[t]      = dy[t] + (t == len-1 ? dhy : 0) + W_h^T δz[t+1]
//                 （g = ∂L/∂h[t]，h 住 proj 空间；len==0 → 无实步，dhx = dhy、
//                  dcx = dcy —— hy=hx / cy=cx 恒等，bwdsem⑤ 钉死）
//     δh̃[t]    = W_p^T g[t]        （proj==hid → 恒等：δh̃ = g）
//     δo        = δh̃ ⊙ tanh(c)；δtc = δh̃ ⊙ o
//     δc[t]     = δtc ⊙ (1 - tanh(c)²) + δc[t+1] ⊙ f[t+1] + (t==len-1 ? dcy : 0)
//     δf        = δc[t] ⊙ c[t-1]   （c[-1] = cx；cx NULL → 0）
//     δi        = δc[t] ⊙ g；δgc = δc[t] ⊙ i
//     δz_i      = δi ⊙ i(1-i)；δz_f = δf ⊙ f(1-f)
//     δz_g      = δgc ⊙ (1-g²)；δz_o = δo ⊙ o(1-o)
//     dx[t]     = W_i^T δz[t]      （pad 步 dx = 0 —— bwdsem① 钉死官方写 0）
//     dhx       = W_h^T δz[0] + (len==0 ? dhy : 0)
//     dcx       = δc[0] ⊙ f[0]     （len==0 → dcx = dcy）
//     dW_i,k    = Σ_{t,n} δz_k[t] ⊗ x[t]；dW_h,k = Σ δz_k[t] ⊗ h[t-1]
//                 （h[-1] = hx；h[t-1] = y[t-1]（t≥1，实步保证 t-1 < len））
//     dW_p      = Σ g[t] ⊗ h̃[t]    （h̃ = o ⊙ tanh(c) 重算；proj==hid → 无）
//     db_k      = Σ δz_k           （**双侧写同值**：bias 区 vec k 与 4+k 同写
//                 —— dwfit 钉死官方两侧同值；SA-0151 §3.1 侧别数值无关，选择
//                 注明见报告）
//
//   ⚠️ dy 载体钉死（bwchain 矩阵，本批独有交付物）：官方 BwdWeights 签名**无
//   dy**，但 dW = ∂(Σ dy·y)/∂W 精确成立（dwfit）；清零 reserve（BwdData 后）
//   → dW=0；无 BwdData → 垃圾；清零/更换 workSpace → 不变。→ 官方链经
//   **reserve 有状态传递**：fwd 写门控 → BwdData 读门控+dy 写 δ 态 → BwdWeights
//   读两者。本地链同构（私有格式）：BwdData 把 δz/g_t 落 **workSpace 私有
//   dump 区**（magic D）；BwdWeights 只跑 P2（dump + reserve 门控 + x/y → dW）。
//   混合链（本地 BwdData + 官方 BwdWeights 等）不受支持 —— magic 校验阻断本地
//   路径，余量转发（已知限制，报告申报）。
//
//   ADD 语义（dep⑤ 钉死）：dweight 累加（dweight += grad；官方 DW2 ≈ 2·DW1，
//   fp32 舍入 ~1e-7）。SET → 官方 3000 → 准入拒绝转发（不硬爬）。
//
// ── v1 准入域（与 fwd 同构；域外一律转发 —— 官方行为原样）──────────────────
//
//   见 cudnn_rnn_bwd_common.h。要点：LSTM / DOUBLE_BIAS / UNI 1L / FLOAT /
//   DEFAULT math / proj>0 / aux EN / dd=NULL 或 rate==0 / SEQ_MAJOR_UNPACKED /
//   h,c 4d 连续 / seqLen∈[0,T] 且与 desc 一致 / ws ≥ 官方 TRAIN 查询值 /
//   **私有 reserve magic + 维度匹配 + 容量足**（BwdData 另需 ws ≥ dump 容量；
//   BwdWeights 另需 **dump magic** + 仅 ADD）。N ≤ 64；T ≤ 4096；V,H,P ≤ 512。
//
// ── 并行化 ───────────────────────────────────────────────────────────────────
//
//   BwdData：block = 样本 n（t 反向串行）；共享内存 gcur[P] + dc[H] + ht[H] +
//   dz[4H] ≤ (512 + 6·512)·4 = 14KB（caps 内）。δ 态 dump 写 workSpace 私有区。
//   无 atomic → 确定性。
//   BwdWeights：单 P2 核 —— dweight 元素并行，(t,n) 求和序固定 → 确定性。

#ifndef OPENCUDA_KERNELS_RNN_BWD_LAUNCHER_H_
#define OPENCUDA_KERNELS_RNN_BWD_LAUNCHER_H_

#include <cstddef>
#include <cstdint>

#include "kernels/rnn_fwd_launcher.h"  // kRnnFwdNoContext / RnnFwdPLayout / reserve 格式

namespace opencuda {
namespace kernels {

// ── 私有 δ dump 格式（workSpace 区；BwdData 写 → BwdWeights 读）──────────────
//
//   背景：官方 BwdWeights 无 dy 入参而 dW 依赖 dy（bwchain 钉死：dy 经
//   reserve 有状态传递）。本地链：BwdData 把递推中间量 δz/g_t 落 workSpace
//   私有区（magic 自描述）；BwdWeights 验 magic + 维度后消费。
//
//   布局（字节）：
//     [0, 128)   头部：u64 magic @0 = kRnnBwdDumpMagic；i32 T @8 / N @12 /
//                H @16 / P @20；i32 version=1 @24；u32 sumLen @28（BwdWeights
//                准入比对）；其余保留 0。
//     [128, ...) 载荷（**[T][N] 网格** —— workSpace 容量充裕（官方 ws ~8.5MB），
//                无需紧凑化）：δz [T][N][4][H]（段序 i,f,g,o）紧接
//                g_t [T][N][P]。仅实步（t < len[n]）写；pad 区不写
//                （P2 按 len 跳过）。
//   容量 = 128 + (16·H + 4·P)·T·N 字节。
constexpr uint64_t kRnnBwdDumpMagic = 0x4F43445A56310001ULL;  // "OCDZV1" v1
constexpr int kRnnBwdDumpHeaderFloats = 32;  // 头部 128 B = 32 float

// 私有 δ dump 总容量（字节；非法维 → 0 = 永不满足 → 准入拒绝）。
inline size_t RnnBwdDumpBytes(int T, int N, int H, int P) {
  if (T <= 0 || N <= 0 || H <= 0 || P <= 0) return 0;
  const size_t tn = static_cast<size_t>(T) * static_cast<size_t>(N);
  return 128u + tn * (16u * static_cast<size_t>(H) + 4u * static_cast<size_t>(P));
}

// 载荷基址（头部之后；host 准入校验 magic/维度后传给内核配置）。
inline const float* RnnBwdDumpPayload(const float* dump) {
  return dump ? dump + kRnnBwdDumpHeaderFloats : nullptr;
}

// ── BwdData 配置（POD，按值传内核）───────────────────────────────────────────
struct RnnBwdDataConfig {
  int N = 0;
  int T = 0;
  int V = 0;  // inputSize（dx 维）
  int H = 0;
  int P = 0;
  int hasProj = 1;
  RnnFwdPLayout pl{};  // 权重 tile（元素偏移；GetRNNWeightParams 解码）
  // 指针（设备）。
  const float* weightSpace = nullptr;
  const float* reserve = nullptr;  // 私有 reserve **载荷基址**（头部已 host 校验）
  const int* seqLen = nullptr;     // 设备 [N]
  const float* y = nullptr;        // [T][N][P]
  const float* dy = nullptr;       // [T][N][P]
  float* dx = nullptr;             // [T][N][V] 出参（pad 区 = 0）
  const float* hx = nullptr;       // [N][P] 可 null → 零
  const float* cx = nullptr;       // [N][H] 可 null → 零
  const float* dhy = nullptr;      // [N][P] 可 null → 无注入
  float* dhx = nullptr;            // [N][P] 出参可 null → 丢弃
  const float* dcy = nullptr;      // [N][H] 可 null → 无注入
  float* dcx = nullptr;            // [N][H] 出参可 null → 丢弃
  // δ dump（workSpace 私有区基址；非空 → 内核写头部 + 实步 δz/g_t）。
  float* dump = nullptr;
};

// ── BwdWeights 配置（POD，按值传内核；单 P2 核）──────────────────────────────
struct RnnBwdWeightsConfig {
  int N = 0;
  int T = 0;
  int V = 0;
  int H = 0;
  int P = 0;
  int hasProj = 1;
  RnnFwdPLayout pl{};
  // 指针（设备）。
  const float* reserve = nullptr;  // 私有 reserve 载荷基址（h̃ = o·tanh(c) 重算）
  const int* seqLen = nullptr;     // 设备 [N]
  const float* x = nullptr;        // [T][N][V]
  const float* y = nullptr;        // [T][N][P]（h[t-1] 源）
  const float* hx = nullptr;       // [N][P] 可 null → 零
  float* dweight = nullptr;        // 出参（ADD：累加；布局 == weightSpace）
  const float* dump = nullptr;     // 私有 δ dump **载荷基址**（已 host 校验）
  int wsElems = 0;                 // dweight 元素总数（= weightSpaceSize/4）
};

// 启动 BwdData 内核（单 launch；block = 样本）。返回 0 = 成功；
// kRnnFwdNoContext = 无上下文；其他 = 驱动错误码。
int LaunchRnnBwdData(const RnnBwdDataConfig& cfg, void* stream);

// 启动 BwdWeights 内核（P2：dweight 元素并行累加；ADD：dweight += grad）。
int LaunchRnnBwdWeights(const RnnBwdWeightsConfig& cfg, void* stream);

// 共享内存字节数（与 kernel .cu 文件头公式一致）。溢出/非法 → false。
bool RnnBwdDataSmemBytes(const RnnBwdDataConfig& cfg, size_t* bytes);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_RNN_BWD_LAUNCHER_H_
