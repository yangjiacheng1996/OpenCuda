// OpenCuda · 自写内核 · cuDNN persistent RNN 前向（cudnnRNNForward）的主机侧
// 启动器接口（SA-0151 · T-cudnn-v1-rnn-fwd）
//
// ── 语义 grounding（SA-0151 探针全表见 docs/reports/surface/SA-0151.md）──────
//
//   投影 LSTM 前向（净室参照 = cuDNN 公开文档的 LSTM 方程 + SA-0151 外科探针
//   钉死的投影变体；公式在 NVIDIA_TF32_OVERRIDE=0 下与官方 bitwise 级一致
//   ~1.8e-7，T=1 full-match / T sweep 全绿）：
//
//     z_g[t] = W_i,g·x[t] + b_A,g + W_h,g·h[t-1] + b_B,g     (g ∈ {i,f,gc,o})
//     i = σ(z_i); f = σ(z_f); o = σ(z_o); gc = tanh(z_gc)
//     c[t]   = f⊙c[t-1] + i⊙gc
//     h̃[t]   = o⊙tanh(c[t])
//     h[t]   = P·h̃[t]        （P = W_p [P×H] row-major；proj==hid → 无 P → h=h̃）
//     y[t]   = h[t]
//
//   权重布局（GetRNNWeightParams 解码 + 特征图案注入钉死）：
//     * 矩阵区在前（off 从 0 起）：每伪层 9 tile —— lin0..3 = W_i [H×V] row-major
//       （门序 i,f,g,o）；lin4..7 = W_h [H×P] row-major（门序 i,f,g,o，与输入侧
//       镜像）；lin8 = W_p [P×H] row-major（**仅 proj≠hid**；proj==hid 时 getter
//       返回退化 tile → 恒等投影）。
//     * bias 区在**尾部**（矩阵区之后）：每伪层 8×H float，side-major
//       [i,f,g,o][i,f,g,o]（两侧对称相加；前向不可分亦无需分）。
//   x/y 布局（SEQ_MAJOR_UNPACKED）：[T][N][V] row-major（t 最外；layout-1 假设
//   [N,T,V] 与官方差 0.38 → 排除）。hy = y[T-1]（bitwise）；hx/cx NULL → 零。
//   padding（pad 探针钉死）：t ≥ seqLen[n] 的步**跳过状态更新**（pad 区输入不
//   消费），y 的 pad 区写 **paddingFill**；seqLen=0 合法（全 pad）。
//   确定性：无 atomic、顺序循环 → 同输入 bitwise 可复现。
//
// ── v1 准入域（保守；域外一律转发 —— 官方行为原样）──────────────────────────
//
//   cell=LSTM；bias=DOUBLE_BIAS；dir=UNI（**v1 仅单向**；BI/多层转发，布局语义
//   未钉）；layers=1；inmode=LINEAR；dtype/mathPrec=FLOAT；mathType=DEFAULT；
//   algo=STANDARD；proj>0；auxFlags 含 PADDED_IO_ENABLED；dropout dd=NULL 或
//   rate==0（>0 转发 —— DropoutForward 判例 + 本批钉死 rate>0 引擎消费 RNG）；
//   x/y layout=SEQ_MAJOR_UNPACKED；hDesc/cDesc 4d 连续 [1,N,proj|hid,1]；
//   seqLen ∈ [0,T] 且与 desc seqLengthArray 一致；ws/workSpace/reserve ≥ 官方
//   查询值（按调用方 desc+mode 查询 —— 引擎按 mode/dropout 校验 ws，钉死）；
//   N ≤ 64；T ≤ 4096；V,H,P ≤ 512；numPL ≤ 16。
//   **TRAINING 准入声明**：y 与 INFERENCE bitwise 同（钉死）+ reserve 空间
//   **本地内核不写**（官方 reserve 供 Backward 消费 —— 本地 TRAIN 的 reserve
//   不保证官方兼容；需要梯度的调用方不得依赖本地 TRAIN 的 reserve）。
//
// ── 数值 ─────────────────────────────────────────────────────────────────────
//
//   fp32 存储 + **double 累加**（点积/门控）；状态（c/h/h̃）逐 step 舍回 fp32
//   （ Mimic 官方 fp32 状态管线）。vs 官方干净 fp32 路径 ~1e-6（容差档
//   models.cudnn_conv.fp32 覆盖；CTC 同款判据）。⚠️ 官方引擎**默认走 TF32**
//   （mathType=DEFAULT 亦然；NVIDIA_TF32_OVERRIDE 控制）→ 默认环境 vs 官方
//   ~1e-4..3e-4（实测，报告申报）；本核不复刻 TF32（精度取舍，申报）。
//
// ── 并行化（blockDim = 256；block = 样本 n；每伪层一 launch）──────────────────
//
//   t 循环串行（RNN 本质）；t 内：线程映射门行 j（4 门点积/线程）+ 投影行 p。
//   层间依赖（layer l 输入 = layer l-1 的 y）→ 伪层间由启动器顺序 launch 保证
//   （同流有序）。共享内存 = (max(V,D·P) + 2P + 2H)·4 ≤ 12KB（caps 内）。

#ifndef OPENCUDA_KERNELS_RNN_FWD_LAUNCHER_H_
#define OPENCUDA_KERNELS_RNN_FWD_LAUNCHER_H_

#include <cstddef>
#include <cstdint>

namespace opencuda {
namespace kernels {

// 「当前没有 CUDA 上下文」哨兵（与 ctc/mha/stf/c2b 同款数值 -1）。
constexpr int kRnnFwdNoContext = -1;

// 准入上限（launcher.h 文件头「v1 准入域」逐条对应；kernel 与准入共用）。
constexpr int kRnnFwdMaxBatch = 64;      // N
constexpr int kRnnFwdMaxT = 4096;        // T（desc maxSeqLength）
constexpr int kRnnFwdMaxVec = 512;       // V / H / P
constexpr int kRnnFwdMaxPL = 16;         // 伪层数 = layers × dirs

// 每伪层的权重布局（元素偏移，相对 weightSpace 基址）。
struct RnnFwdPLayout {
  int64_t tileOff[9] = {};   // tile 基址（元素）；-1 = 不存在
  int64_t tileCols[9] = {};  // tile 行宽（dims[2]；row-major 步长）；0 = 不存在
  int64_t biasOff = -1;      // 本伪层 bias 块基址（8×H float）；-1 = 无
};

// 内核配置（按值传递 —— 驱动 launch 时拷入参数空间；POD，~1.6KB < 4KB）。
struct RnnFwdConfig {
  int N = 0;
  int T = 0;
  int V = 0;    // layer0 输入维 = desc.inputSize
  int H = 0;    // hiddenSize（cell/门维）
  int P = 0;    // projSize（隐状态/输出维）
  int D = 1;    // dirs（1 = uni；v1 准入仅 1）
  int numPL = 1;  // 伪层总数 = layers × D
  int hasProj = 1;  // W_p 存在（P != H）
  RnnFwdPLayout pl[kRnnFwdMaxPL] = {};
  // 指针（设备）。
  const float* x = nullptr;         // [T][N][V]（layer0 输入）
  float* y = nullptr;               // [T][N][D*P]（输出）
  const float* hx = nullptr;        // [numPL][N][P]（可 null → 零）
  const float* cx = nullptr;        // [numPL][N][H]（可 null → 零）
  float* hy = nullptr;              // [numPL][N][P]（可 null → 丢弃）
  float* cy = nullptr;              // [numPL][N][H]（可 null → 丢弃）
  const float* weightSpace = nullptr;
  const int* seqLen = nullptr;      // 设备 [N]
  float padFill = 0.0f;             // desc paddingFill（宿主值）
};

// 启动一个伪层的前向内核（pl = layer×D + dir；层间依赖由调用方按 pl 升序
// 同流 launch 保证）。stream = nullptr → 默认流。返回 0 = 成功；
// kRnnFwdNoContext = 无上下文；其他 = 驱动错误码。
int LaunchRnnForward(const RnnFwdConfig& cfg, int pl, void* stream);

// 共享内存字节数（与 kernel .cu 文件头公式一致）。溢出/非法 → false。
bool RnnFwdSmemBytes(const RnnFwdConfig& cfg, int pl, size_t* bytes);

// 门控用同步 D2H（seqLen 校验；无上下文/驱动不可用 → 非 0 → 门控拒绝 → 转发）。
int RnnMemcpyDtoH(void* dst, const void* src, size_t bytes);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_RNN_FWD_LAUNCHER_H_
