// OpenCuda · 自写内核 · cuDNN legacy MHA（多头注意力）族的主机侧启动器接口
//（SA-0147 · T-cudnn-v1-mha）
//
// ── 语义 grounding（SA-0147 探针全表见 docs/reports/surface/SA-0147.md）──────
//
//   公式（NVIDIA cuDNN Backend API 文档 cudnn_adv Library，公开）：
//     h_i = (W_V,i·V)·softmax(sm·(K^T·W_K,i^T)(W_Q,i·q))，i = 0..nHeads-1
//     out = Σ_i W_O,i·h_i （+ 投影 bias，若 ENABLE_PROJ_BIASES）
//                （+ residual，若残差启用）
//   每头独立投影矩阵：W_Q,i [qProj×qSize]、W_K,i [kProj×kSize]（kProj=qProj）、
//   W_V,i [vProj×vSize]、W_O,i [oProj×vDim]（vDim = vProj>0?vProj:vSize）。
//   oProj=0 → 输出 = 各头 h_i 拼接（长度 nHeads·vDim）。
//
//   权重打包布局（官方 cudnnGetMultiHeadAttnWeights 查询 —— SA-0147 探针钉死，
//   非方形 dims 大小编码语义角色唯一）：
//     descriptor dims = [nHeads, out, in]（bias：[nHeads, out, 1] / O-bias [1, out, 1]）
//     元素地址 = wAddr + head·str0 + out·str1 + in·str2（strides 官方报告，
//     实测 Q/K/V 为 head 交错 [in][head][out]、O 为 head 分块 [head][in][out]
//     —— 一律按官方报告的 strides 消费，不硬编）。
//
//   序列数据布局（SeqDataDescriptor，恒等 axes {T,B,Bm,V} 准入）：
//     elem(t,b,0,v) = ((t·B + b)·1 + 0)·VECT + v = (t·B+b)·VECT + v
//   写入域（sentinel 探针钉死）：t ≥ seqLenQO[b] 的输出槽位官方写 **0**。
//   窗口（loWinIdx/hiWinIdx，host 数组）：每 Q 时间步的 K/V 注意窗 [lo, hi)，
//   起点含、终点不含；有效 s 再被 seqLenKV[b] 裁剪。
//   softmax：CUDNN_SOFTMAX_ACCURATE（减 max）；smScaler = sm（描述符给定，
//   非 1/√d 硬编）。
//
//   反向（P4b 三方对照钉死：解析参照 = 官方 = 数值伴随，nonsquare 干净 fp32）：
//     dhh_i[p][t] = Σ_o W_O,i[o][p]·dout[t][o]
//     dP_i[t][s]  = Σ_p v_i[p][s]·dhh_i[p][t]
//     row_i[t]    = Σ_s P_i[t][s]·dP_i[t][s]
//     draw_i[t][s]= sm·P_i[t][s]·(dP_i[t][s] − row_i[t])
//     dqh_i[p][t] = Σ_s draw_i[t][s]·k_i[p][s]
//     dkh_i[p][s] = Σ_t draw_i[t][s]·q_i[p][t]
//     dvh_i[p][s] = Σ_t dhh_i[p][t]·P_i[t][s]
//     dq[t][ci] = Σ_i Σ_p W_Q,i[p][ci]·dqh_i[p][t]   （dK/dV 对称）
//     dW_Q,i[p][ci] = Σ_{b,t} dqh_i[p][t]·q[b][t][ci]（dW_K/dW_V 对称；
//     dW_O,i[o][p] = Σ_{b,t} h_i[p][t]·dout[t][o]；bias 梯度 = 对应维求和，
//     O-bias 跨头共享 → 单向量）
//   addGrad：SET = 覆写；ADD = 累加（探针：ADD(zero)==SET 位级、2×ADD==2·SET）。
//
// ── v1 准入域（保守；域外一律转发 —— 官方行为原样）──────────────────────────
//
//   dtype 全 FLOAT（attnDesc + 4 序列 desc）；computePrec=FLOAT；mathType=
//   DEFAULT；dropout desc 全 NULL（官方 RNG 不可复刻 —— C2b 判例）；beam=1；
//   currIdx=-1（fwd）；恒等布局 axes={T,B,Bm,V}；nQ ≤ 256（窗口参数块）；
//   Tk ≤ 4096（scores 共享）；P/vDim/O/S ≤ 256（blockDim 直映射）；
//   bwd 另要求：全窗（lo=0, hi ≥ nK）+ 全长（lenQO=nQ, lenKV=nK —— 反向的
//   窗口/短序列路径未对官方探针 → 转发）；work ≤ 2^26（性能护栏，域外转发）。
//
// ── reserve 配对（官方 bwd 读 reserve —— 污染探针钉死）───────────────────────
//
//   官方 fwd（训练态）往 reserve 写引擎内部状态（布局不公开），bwd 消费。
//   本地路径不解析官方 reserve：fwd（训练态）写自有 16B 头（magic + 配置
//   指纹）；bwd 校验头 → 匹配才本地，否则转发（官方面对自己的 reserve）。
//   本地 bwd 的重算不依赖 reserve 内容（P 从 q/k/v/weights 重算 —— 与官方
//   无 dropout 时的数学同一），头只作配对凭证。
//
// ── 并行化 ───────────────────────────────────────────────────────────────────
//
//   fwd/dq：block = (b, t)；dkdv：block = (b, s)；dw：一线程一权重元素
//   （顺序 (b,t)/(b,s) 循环 → 确定性，无 atomic）。blockDim = 256。
//   数值：fp32 存储 + double 累加（dot/softmax/归约）—— 与官方干净 fp32 路径
//   差 ~1e-6（容差档 models.cudnn_conv.fp32 覆盖）。
//
//   ⚠ 官方引擎对 4-对齐小维度形状走低精度路径（TF32 类，实测 ~1e-2 相对
//   噪声 —— P4a）；本地内核是精确 fp32 → 差分对照用非 4-对齐形状（官方干净
//   fp32），square 形状以「vs host double 参照」腿覆盖（双独立互证）。

#ifndef OPENCUDA_KERNELS_MHA_LAUNCHER_H_
#define OPENCUDA_KERNELS_MHA_LAUNCHER_H_

#include <cstdint>

namespace opencuda {
namespace kernels {

// 「当前没有 CUDA 上下文」哨兵（与 stf/c2b 同款数值 -1）。
constexpr int kMhaNoContext = -1;

// 准入上限（launcher.h 文件头「v1 准入域」逐条对应；kernel 与准入共用）。
constexpr int kMhaMaxQ = 256;        // nQ（窗口参数块上限）
constexpr int kMhaMaxK = 4096;       // nK（scores 共享上限）
constexpr int kMhaMaxDim = 256;      // P / vDim / O / S（blockDim 直映射）
constexpr long long kMhaWorkBudget = 1LL << 26;  // work 护栏（域外转发）

// ── 内核配置（按值传递 —— 驱动在 launch 时拷入参数空间；POD，确定性布局）──
struct MhaConfig {
  // 形状 / 头数 / 投影维
  int nHeads = 0;
  int qSize = 0, kSize = 0, vSize = 0;
  int qProj = 0, kProj = 0, vProj = 0, oProj = 0;
  int oV = 0;   // 输出 VECT（oProj>0 ? oProj : nHeads·vDim）
  int vDim = 0; // vProj>0 ? vProj : vSize
  int nQ = 0, nK = 0, B = 0;
  double smScaler = 0.0;
  int biasOn = 0;
  int useResidual = 0;
  // 注意力窗（host 数组 → 参数块；nQ ≤ kMhaMaxQ）
  int loWin[kMhaMaxQ] = {};
  int hiWin[kMhaMaxQ] = {};
  // 权重打包布局（官方 GetMultiHeadAttnWeights 报告；elem 单位）
  long long wOff[8] = {};
  int wStr[8][3] = {};
  int wValid[8] = {};
};

// ── 前向问题 ─────────────────────────────────────────────────────────────────
struct MhaForwardProblem {
  MhaConfig cfg;
  const float* q = nullptr;        // [nQ,B,1,qSize] 连续（恒等布局）
  const float* k = nullptr;        // [nK,B,1,kSize]
  const float* v = nullptr;        // [nK,B,1,vSize]
  const float* residual = nullptr; // 可空（useResidual=0 时忽略）
  float* out = nullptr;            // [nQ,B,1,oV]；无效槽位写 0
  const float* weights = nullptr;  // 打包权重（布局 cfg.wOff/wStr）
  const int* devLenQO = nullptr;   // 设备数组（B 元素）—— 官方契约：设备侧读
  const int* devLenKV = nullptr;
  void* reserve = nullptr;         // 训练态：写 16B 头；推理态：nullptr
  uint64_t reserveFingerprint = 0;
  int writeReserve = 0;
};

// ── 反向数据梯度问题（dq/dk/dv 三内核合一启动）───────────────────────────────
struct MhaBwdDataProblem {
  MhaConfig cfg;
  const float* q = nullptr;
  const float* k = nullptr;
  const float* v = nullptr;
  const float* dout = nullptr;  // [nQ,B,1,oV]（= oDesc 布局）
  float* dq = nullptr;          // [nQ,B,1,qSize] 全写
  float* dk = nullptr;          // [nK,B,1,kSize] 全写
  float* dv = nullptr;          // [nK,B,1,vSize] 全写
  const float* weights = nullptr;
  const int* devLenQO = nullptr;
  const int* devLenKV = nullptr;
};

// ── 反向权重梯度问题（dW 四组；addGrad：0=SET 1=ADD）─────────────────────────
struct MhaBwdWeightsProblem {
  MhaConfig cfg;
  const float* q = nullptr;
  const float* k = nullptr;
  const float* v = nullptr;
  const float* dout = nullptr;
  const float* weights = nullptr;  // 前向权重（ADD 模式不改；只读）
  float* dweights = nullptr;       // 与 weights 同布局；SET 覆写 / ADD 累加
  int addGrad = 0;
  const int* devLenQO = nullptr;
  const int* devLenKV = nullptr;
};

int LaunchMhaForward(const MhaForwardProblem& problem, void* stream);
int LaunchMhaBwdData(const MhaBwdDataProblem& problem, void* stream);
int LaunchMhaBwdWeights(const MhaBwdWeightsProblem& problem, void* stream);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_MHA_LAUNCHER_H_
