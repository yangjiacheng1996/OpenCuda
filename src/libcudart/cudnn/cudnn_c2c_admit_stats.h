// OpenCuda · cuDNN · 批 C2c Normalization 新 API 族 —— 准入（admission）拒绝
// per-reason 计数（纯观测；SA-0145 · T-cudnn-v1-c2c-normalization）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0145 给 3 个 v7 代 Normalization API 符号加强定义（W→T）：
//   cudnnNormalizationForwardInference · cudnnNormalizationForwardTraining ·
//   cudnnNormalizationBackward（cuDNN 9.24 仍导出、CUDNN_DEPRECATED；
//   **不是** v8+ 新 API —— 见 docs/reports/surface/SA-0145.md §1 的族定位更正）。
//   「自研计算为什么没被走到」只能推断为准入转发、无法定位是哪条判据拒的 →
//   **每条判据一个计数器**（与 cudnn_c2a_admit_stats.h 同款动机）。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**准入判定、转发行为与返回值；
//   * 每条判据一个计数器：**拒绝即对应计数 +1，放行不计**（准入通过单独计入
//     local 作分母；执行失败单独计入 fail）。
//
// ── 枚举的稳定性（对外契约，只追加不改动）──────────────────────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 *RejectReasonCount 之前；
//   * 外部工具用 opencuda_cudnn_c2c_<sym>_admit_reject_count(int) 按数值取计数，
//     用 opencuda_cudnn_c2c_admit_reject_summary(int sym) 拿「名字=数值」摘要。
//
// ── 枚举顺序 = 实现文件里准入检查的先后顺序（首个拒绝即计数）───────────────────
//
//   结构判据（mode/normOps/algo/dtype/rank/连续/形状/epsilon/groupCnt）先于
//   标量判据（alpha/beta/factor/save 配对）—— SA-0143/0145 顺序纪律。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2C_ADMIT_STATS_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2C_ADMIT_STATS_H_

namespace opencuda {
namespace cudnn {
namespace c2c {

// ── 准入拒绝原因（跨符号共享；语义逐符号见各实现文件）──────────────────────────
constexpr int kRejectNone = -1;

enum RejectReason {
  // ── 空指针类 ────────────────────────────────────────────────────────────────
  //    ⚠️ SA-0145 探针实证（同族不同命 —— err 矩阵全表见报告 §1.7）：
  //    ForwardInference 的 NULL handle / NULL xDesc / NULL yDesc /
  //    NULL normScaleBiasDesc / NULL normMeanVarDesc 官方**段错误**
  //    （转发即忠实；这些路径严禁进任何测试，§9.2.1 第 3 条）；其余 NULL
  //    （x/y/scale/bias/mean/var/alpha/beta）官方 2000。
  //    ForwardTraining 的 NULL handle/desc/x/y/scale/bias/alpha 官方全 2000
  //    无段错误（与 legacy BN 训练同命）；NULL runningMean/Var 官方 rc=0
  //    （容忍不更新；我们不准入 → 转发，官方行为原样）。
  //    Backward 的 NULL handle / NULL xDesc 官方**段错误**；NULL y/dz/
  //    normBiasData 官方 rc=0（不消费 —— ygarbage/dz/bias 探针）；其余 NULL
  //    （x/dy/dx/scale/dscale/dbias/alphaDataDiff）官方 2000。
  kRejectNullHandle = 0,  // handle == nullptr
  kRejectNullPointer,     // 消费链上的描述符 / 数据指针 / alpha / beta 任一为
                          // nullptr（save/saved 的「配对缺失」另计 SavePairing；
                          // 不消费面 y/dz/bias/z/act 不计）

  // ── 描述符读取（desc 状态住在官方不透明对象 → 经官方 getter 读；读不到不猜）──
  kRejectDescGetter,      // 官方 getter 解析不到 / 返回错误 / desc 不可读

  // ── 准入面（本地路径只支持已探针钉死的组合）────────────────────────────────
  kRejectMode,            // mode 不在准入集。inf：{PER_ACTIVATION(0),
                          //   PER_CHANNEL(1)} 都值级钉死（bn_inference 内核
                          //   双 mode 原生支持）；trn/bwd：只 PER_CHANNEL(1)
                          //   （stats 内核是「每通道归约 N*H*W」形态；mode=0
                          //   的 trn 官方值级对但需另一内核族 → 转发，c2a 同款；
                          //   mode=0 的 bwd 官方 dx ≠ 官方前向数值梯度
                          //   4/120 mismatch → 语义钉不死 → 转发）。
                          //   越枚举值（2/-1/99）官方 3000 → 转发即忠实。
  kRejectNormOps,         // normOps ≠ NORM(0)。融合面（NORM_ACTIVATION(1) /
                          //   NORM_ADD_ACTIVATION(2) × 全部 7 个激活 mode）官方
                          //   本平台**全部 3000 NOT_SUPPORTED**（inf_act/inf_add/
                          //   train_act/bwd_act/bwd_add 探针；ws 查询 rc=0 size=0
                          //   但实跑 3000 —— 与 C2a Ex 融合「查询绿引擎无」同款）
                          //   → 转发（官方 3000 原样）。ops 越枚举值官方 3000。
  kRejectAlgo,            // algo ≠ STANDARD(0)。PERSIST(1) 值级与 STANDARD
                          //   逐位一致（inf_algo/train extras/bwd extras 探针）
                          //   但官方注记「requires compute capability 6.0+」值域
                          //   限制 → 保守转发（c2a SPATIAL_PERSISTENT 判例）；
                          //   越枚举值（2/-1/99）官方 3000。
  kRejectDataType,        // dtype ≠ FLOAT。HALF 官方 2000（inf/trn/bwd 全拒）；
                          //   BF16 官方 3000（inf）/ 2000（trn fwd；bwd 3000）；
                          //   DOUBLE 官方 rc=0 且值对（double* 标量规则 ——
                          //   inf_dtypes/train_dtypes/bwd_dtypes 探针）但我们只有
                          //   fp32 内核 → 转发。混合 dtype（HALF x + FLOAT stats）
                          //   官方 2000。
  kRejectRank,            // rank ≠ 4。官方三符号 fwd/bwd 均接受 {4,5}
                          //   （rank-5 值级全对 —— inf_ranks/train_ranks 探针；
                          //   bwd rank-5 亦 rc=0 —— bwd_ranks_clean 干净复检；
                          //   第一版探针的「bwd rank-5 → 2000」是 dyData=NULL
                          //   混杂 —— err 矩阵 NULL dy → 2000），但 v1 内核是
                          //   NCHW rank-4 形态 → rank-5 转发；rank-2/3 官方
                          //   2000（三符号同）。
  kRejectNonContiguous,   // 任一参与张量非连续（NCHW / stats 打包步长）。官方
                          //   对非连续的行为未逐探针 → 我们内核按连续写 → 转发。
  kRejectShape,           // 形状判据（x/y 不同形 / dims ≤ 0 / stats desc ≠
                          //   [1,C,1,1]（mode=1）或 [1,C,H,W]（mode=0 inf）打包 /
                          //   m = N*H*W ≤ 1（trn/bwd 无偏方差除零防御 + 官方
                          //   m=1 行为未验证）/ 溢出防御 / dy/dx 与 x 异形）
  kRejectEpsilon,         // epsilon < 0（官方下界 0：eps=0 rc=0 值对，eps=-1
                          //   官方 2000 —— inf_eps 探针）。
  kRejectGroupCnt,        // groupCnt ≠ 1（头文件「Place hold for future work,
                          //   should be set to 1 now」；0/2/-1 官方 3000 ——
                          //   inf_group/derive 探针；derive groupCnt=2 亦 3000）。

  // ── 标量判据（结构判据之后 —— 见上方顺序纪律）──────────────────────────────
  kRejectAlphaBeta,       // alpha/beta（含反向 4 标量）读取失败或 ≠ 1.0f/0.0f。
                          //   ⚠️ 类型判例（inf_blend 探针 + err alpha_device）：
                          //   alpha/beta 是 **host float***（官方 CPU 侧读；
                          //   double 缓冲低 32 位被读成 0 → 输出全 0；传设备
                          //   指针 → 官方解引用设备 VA **段错误** —— 三符号同命）。
                          //   blend 语义已钉死（y = α·norm + β·y_old，inf_blend
                          //   a=2/b=0.5 mismatch=0）但 v1 内核不含 blend → 转发。
  kRejectFactor,          // factor（exponentialAverageFactor）∉ [0,1]。官方对
                          //   任意 double 都回 rc=0 并按仿射公式外推（train_factor
                          //   探针：f=-0.1/1.5/2 全 rc=0、runmean 仿射 mismatch=0）
                          //   —— 但 [0,1] 之外的内部精度未验证 → 保守转发
                          //   （c2a kRejectFactor 同款）。
  kRejectSavePairing,     // save 配对缺失：前向 resultSaveMean XOR
                          //   resultSaveInvVariance / 反向 savedMean XOR
                          //   savedInvVariance 只给一个 → 官方 2000（trn 探针：
                          //   sm 单独 / sv 单独 均 2000；双 NULL rc=0 容忍不写；
                          //   双给 rc=0）→ 转发（官方行为原样）。

  kRejectLaunchNoContext,  // 当前无 CUDA 上下文
  kRejectLaunchFail,       // 启动/同步/scratch 分配失败（随后仍转发；前向的
                           // 失败窗口语义见 bn_training_launcher.h —— running
                           // 只由 finalize 段触碰，前两段失败转发安全）

  kRejectReasonCount
};

// ── 符号 id（钩子按符号取计数）────────────────────────────────────────────────
enum SymbolId {
  kSymInf = 0,  // cudnnNormalizationForwardInference
  kSymTrn,      // cudnnNormalizationForwardTraining
  kSymBwd,      // cudnnNormalizationBackward
  kSymCount
};

// 符号名 / 拒绝原因名（钩子摘要用；只读静态表）。
const char* C2CSymbolName(int sym);
const char* C2CRejectReasonName(int reason);

// ── 计数入口（实现文件调用；纯观测，零行为影响）───────────────────────────────
void C2CNoteLocal(int sym);     // 准入通过 + 启动成功 + 完成（= RecordCall false）
void C2CNoteForwarded(int sym); // 转发放行（准入拒绝或启动失败）
void C2CNoteFail(int sym);      // 本地启动/执行失败（随后仍转发；归因用）
void C2CNoteReject(int sym, int reason);  // 准入拒绝（reason 越界则丢弃）

}  // namespace c2c
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2C_ADMIT_STATS_H_