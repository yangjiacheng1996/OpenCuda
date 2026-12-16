// OpenCuda · cuDNN · 批 C2a BN 训练族的准入（admission）拒绝 per-reason
// 计数（纯观测；SA-0143 · T-cudnn-v1-c2a-bntraining）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0143 给 4 个 legacy BN 训练符号加强定义（W→T）：
//   cudnnBatchNormalizationForwardTraining · cudnnBatchNormalizationForwardTrainingEx ·
//   cudnnBatchNormalizationBackward · cudnnBatchNormalizationBackwardEx。
//   「自研计算为什么没被走到」只能推断为准入转发、无法定位是哪条判据拒的 →
//   **每条判据一个计数器**（与 cudnn_c1_admit_stats.h / cudnn_d1_admit_stats.h
//   同款动机）。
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
//   * 外部工具用 opencuda_cudnn_c2a_<sym>_admit_reject_count(int) 按数值取计数，
//     用 opencuda_cudnn_c2a_admit_reject_summary(int sym) 拿「名字=数值」摘要。
//
// ── 枚举顺序 = 实现文件里准入检查的先后顺序（首个拒绝即计数）───────────────────

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2A_ADMIT_STATS_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2A_ADMIT_STATS_H_

namespace opencuda {
namespace cudnn {
namespace c2a {

// ── 准入拒绝原因（跨符号共享；语义逐符号见各实现文件）──────────────────────────
constexpr int kRejectNone = -1;

enum RejectReason {
  // ── 空指针类 ────────────────────────────────────────────────────────────────
  //    ⚠️ SA-0143 探针实证（与 bn_inference/c1 不同命 —— 同族不同命判例再+1）：
  //    ForwardTraining 的 NULL handle/xDesc/yDesc/statsDesc/x/y/scale/bias/
  //    alpha/beta 官方**全部 2000 无段错误**（NULL runningMean/Var 官方 rc=0 ——
  //    容忍不更新；我们不准入 → 转发，官方行为原样）；
  //    Backward 的 NULL handle/xDesc 官方**段错误**（转发即忠实 —— 严禁进测试）；
  //    其余 NULL（x/dy/dx/scale/dscale/dbias）官方 2000。
  kRejectNullHandle = 0,  // handle == nullptr
  kRejectNullPointer,     // 描述符 / 数据指针 / alpha / beta / running 任一为
                          // nullptr（save/saved 的「配对缺失」另计 SavePairing）

  // ── 描述符读取（desc 状态住在官方不透明对象 → 经官方 getter 读；读不到不猜）──
  kRejectDescGetter,      // 官方 getter 解析不到 / 返回错误 / desc 不可读

  // ── 准入面（本地路径只支持已探针钉死的组合）────────────────────────────────
  //    ⚠️ 顺序纪律（SA-0143 路由测试判例）：**结构判据（mode/bnOps/dtype/rank/
  //    连续/形状/epsilon）先于标量判据（alpha/beta/factor/save 配对）** ——
  //    DOUBLE desc 的 alpha 是 double*，若先读 float* 会误计 alpha_beta 而非
  //    data_type（拒绝原因应反映最结构性的那条）。
  kRejectMode,            // mode ≠ SPATIAL(1)。PER_ACTIVATION(0) 官方训练面
                          //   值级全对（y/running mismatch=0 —— modes 探针）但
                          //   我们的内核是「每通道归约 N*H*W」形态，PERACT 是
                          //   「每 (c,h,w) 归约 N」→ 需另一内核族 → v1 转发。
                          //   SPATIAL_PERSISTENT(2) 值与 SPATIAL byte 级一致
                          //   （探针实证）但官方注记「值域限制」→ 转发（诚实）。
  kRejectBnOps,           // Ex：bnOps ≠ BN(0)。融合面（BN_ACTIVATION /
                          //   BN_ADD_ACTIVATION × 全部 7 个激活 mode）官方在本
                          //   平台**全部 3000 NOT_SUPPORTED**（ex_fuse/ws 探针：
                          //   ws 查询 0 但实跑 3000 —— 融合引擎不存在于 legacy
                          //   面；act=NULL 时官方 2000 —— 路由测试判例）→ 转发。
  kRejectDataType,        // dtype ≠ FLOAT。HALF/BF16 官方 2000（dtypes 探针，
                          //   与 inference 判例一致）；DOUBLE 官方 rc=0 且值对
                          //   （dtypes 探针）但我们只有 fp32 内核 → 转发。
  kRejectRank,            // rank ≠ 4。rank-3/rank-2 官方 2000（ranks 探针）；
                          //   rank-5（3D）官方 rc=0（ranks 探针）但 v1 内核是
                          //   NCHW rank-4 形态 → 转发。
  kRejectNonContiguous,   // 任一参与张量非连续（NCHW 打包步长）。官方对非连续
                          //   rank-4 rc=0（ranks 探针）—— 我们内核按连续写 →
                          //   转发。
  kRejectShape,           // 形状判据（x/y 不同形 / bn desc ≠ 1xCx1x1 /
                          //   dims ≤ 0 / m = N*H*W ≤ 1（无偏方差除零）/
                          //   溢出防御 / Ex 的 y/dz 与 x 异形）
  kRejectEpsilon,         // epsilon < 0（官方下界 CUDNN_BN_MIN_EPSILON = 0.0）

  // ── 标量判据（结构判据之后 —— 见上方顺序纪律）──────────────────────────────
  kRejectAlphaBeta,       // alpha/beta（含反向 4 标量）读取失败或 ≠ 1.0f/0.0f。
                          //   ⚠️ 类型判例：alpha/beta 是 **host float***（官方
                          //   CPU 侧读；double 缓冲低 32 位被读成 0 → 输出全 0；
                          //   传设备指针 → 官方解引用设备 VA **段错误** ——
                          //   SA-0143 探针定位判例）。blend 语义已钉死
                          //   （y = α·bn + β·y_old）但 v1 内核不含 blend → 转发。
  kRejectFactor,          // factor（exponentialAverageFactor）∉ [0,1]。官方对
                          //   任意 double 都回 rc=0 并按仿射公式外推（EDGE 探针：
                          //   f=-0.1/1.5/2 全 rc=0）—— 但 [0,1] 之外的内部精度
                          //   未验证 → 保守转发。
  kRejectSavePairing,     // save 配对缺失：前向 resultSaveMean XOR
                          //   resultSaveInvVariance / 反向 savedMean XOR
                          //   savedInvVariance 只给一个（官方行为未验证 → 转发）

  kRejectLaunchNoContext,  // 当前无 CUDA 上下文
  kRejectLaunchFail,       // 启动/同步/scratch 分配失败（随后仍转发；前向的
                          //   失败窗口语义见 bn_training_launcher.h —— running
                          //   只由 finalize 段触碰，前两段失败转发安全）

  kRejectReasonCount
};

// ── 符号 id（钩子按符号取计数）────────────────────────────────────────────────
enum SymbolId {
  kSymFwdTrain = 0,
  kSymFwdTrainEx,
  kSymBackward,
  kSymBackwardEx,
  kSymCount
};

// 符号名 / 拒绝原因名（钩子摘要用；只读静态表）。
const char* C2ASymbolName(int sym);
const char* C2ARejectReasonName(int reason);

// ── 计数入口（实现文件调用；纯观测，零行为影响）───────────────────────────────
void C2ANoteLocal(int sym);     // 准入通过 + 启动成功 + 完成（= RecordCall false）
void C2ANoteForwarded(int sym); // 转发放行（准入拒绝或启动失败）
void C2ANoteFail(int sym);      // 本地启动/执行失败（随后仍转发；归因用）
void C2ANoteReject(int sym, int reason);  // 准入拒绝（reason 越界则丢弃）

}  // namespace c2a
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_C2A_ADMIT_STATS_H_
