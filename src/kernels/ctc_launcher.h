// OpenCuda · 自写内核 · cuDNN legacy CTC 损失族的主机侧启动器接口
//（SA-0148 · T-cudnn-v1-xl-ctc）
//
// ── 语义 grounding（SA-0148 探针全表见 docs/reports/surface/SA-0148.md）──────
//
//   CTC（Connectionist Temporal Classification）损失 = forward-backward 算法在
//   格上空求和 + blank 标签。**净室参照 = 公开算法**（Graves 2006 forward-
//   backward；自动机状态 0..2U：偶数 2k = 已消费 k 个标签且刚发 blank/起始；
//   奇数 2k+1 = 正在重复 y[k]）：
//
//   边（发符号 a；blank = **0** —— 探针钉死，非 A-1）：
//     2k   --B--> 2k；2k --y[k]--> 2k+1 (k<U)；2U --B--> 2U（**无回入边** ——
//            runs-first 折叠序下完成后重发 y[U-1] 会在尾部多出一个 y[U-1]）；
//     2k+1 --y[k]--> 2k+1；2k+1 --B--> 2k+2；
//          2k+1 --y[k+1]--> 2k+3（**仅当 y[k+1] != y[k]** —— fx2 探针钉死：
//          相邻重复标签的边界必须由 blank 标记，否则折叠会合并）。
//   接受态 {2U-1, 2U}。折叠序 = **runs-first**（先缩相邻重复段再去 blank ——
//   uni 探针暴力枚举钉死；blanks-first 不匹配）。
//
//   A[m][s] = 消费 m 个符号后处于状态 s 的路径概率和；A[0][0]=1（虚拟起点）。
//   B[m][s] = 状态 s 起消费符号 m..T-1 且最终接受的概率和；B[T][accept]=1。
//   Z = Σ_{accept} A[T][s]；cost = -log Z（NONE：p 原样；SOFTMAX：p=softmax）。
//   grad(j,a) = -(1/Z)·Σ_{(s,a,s')} A[j][s]·B[j+1][s']（p_t(a) 在推导中消去）。
//
//   ⚠ 梯度修正项（NONE 模式，官方行为 —— 经验规则 + 结构验证，机制未解释）：
//     official_grad(t,a) = g(t,a) + p_t(a)·1[g(t,a) == 0]
//     修正集 = t 时刻不可发出的类（零后验类）—— suite 5 形状族 30/30 点精确
//     （~1e-6）+ 修正集随 t 变化与自动机「带完成可达性」分析逐一吻合。
//     SOFTMAX 模式：official_grad = Jacobian∘g = p·(g - Σ_b p_b·g_b)（零后验类
//     自动得 p —— D=Σp·g=-1 恒等式；softmax 模式 t=0 精确匹配）。
//
//   写入域（sentinel 探针钉死）：costs[n]（N 个 float）；gradients 仅 t <
//   inputLengths[n] 的槽位被写（t ≥ L 的槽位官方不碰 —— 本地内核同）。
//
//   OOB（L < minLen(y) = U + 相邻重复对数 —— fx6/fx7 + oob fixture 钉死：
//   非 2U-1 判据）：官方 cost=0；ZERO_OOB → grads 全 0；SKIP_OOB → grads 不碰。
//   **准入面把 OOB 拒之门外（转发）** —— 本地内核只处理可行样本。
//
// ── v1 准入域（保守；域外一律转发 —— 官方行为原样）──────────────────────────
//
//   dtype 全 FLOAT（probsDesc/gradientsDesc；DOUBLE/HALF 官方 2000 —— dt 探针）；
//   rank 恒 3（官方 2000 —— rank 探针）；连续布局 strides=[N·A, A, 1]（strided
//   desc 官方尊重 strides 但本地 v1 只收连续）；compType=FLOAT；normMode ∈
//   {NONE, SOFTMAX}；ctcGradMode ∈ {ZERO, SKIP}（OOB 已拒 → 实际不影响）；
//   maxLabelLength 不影响计算（maxlabel/fresh-desc 探针）→ 不检；algo ∈ {0,1}；
//   标签 ∈ [1, A-1]（**blank=0 → 标签含 0 = 无效输入** —— n1b 探针官方行为
//   钉不死 → 拒绝转发）；U ≥ 1（U=0 规则破坏 —— fx8 → 拒绝转发）；L ∈ [1,T]
//   且 L ≥ minLen(y)（OOB/L=0 拒绝转发 —— fx9 官方 5003 与批内 rc=0 不一致）；
//   workspace ≥ max(官方报告值, 本地需求)（官方校验 ws —— wssmall 探针 2000）；
//   N ≤ 64；A ≤ 256；U ≤ 255；T ≤ 4096；N·Umax ≤ 4096；alpha 存储 ≤ 64MB。
//
// ── 并行化 ───────────────────────────────────────────────────────────────────
//
//   block = 样本 n（gridDim.x = N）；blockDim = 256。forward/backward 的 t 循环
//   串行（CTC 递推本质），t 内线程映射状态（S ≤ 511）/类（A ≤ 256）。
//   alpha 全层存 workspace（N·T·Smax float）；beta 滚动两代共享内存。
//   数值：fp32 存储 + double 累加（Z/M/D）—— 与官方干净 fp32 路径差 ~1e-6
//   （容差档 models.cudnn_conv.fp32 覆盖；MHA 同款判据）。
//   确定性：无 atomic、顺序循环 → 同输入 bitwise 可复现（det 探针钉死）。
//
// ── v8 vs legacy ─────────────────────────────────────────────────────────────
//
//   v8 = legacy 语义 + labels/lengths 在设备（头文件文档）；探针钉死：有效输入
//   下 cost/grads 与 legacy **bitwise 一致**（v8 模式探针）。本地路径：v8 由
//   门控 D2H 校验标签后，内核直接读调用方设备数组（legacy 由启动器 H2D 暂存
//   进 workspace 前缀）。

#ifndef OPENCUDA_KERNELS_CTC_LAUNCHER_H_
#define OPENCUDA_KERNELS_CTC_LAUNCHER_H_

#include <cstddef>
#include <cstdint>

namespace opencuda {
namespace kernels {

// 「当前没有 CUDA 上下文」哨兵（与 mha/stf/c2b 同款数值 -1）。
constexpr int kCtcNoContext = -1;

// 准入上限（launcher.h 文件头「v1 准入域」逐条对应；kernel 与准入共用）。
constexpr int kCtcMaxBatch = 64;    // N
constexpr int kCtcMaxAlpha = 256;   // A
constexpr int kCtcMaxU = 255;       // 单样本标签数（Smax = 2U+1 ≤ 511）
constexpr int kCtcMaxT = 4096;      // desc 的 T
constexpr int kCtcMaxTotalLabels = 4096;  // N·Umax（暂存缓冲 + D2H 栈缓冲）
constexpr long long kCtcAlphaBudget = 64LL << 20;  // alpha 存储护栏（64MB）

// ── 内核配置（按值传递 —— 驱动在 launch 时拷入参数空间；POD，< 1KB）──────────
struct CtcConfig {
  int N = 0;
  int T = 0;   // desc dim0（时间步上限；alpha 存储跨步）
  int A = 0;   // desc dim2（字母表大小）
  int Umax = 0;
  int Smax = 0;  // 2·Umax+1
  int logSpace = 0;  // normMode == SOFTMAX
  int wantGrad = 0;  // gradients != NULL
  // 指针（设备）
  const float* probs = nullptr;  // [T][N][A] 连续
  float* costs = nullptr;        // [N]
  float* grads = nullptr;        // [T][N][A] 连续（wantGrad=0 时 nullptr）
  float* alphaWs = nullptr;      // [N][T][Smax] alpha 全层存储
  const int* labelsDev = nullptr;       // 打包标签（legacy：ws 暂存；v8：调用方设备）
  const int* labelLengthsDev = nullptr;  // [N]
  const int* inputLengthsDev = nullptr;  // [N]
};

// ── CTC 损失问题 ─────────────────────────────────────────────────────────────
struct CtcLossProblem {
  CtcConfig cfg;
  // workspace 布局（门控计算，启动器消费）：
  //   [0, stageBytes)              ：legacy 标签暂存（labels + labelLengths +
  //                                  inputLengths，int；16 对齐）；v8 = 0
  //   [stageBytes, ...)            ：alpha 存储 N·T·Smax float
  size_t stageBytes = 0;
  size_t alphaBytes = 0;
  // legacy 标签暂存源（host；v8 不用 —— cfg.labelsDev 等直指调用方设备数组）。
  bool legacyLabels = false;
  const int* hostLabels = nullptr;         // 打包标签（labelsCount 个）
  size_t labelsCount = 0;                  // Σ labelLengths
  const int* hostLabelLengths = nullptr;   // [N]
  const int* hostInputLengths = nullptr;   // [N]
};

// 启动 CTC 损失内核（流 = stream；nullptr = 默认流）。返回 0 = 成功；
// kCtcNoContext = 无上下文；其他 = 驱动错误码。
int LaunchCtcLoss(const CtcLossProblem& problem, void* stream);

// workspace 需求（门控与启动器共用）：返回总字节数；溢出/超护栏 → false。
bool CtcWorkspaceBytes(const CtcConfig& cfg, bool legacyLabels, size_t* bytes);

// 门控用同步 D2H（v8 标签校验；无上下文/驱动不可用 → 非 0 → 门控拒绝 → 转发）。
int CtcMemcpyDtoH(void* dst, const void* src, size_t bytes);

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_CTC_LAUNCHER_H_