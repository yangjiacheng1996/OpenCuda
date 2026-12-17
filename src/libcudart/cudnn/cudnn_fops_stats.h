// OpenCuda · cuDNN · FusedOps 融合算子框架族的准入（admission）计数与观测钩子
//（SA-0149 · T-cudnn-v1-xl-fusedops · 纯观测）
//
// ── 这个文件解决什么问题 ──────────────────────────────────────────────────────
//
//   SA-0149 给 2 个 legacy cudnn FusedOps 引擎面符号定分类：
//   cudnnMakeFusedOpsPlan 与 cudnnFusedOpsExecute **双双 = EP → 维持 W typed
//   弱桩**（C2b 裁决 #3 判例；诚实出口不是失败 —— 任务书 SA-0149 §一）。
//   本批**没有任何强定义**（生成器弱桩继续转发官方）→ 没有准入路径 →
//   所有计数**恒 0**。钩子保留的意义（沿 SA-0146 GridGenerator 判例）：
//     * 对外钩子面不缩（工具引用不破）；
//     * 单测可断言「EP 符号不经过准入计数」这一不变量
//       （test_cudnn_fops.cc · CudnnFopsHooksZero）；
//     * append-only 契约为未来批次保留结构（若 PM 裁决复活某符号的本地路径，
//       Note* 入口与计数数组直接可用，不移位任何已发布数值）。
//
// ── 为什么双双 EP（证据链全文见 docs/reports/surface/SA-0149.md）──────────────
//
//   * **plan 不透明（Execute 的决定性判据）**：cudnnFusedOpsPlan_t 的算子图与
//     常量绑定**无任何官方 getter** —— 头文件穷举（仅 Create/Destroy/Make/
//     Execute 四函数触碰 plan）+ nm 穷举（全部子库导出面恰好 12 个 FusedOps
//     符号，无 plan 读取面）双层钉死。Execute 的本地实算需要 plan 内的算子图 +
//     const 绑定 → 信息论上不可得 → EP。SA-0137 E4（Set 写穿调用者对象 =
//     官方以传入指针为自有状态容器 → 影子创建 = SA-0090 崩溃红线）+ E5（地址
//     复用 100% → 影子映射钉死）封死一切旁路。
//   * **Make 的接受谓词 = 官方内部知识（无公开锚）**：Make 自述「Compiles the
//     plan」（引擎编译）。官方调试日志（公开 env 接口 CUDNN_LOGDEST_DBG/
//     CUDNN_LOGLEVEL_DBG）暴露内部谓词：op=3 拒于
//     cudnnBatchNormFinalizeStatsInferenceMakePlanInternal 的
//     !isTensor1C11(bnScaleBiasMeanVarDesc) —— **连官方
//     cudnnDeriveBNTensorDescriptor 派生的规范 [1,C,1,1] desc 都被拒**；
//     op=0 拒于 cudnnGetConvolutionNdForwardOutputDim 的
//     xDesc/wDesc/yDesc nbDims 交叉检查 —— 全 rank-4 显式 Nd setter 仍拒，
//     三槽同对象才过第一谓词、随即拒于 convDesc->arrayLength !=
//     (filterDesc->nbDims - 2)（内部字段算术与任何公开配置不一致）。
//     谓词语义无公开文档 → 本地复现需官方内部知识（SA-0107 §3.9/§3.10 判例）。
//   * **Make/Execute 耦合（独立证据，非连坐依据）**：Execute 未 Make 先行 →
//     官方 1001 NOT_INITIALIZED（plan 必须是官方编译产物）；Make 的产物只有
//     官方 Execute 能消费 → Make 必须产官方兼容 plan → Make 独立地也不可本地化。
//     两符号**各自独立**钉死（不连坐）。
//   * **第 26 次预警（可复用判别）**：FusedOps = 独立 plan-based 引擎（7 个固定
//     融合图案 + 引擎编译 + 官方自带 libcudnn_engines_runtime_compiled.so.9）。
//     BN 折叠数学公开（eqs=s·rsqrt(v+eps)、eqb=b−m·eqs —— 探针 CPU 参照已实现），
//     但框架级绑定（哪个 op + 哪些参数）锁在不透明 plan 里 → 既有 T 算子
//     （conv/BN/act/softmax 各自独立 legacy API）无法在框架级组合复用。
//
// ── 红线（本文件只加观测）──────────────────────────────────────────────────────
//
//   * 计数**绝不影响**转发行为与返回值；
//   * EP 符号无准入路径 → 计数恒 0（Note* 入口本批**永不调用** —— 保留作文档）。
//
// ── 枚举的稳定性（对外契约，只追加不改动）──────────────────────────────────────
//
//   * 数值**只追加不改动**：新判据的新原因加在 *RejectReasonCount 之前；
//   * 外部工具用 opencuda_cudnn_fops_<sym>_admit_reject_count(int) 按数值取计数，
//     用 opencuda_cudnn_fops_admit_reject_summary(int sym) 拿「名字=数值」摘要。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_FOPS_STATS_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_FOPS_STATS_H_

namespace opencuda {
namespace cudnn {
namespace fops {

// ── 准入拒绝原因（跨符号共享；语义逐符号见各实现文件）──────────────────────────
//
//   ⚠️ SA-0149 探针实证（失败模式逐函数，err 矩阵 + 日志诊断）：
//   * Make 的 NULL handle/plan/constPack/wssize → 官方一律 **2000**（不崩溃 ——
//     验证门先于解引用）；
//   * Execute 的 NULL handle / NULL varPack → 官方 **2000**；
//     **NULL plan → 官方段错误**（无校验直接解引用 —— 严禁进共享套件，
//     §9.2.1 第 3 条）；
//   * Execute 未 Make 先行 → 官方 **1001** NOT_INITIALIZED（Make/Execute 硬耦合）；
//   * op=3 的 Make 在「无 desc 且无 placeholder」组合 → 官方**段错误**
//     （不校验完整性直接进编译路径解引用 —— 毒化面，红线 D：不进共享套件）。
//   → 本批 EP：无准入路径，以下原因**全部不触发**（kRejectEpExit 保留作文档）。
enum RejectReason {
  kRejectEpExit = 0,  // **EP 出口**（Make/Execute 双双 —— ⚠️ 不再被任何代码
                      // 路径触发：EP = 维持 W 弱桩（C2b 裁决 #3 判例），W 桩不经
                      // 过准入计数。本条目按 append-only 契约保留作文档。
                      // 证据链：本文件头 + SA-0149.md §EP）

  kRejectReasonCount
};

// ── 符号 id（钩子按符号取计数）────────────────────────────────────────────────
// ⚠️ append-only：两符号均无代码路径触发（EP → W 弱桩）；保留不移位。
enum SymbolId {
  kSymMakePlan = 0,  // cudnnMakeFusedOpsPlan —— EP → W（保留不触发）
  kSymExecute,       // cudnnFusedOpsExecute  —— EP → W（保留不触发）
  kSymCount
};

// 符号名 / 拒绝原因名（钩子摘要用；只读静态表）。
const char* FopsSymbolName(int sym);
const char* FopsRejectReasonName(int reason);

// ── 计数入口（实现文件调用；纯观测，零行为影响）───────────────────────────────
// ⚠️ 本批（双 EP）**永不调用** —— 保留作 append-only 契约结构（未来批次复活
// 本地路径时直接可用）。对应钩子恒 0。
void FopsNoteLocal(int sym);     // 准入通过 + 启动成功 + 完成（= RecordCall false）
void FopsNoteForwarded(int sym); // 转发放行（准入拒绝或启动失败）
void FopsNoteFail(int sym);      // 本地启动/执行失败（随后仍转发；归因用）
void FopsNoteReject(int sym, int reason);  // 准入拒绝（reason 越界则丢弃）

}  // namespace fops
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_FOPS_STATS_H_
