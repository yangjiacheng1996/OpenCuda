// OpenCuda · 自写内核 · BN 训练族的主机侧启动器接口（SA-0143）
//
// 与 bn_inference_launcher.h **完全同一套套路**：
//   1. 运行时 dlopen("libcuda.so.1") + dlsym 取全部驱动函数
//      —— 构建期不链接驱动（产物不得新增 NEEDED 依赖）；
//   2. 用当前上下文（cuCtxGetCurrent）—— 没有当前上下文 → 返回
//      kBNTrainingNoContext，由上层转发放行；
//   3. 模块按上下文缓存（模块与上下文绑定），互斥量保护；
//   4. cuLaunchKernel 启动，错误绝不吞掉（原样返回给上层）。
//
// ── 前向的三段式（stats → 复用推理归一化 → finalize）与失败窗口语义 ─────────
//
//   训练前向与推理/卷积的关键差别：**running stats 是 in/out（原地更新）** ——
//   「本地算了一半再转发」不再天然幂等（官方会在我们的半写上再叠一次 EMA）。
//   为此把前向拆成三段，**running/save 只由最后一段（finalize）触碰**：
//
//     ① EnsureBnTrainingScratch + LaunchBnTrainingStats：只写 scratch；
//        入队失败 → running 未被碰 → 转发安全；
//     ② LaunchBnInference（**复用** bn_inference_launcher，值级判别已钉死）：
//        只写 y；入队失败 → running/save 未被碰 → 转发安全（y 由官方重算，
//        alpha=1/beta=0 全量覆写）；
//     ③ LaunchBnTrainingFinalize：EMA + save；入队失败 → 前两段已入队但
//        running 未被我们更新 → 转发安全（官方重算 y 幂等 + 官方做一次 EMA）。
//
//   ⚠️ 已知限制（交付报告申报）：三段全部入队成功但**同步失败**（need_sync
//   兜底路径）时转发 → 官方会再叠一次 EMA（双更新窗口）。该窗口要求驱动级
//   同步失败（上下文已损坏级故障）—— bn_inference 同款窗口，概率≈0，申报在案。
//
// ── scratch 生命周期 ─────────────────────────────────────────────────────────
//
//   stats 内核需要两块 C-float 设备缓冲（batch mean/var）传给复用推理内核。
//   **按上下文缓存、只增不缩、进程生命周期不释放**（与模块缓存同款理由：
//   cuMemFree 对已入队内核的使用无流序保证；C 有界 → 泄漏上界 = 2*C*4 字节
//   × 增长次数，可忽略）。

#ifndef OPENCUDA_KERNELS_BN_TRAINING_LAUNCHER_H_
#define OPENCUDA_KERNELS_BN_TRAINING_LAUNCHER_H_

#include <cstdint>

#include "kernels/bn_inference_launcher.h"  // BnInferenceProblem（复用段直接填它）

namespace opencuda {
namespace kernels {

// 「当前没有 CUDA 上下文」哨兵（与 im2col/gemm/bn_inference 同款数值 -1）。
constexpr int kBNTrainingNoContext = -1;

// ── stats 段问题（fp32；NCHW 连续 —— 准入面核对）────────────────────────────
struct BnTrainingStatsProblem {
  const float* x = nullptr;      // 输入（设备地址）
  float* scratch_mean = nullptr; // 出：batch mean[C]（设备）
  float* scratch_var = nullptr;  // 出：batch biased variance[C]（设备）
  int n_count = 0;
  int c_count = 0;
  int h_size = 0;
  int w_size = 0;
};

// ── finalize 段问题（running in/out + save 可选）─────────────────────────────
struct BnTrainingFinalizeProblem {
  const float* scratch_mean = nullptr;
  const float* scratch_var = nullptr;
  float* run_mean = nullptr;    // in/out（设备）
  float* run_var = nullptr;     // in/out（设备）
  float* save_mean = nullptr;   // 可空（设备；非空 → 写 batch mean）
  float* save_invstd = nullptr; // 可空（设备；非空 → 写 1/sqrt(var+eps)，
                                //   官方 resultSaveInvVariance 的真实语义）
  int c_count = 0;
  double factor = 0.0;  // exponentialAverageFactor（double；准入面已核 [0,1]）
  double eps = 0.0;
  int m = 0;            // 每通道归约数 N*H*W（准入面已核 ≥ 2）
};

// ── 反向问题（dx/dscale/dbias；saved 可空 = 官方重算路径）────────────────────
struct BnTrainingBackwardProblem {
  const float* x = nullptr;
  const float* dy = nullptr;
  float* dx = nullptr;             // out（betaDataDiff=0 → 全量覆写）
  const float* scale = nullptr;    // bnScale
  const float* saved_mean = nullptr;    // 可空（空 → 从 x 重算）
  const float* saved_invstd = nullptr;  // 可空（**逆标准差**语义，与 save 闭环）
  float* dscale = nullptr;         // out dBnScaleResult
  float* dbias = nullptr;          // out dBnBiasResult
  int n_count = 0;
  int c_count = 0;
  int h_size = 0;
  int w_size = 0;
  float eps = 0.0f;
};

// scratch 保障：返回 mean/var 设备指针（布局 [mean:C][var:C]）。
// 0 = 成功；kBNTrainingNoContext / CUresult（分配失败）。
int EnsureBnTrainingScratch(int c_count, const float** mean_out,
                            const float** var_out);

// 三段启动（返回 0 / kBNTrainingNoContext / CUresult；语义见文件头）。
int LaunchBnTrainingStats(const BnTrainingStatsProblem& problem, void* stream);
int LaunchBnTrainingFinalize(const BnTrainingFinalizeProblem& problem,
                             void* stream);
int LaunchBnTrainingBackward(const BnTrainingBackwardProblem& problem,
                             void* stream);

// 观测钩子（本进程内各内核实际启动次数）。
uint64_t BnTrainingStatsLaunchCount();
uint64_t BnTrainingFinalizeLaunchCount();
uint64_t BnTrainingBackwardLaunchCount();

}  // namespace kernels
}  // namespace opencuda

#endif  // OPENCUDA_KERNELS_BN_TRAINING_LAUNCHER_H_
