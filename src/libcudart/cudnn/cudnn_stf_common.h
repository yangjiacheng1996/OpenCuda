// OpenCuda · cuDNN · SpatialTf 采样族 —— 共享准入 + 本地执行（SA-0146 ·
// 内部头，不导出）
//
// 任务：T-cudnn-v1-spatialtf
//
// 实现文件（cudnn_stf_sampler.cc）共用的：
//   * 官方 getter 解析与 desc 快照（复用 cudnn_b1_common.h 的 TensorSnapshot /
//     ReadTensorSnapshot / IsContiguous / SameShape / TensorTotal /
//     ResolveStreamChoice —— B1 已钉死的读取件；**不解引用**官方不透明结构，
//     读不到不猜 → 转发）；
//   * 2 条本地路径的准入构建器（TryBuildLocalSf* —— 判据顺序 = 拒绝原因枚举
//     顺序，首个拒绝即计数）+ 本地执行器（RunLocalSf* —— 流三态判据 + 入队 +
//     兜底同步 + RecordCall false）。
//
// ── 为什么没有 GridGenerator 的准入构建器（EP → W）────────────────────────────
//
//   GridGenerator×2 的 grid 形状/dtype/rank 唯一来源是 stDesc（签名无张量
//   desc），而 stDesc **无公开 getter**（SA-0146 头文件扫描 + 探针实证 ——
//   详见 cudnn_stf_admit_stats.h 文件头）→ 本地路径不可行 → **维持 W typed
//   弱桩**（C2b 裁决 #3 判例）。kSymGgFwd/kSymGgBwd/kRejectEpExit 保留作文档
//   （不触发；钩子恒 0）。证据链：docs/reports/surface/SA-0146.md §EP。
//
// ── 为什么没有 SamplerBackward 的准入构建器（诚实出口 → W）────────────────────
//
//   官方 bwd 存在 **stDesc 验证门**：stDesc 空间维必须 == dyDesc 空间维，
//   否则 2000（probe3 c1–c6 钉死：st[4,5]+dy[3,6]→2000；st[3,6]+dy[3,6]→0；
//   dx==dy 不能替代）。stDesc **无公开 getter** → 本地路径无法验证该门 →
//   无法保证「st≠dy 时官方 2000 透传」（本地会伪造成功 —— §5.3 红线）→
//   **维持 W typed 弱桩**。计算语义本身已钉死（sb/sb2/sb_numleg 探针
//   bit-exact：dx 散射 + dgrid 解析梯度 + 官方 bwd = 官方 fwd 精确伴随）并
//   完整记录于 docs/reports/surface/SA-0146.md §bwd-出口（若 PM 裁决改判
//   可复活）。kSymSfBwd 钩子保留但恒 0（append-only 契约）。
//
// ── 语义 grounding（全部来自 SA-0146 探针，~/sa0146/probe_out/）──────────────
//
//   * Sampler fwd：y = α·bilinear(x, grid) + β·y_old；坐标映射
//     x_pix=(gx+1)(W−1)/2（align_corners=true 逆变换；coord1 拒）；floor
//     （round 拒）；**零填充边界**（clamp/reflection 拒）；逐通道；输出形状
//     = yDesc 空间维（stDesc 空间维无关）；grid [N,OH,OW,2] 通道序 (x,y)；
//     grid/x/y dtype = 张量 desc dtype（stDesc.dataType 调用时死亡 —— 两个
//     不匹配组合实证）；α/β = host 标量随张量 dtype（FLOAT→float*）；
//     blend 已实现（4 组 α/β mismatch=0 —— **不限** 1.0/0.0）；
//   * Sampler bwd：dx = α·scatter(dy 经双线性权重) + β·dx_old；
//     dgrid = αD·Σ_c dy·∂s/∂g + βD·dgrid_old（解析式 sb2 mismatch=0；
//     官方 bwd = 官方 fwd 精确伴随 —— sb_numleg 中心差分 ~1e-5）；全写语义
//     （sentinels 探针）→ 失败后转发安全；
//   * 接受域：dtype 只 FLOAT（v1 只 fp32 内核；DOUBLE/HALF 官方值级全对 →
//     转发）；rank 只 4（官方调用时 rank≠4 → 3000；stDesc rank 无关）；
//     空间维 ≥ 2（H=1/W=1 未探针 → 转发）；连续；x==y / dx 与 x,dy 别名 /
//     dgrid 与 dy,grid 别名 → 转发；
//   * 尖锐边（文档化）：grid 坐标恰落像素整数边界时导数不连续（角点对翻转）；
//     官方内部坐标精度在 H=4/W=5 不可区分 → 内核用 double 坐标映射（与
//     sb2 全绿参照一致）；NaN/超大 grid 值 → 全角点 OOB → 贡献 0（官方行为
//     未定义区，文档化）。

#ifndef OPENCUDA_LIBCUDART_CUDNN_CUDNN_STF_COMMON_H_
#define OPENCUDA_LIBCUDART_CUDNN_CUDNN_STF_COMMON_H_

#include <cudnn.h>

#include <cmath>
#include <cstdint>

#include "forward/forward_dispatch.h"
#include "kernels/im2col_launcher.h"  // 只用其中的 SynchronizeStream（兜底同步）
#include "kernels/stf_sampler_launcher.h"
#include "libcudart/cudnn/cudnn_b1_common.h"
#include "libcudart/cudnn/cudnn_stf_admit_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace opencuda {
namespace cudnn {
namespace stf {

using namespace opencuda::cudnn::b1;  // TensorSnapshot 等（B1 已钉死的读取件）

// RecordCall 用的符号名（= 官方符号名）。
inline const char* ForwardSymbolName(int sym) {
  return StfSymbolName(sym);
}

// 公共执行尾：兜底同步 + RecordCall(false) + NoteLocal。
// 返回 true = 本地完成；false = 调用方应转发（已计数）。
inline bool FinishLocal(int sym, const opencuda::cudnn::StreamChoice& choice,
                        int launch_rc, int no_context_sentinel) {
  if (launch_rc == 0) {
    if (choice.need_sync) {
      const int sync_rc = opencuda::kernels::SynchronizeStream(nullptr);
      if (sync_rc != 0) {
        StfNoteFail(sym);
        return false;
      }
    }
    opencuda::forward::RecordCall("cudnn", ForwardSymbolName(sym),
                                  /*forwarded=*/false);
    StfNoteLocal(sym);
    return true;
  }
  if (launch_rc == no_context_sentinel) {
    StfNoteReject(sym, kRejectLaunchNoContext);
  } else {
    StfNoteFail(sym);
  }
  return false;
}

// ════════════════════════════════════════════════════════════════════════════
// Sampler 前向（hybrid：张量 desc 经官方 getter 读；stDesc 不读 —— 探针钉死
// 其调用时死亡）
// ════════════════════════════════════════════════════════════════════════════

inline bool TryBuildLocalSfForward(
    int sym, cudnnHandle_t handle,
    const cudnnSpatialTransformerDescriptor_t st_desc, const void* alpha,
    const cudnnTensorDescriptor_t x_desc, const void* x, const void* grid,
    const void* beta, const cudnnTensorDescriptor_t y_desc, void* y,
    kernels::StfSfForwardProblem* jobs) {
  auto reject = [sym](int reason) {
    StfNoteReject(sym, reason);
    return false;
  };
  if (jobs == nullptr) {
    return reject(kRejectShape);
  }
  // ① handle（NULL：官方 2000 —— 探针；转发忠实，该路径可测）。
  if (handle == nullptr) {
    return reject(kRejectNullHandle);
  }
  // ② 必需指针（stDesc/alpha/beta/xDesc/yDesc：官方 NULL → **段错误** ——
  //    探针；x/grid/y：官方 2000 —— 探针。全部转发 = 官方行为原样；段错误
  //    路径严禁进测试）。stDesc 本身**不被本地路径消费**（探针钉死）——
  //    只要求非空（官方契约面：NULL → 段错误，我们转发让官方自己面对）。
  if (st_desc == nullptr || alpha == nullptr || beta == nullptr ||
      x_desc == nullptr || y_desc == nullptr || x == nullptr ||
      grid == nullptr || y == nullptr) {
    return reject(kRejectNullPointer);
  }
  // ③ 描述符快照：xDesc/yDesc 经官方 getter（hybrid 正常面）；读不到不猜。
  GetTensorNdDescriptorFn getter = ResolveGetTensorNdDescriptor();
  TensorSnapshot xs;
  TensorSnapshot ys;
  if (!ReadTensorSnapshot(getter, x_desc, &xs) ||
      !ReadTensorSnapshot(getter, y_desc, &ys)) {
    return reject(kRejectDescGetter);
  }
  // ④ dtype：x/y 全 FLOAT 且一致（v1 只 fp32 内核；DOUBLE/HALF 官方值级
  //    全对 —— sf_dtype 探针 —— 但转发）。
  if (xs.data_type != CUDNN_DATA_FLOAT || ys.data_type != CUDNN_DATA_FLOAT) {
    return reject(kRejectDataType);
  }
  // ⑤ rank：x/y 全 4（官方调用时 rank≠4 → 3000 —— 探针；stDesc rank 无关
  //    不检 —— st rank3 + 张量 rank4 → rc=0 值级全对）。
  if (xs.nb_dims != 4 || ys.nb_dims != 4) {
    return reject(kRejectRank);
  }
  // ⑥ 连续性（打包步长；官方对非连续的行为未逐探针 → 我们按连续写 → 转发）。
  if (!IsContiguous(xs) || !IsContiguous(ys)) {
    return reject(kRejectNonContiguous);
  }
  // ⑦ 形状：dims > 0；N/C 一致（x/y 同 batch、同通道 —— 采样逐通道，
  //    通道数必须一致）；空间维 ≥ 2（H=1/W=1 未探针 → 转发）；
  //    total ≤ int32。
  for (int d = 0; d < 4; ++d) {
    if (xs.dims[d] <= 0 || ys.dims[d] <= 0) {
      return reject(kRejectShape);
    }
  }
  if (xs.dims[0] != ys.dims[0] || xs.dims[1] != ys.dims[1]) {
    return reject(kRejectShape);
  }
  if (xs.dims[2] < 2 || xs.dims[3] < 2 || ys.dims[2] < 2 || ys.dims[3] < 2) {
    return reject(kRejectShape);
  }
  long long total_x = 0;
  long long total_y = 0;
  if (!TensorTotal(xs, &total_x) || !TensorTotal(ys, &total_y) ||
      total_x > 2147483647LL || total_y > 2147483647LL) {
    return reject(kRejectShape);
  }
  // ⑧ 别名（x==y：y 是 in/out（β blend 读 y_old）—— 同址读写竞态未探针 →
  //    转发；官方原地语义未探针 → 保守）。
  if (x == y) {
    return reject(kRejectInPlace);
  }

  // ── 组装 ───────────────────────────────────────────────────────────────────
  *jobs = kernels::StfSfForwardProblem();
  jobs->x = static_cast<const float*>(x);
  jobs->grid = static_cast<const float*>(grid);
  jobs->y = static_cast<float*>(y);
  jobs->n_count = xs.dims[0];
  jobs->c_count = xs.dims[1];
  jobs->h_in = xs.dims[2];
  jobs->w_in = xs.dims[3];
  jobs->oh_out = ys.dims[2];
  jobs->ow_out = ys.dims[3];
  // α/β = host float*（FLOAT 张量规则 —— b1 钉死 + sf_half_falpha/sf_double_
  // falpha 探针再证；blend 已实现 → 任意值准入）。
  jobs->alpha = *static_cast<const float*>(alpha);
  jobs->beta = *static_cast<const float*>(beta);
  return true;
}

inline bool RunLocalSfForward(int sym,
                              const opencuda::cudnn::StreamChoice& choice,
                              kernels::StfSfForwardProblem* jobs) {
  const int rc =
      opencuda::kernels::LaunchStfSfForward(*jobs, choice.stream);
  return FinishLocal(sym, choice, rc, opencuda::kernels::kStfNoContext);
}

}  // namespace stf
}  // namespace cudnn
}  // namespace opencuda

#endif  // OPENCUDA_LIBCUDART_CUDNN_CUDNN_STF_COMMON_H_
