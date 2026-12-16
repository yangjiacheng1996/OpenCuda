// OpenCuda · cuDNN · 「自己算 CausalConv1d 族」的强定义（SA-0142 批 D1）
//
// 任务：T-cudnn-v1-d1-causalconv1d
//
// ── 本文件负责的符号（6 个）────────────────────────────────────────────────────
//
//   cudnnCausalConv1dForward / cudnnCausalConv1dBackward        （NCL 布局面）
//   cudnnCausalConv1dNwhForward / cudnnCausalConv1dNwhBackward  （NWL 布局面）
//   cudnnB2BCausalConv1dForward / cudnnB2BCausalConv1dBackward  （B2B 融合变体）
//
// ── 族特殊性（与 C1 conv legacy 的关键差异）────────────────────────────────────
//
//   本族 6 符号**无 handle / 无 desc / 无 algo / 无 workspace**（官方头
//   cudnn_subquadratic_ops.h 钉死：裸指针 + 值参数 + cudaStream_t）→ 没有
//   hybrid desc 读取面 —— 准入全部是**值参数判据**（dtype/act/K/dims）。
//   内核 = 新写（d1_causalconv1d_kernel.cu）：**第 19 次预警（own-conv 1D
//   复用）的判别结论 = 新内核**，理由（值级证据见报告 §1.2）：
//     ① depthwise（每通道独立滤波 = group=C 语义）—— own-conv ConvPlan 只收
//        group=1，折叠需 K×C Kronecker 权重（内存爆炸且非 API 契约）；
//     ② 因果**非对称**填充（左 K-1 右 0）—— ConvPlan 的 pad 是对称的；
//     ③ 融合 bias + SiLU epilogue —— ConvPlan 无此概念；
//     ④ B2B 是 proj→gate→mixer→skip→gate 的五段链 —— 与 ConvPlan 无关。
//
// ── 官方异常申报（探针钉死；bug-compatible 实现；PM 裁决叙事 —— 报告 §1.6）──
//
//   ① **Nwh 权重 K-major 读取**：头文件宣称权重布局「unchanged: (dim,
//      kernelSize)」，但官方 Nwh 变体实测按 **mem[k·dim+c]**（K-major，即把
//      (dim,K) 缓冲当 (K,dim) 读）—— nwhdbg 手算逐值钉死（2×2 方矩阵）+
//      nwhwmap 非方矩阵复核。我们与官方行为一致（weight_major=1）。
//   ② **Nwh backward K≥129 → rc=5000**：官方 nwh_bwd 内核 "Failed to set max
//      dynamic shared memory"（K=129..260 确定性 5000；K≤128 正常）——
//      nwhbwdmap 密集扫描钉死。准入只收 K∈[2,128]，其余转发（官方 5000 透传）。
//   ②b **Nwh forward K≥192 内存污染**：官方 nwh_fwd 在 K=192/255/256（L=600）
//      内核非法地址（cuStreamSynchronize 回 700）**而调用本身回 rc=0** ——
//      nwhfwdmem 探针钉死（K=128/129 干净；K=300 → 2000 干净拒）。准入保守
//      上限 K≤128；其余转发（官方行为原样透传，含其污染 —— 忠实不改进）。
//   ③ **kernelSize 接受域比头文件宣称宽**：基础族头文件宣称「2-8, 16, 32, 64,
//      128, 256」，实测 **2..256 全部接受且数值逐位正确**（ksizes 探针 29 个
//      K 值 × fwd/bwd 全对）—— 以实测为准。B2B 与头文件一致（proj 2-32 /
//      mixer 2-256）。
//   ④ dtype 不接受时官方回 **5000**（DOUBLE/INT8，带 "unsupported dtype" 内
//      部诊断）而非 2000/3000 —— 转发即透传。
//
// ── 准入面（全部探针钉死；证据链 ~/sa0142/probe_out/ + 报告）──────────────────
//
//   共享：dtype ∈ {FLOAT(0), HALF(2), BFLOAT16(9)} 且 x/w/bias/y 同 dtype；
//         batch/dim/seqLen/kernelSize > 0；元素总数溢出防御。
//   前向：activation ∈ {IDENTITY(0), SILU(1)}；NCL K ∈ [2,256]；
//         **Nwh K ∈ [2,128]**（官方 K≥192 内核非法地址污染上下文而调用回
//         rc=0 —— nwhfwdmem 探针钉死；K=129 实测干净；保守上限 128）。
//   反向：dwDataType == FLOAT(0)（其余官方 3000）；
//         NCL K ∈ [2,256]；**Nwh K ∈ [2,128]**（官方 K≥129 → 5000，见上②）。
//   B2B：kernelSizeProj ∈ [2,32]；kernelSizeMixer ∈ [2,256]；无 activation。
//   NULL 参数：官方全 2000 无段错误（38 case NULL 矩阵探针）→ NULL 即转发
//         （官方 rc 透传）。
//   stream：NULL（默认流）与显式流官方均 rc=0（stream 探针）→ 直传 cuLaunchKernel。
//
// ── 部分入队安全（与 C1 的差异申报）────────────────────────────────────────────
//
//   反向的 dweight/dbias 是**累加**语义（官方 atomicAdd / 我们确定性读改写）。
//   启动器对全部内核做「全预检 → 再启动」（d1_causalconv1d_launcher.cc）：
//   任一内核不可行 → 一个都不启动 → 转发安全。预检全过后的启动失败只剩
//   上下文丢失/GPU 故障（进程级；转发同样失败）—— 残余风险申报在报告 §4。
//
// ── 注释与签名的写法（PM 已实测的坑，别改）─────────────────────────────────
//
// tools/forward/gen_forwarders.py 的 discover_implemented() 用正则扫
// src/libcudart/** 下的强定义：定义必须写在一行里；块注释里独占一行的完整签名
// 会被误判 → 本文件只用 // 行注释，且不在注释里写出完整形态的签名。

#include <cudnn.h>

#include <string>

#include "forward/forward_dispatch.h"
#include "kernels/d1_causalconv1d_launcher.h"
#include "libcudart/cudnn/cudnn_d1_admit_stats.h"
#include "opencuda/opencuda_forward_template.h"

namespace {

using namespace opencuda::cudnn::d1;
using opencuda::kernels::D1B2BBwdProblem;
using opencuda::kernels::D1B2BFwdProblem;
using opencuda::kernels::D1CausalBwdProblem;
using opencuda::kernels::D1CausalFwdProblem;
using opencuda::kernels::kD1NoContext;
using opencuda::kernels::LaunchD1B2BBwd;
using opencuda::kernels::LaunchD1B2BFwd;
using opencuda::kernels::LaunchD1CausalBwd;
using opencuda::kernels::LaunchD1CausalFwd;

// ── 共享值参数判据（前向/反向共用）────────────────────────────────────────────
// dtype 接受集（探针钉死：{FLOAT, HALF, BF16}；DOUBLE/INT8 官方 5000）。
bool DtypeAdmitted(int dtype) {
  return dtype == 0 || dtype == 2 || dtype == 9;
}

// activation 接受集（探针钉死：{IDENTITY, SILU}；其余官方 2000）。
bool ActAdmitted(int act) { return act == 0 || act == 1; }

// 维度正值 + int 安全（溢出防御的上界留给调用方的 SafeTotal）。
bool DimsPositive(int batch, int dim, int seq_len, int kernel_size) {
  return batch > 0 && dim > 0 && seq_len > 0 && kernel_size > 0;
}

// 元素总数 = batch·dim·seq_len（long long 乘出；防溢出 + 防超 int32 网格）。
bool SafeTotal(int batch, int dim, int seq_len, long long* total) {
  const long long b = batch, d = dim, l = seq_len;
  if (b > 4611686018427387903LL / d) return false;
  const long long bd = b * d;
  if (bd > 4611686018427387903LL / l) return false;
  const long long v = bd * l;
  if (v > 2147483647LL) return false;  // 内核 grid int32 上限
  *total = v;
  return true;
}

// ── 启动结果 → 计数（三个启动函数共用）────────────────────────────────────────
void NoteLaunchResult(int sym, int launch_rc) {
  if (launch_rc == 0) {
    D1NoteLocal(sym);
    return;
  }
  if (launch_rc == kD1NoContext) {
    D1NoteReject(sym, kRejectLaunchNoContext);
  } else {
    D1NoteReject(sym, kRejectLaunchFail);
    D1NoteFail(sym);
  }
}

// ── 基础族前向准入（NCL/Nwh 共用；layout/weight_major 区分）──────────────────
// k_ceiling：Nwh 官方在 K≥192（L=600 实测）内核非法地址污染上下文（调用却回
// rc=0 —— nwhfwdmem 探针钉死）；K=129 实测干净。保守上限取 **128**（与
// nwh_bwd 的官方 5000 边界一致）；NCL 无此异常 → 256。
bool TryBuildCausalFwd(const void* x, const void* w, const void* bias, void* y,
                       int batch, int dim, int seq_len, int kernel_size,
                       int dtype, int act, int layout, int weight_major,
                       int k_ceiling, int sym, D1CausalFwdProblem* prob) {
  auto reject = [sym](int reason) {
    D1NoteReject(sym, reason);
    return false;
  };
  if (x == nullptr || w == nullptr || bias == nullptr || y == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (!DimsPositive(batch, dim, seq_len, kernel_size)) {
    return reject(kRejectDims);
  }
  if (!DtypeAdmitted(dtype)) {
    return reject(kRejectDataType);
  }
  if (!ActAdmitted(act)) {
    return reject(kRejectActivation);
  }
  // kernelSize 接受域：[2, k_ceiling]（探针钉死 —— 实测比头文件宣称宽，见文件头③）。
  if (kernel_size < 2 || kernel_size > k_ceiling) {
    return reject(kRejectKernelSize);
  }
  long long total = 0;
  if (!SafeTotal(batch, dim, seq_len, &total)) {
    return reject(kRejectOverflow);
  }
  prob->x = x;
  prob->w = w;
  prob->bias = bias;
  prob->y = y;
  prob->dtype = dtype;
  prob->act = act;
  prob->layout = layout;
  prob->weight_major = weight_major;
  prob->batch = batch;
  prob->dim = dim;
  prob->seq_len = seq_len;
  prob->kernel_size = kernel_size;
  return true;
}

// ── 基础族反向准入（NCL/Nwh 共用）─────────────────────────────────────────────
// nwh_k_ceiling：Nwh 官方 K≥129 → 5000（shared memory 异常）→ 准入上限 128；
// NCL 无此异常 → 256。
bool TryBuildCausalBwd(const void* x, const void* w, const void* bias,
                       const void* dy, void* dx, void* dweight, void* dbias,
                       int batch, int dim, int seq_len, int kernel_size,
                       int dtype, int dw_dtype, int act, int layout,
                       int weight_major, int k_ceiling, int sym,
                       D1CausalBwdProblem* prob) {
  auto reject = [sym](int reason) {
    D1NoteReject(sym, reason);
    return false;
  };
  if (x == nullptr || w == nullptr || bias == nullptr || dy == nullptr ||
      dx == nullptr || dweight == nullptr || dbias == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (!DimsPositive(batch, dim, seq_len, kernel_size)) {
    return reject(kRejectDims);
  }
  if (!DtypeAdmitted(dtype)) {
    return reject(kRejectDataType);
  }
  // dwDataType 只收 FLOAT（头文件宣称 + dtypes 探针：其余官方 3000）。
  if (dw_dtype != 0) {
    return reject(kRejectDwDataType);
  }
  if (!ActAdmitted(act)) {
    return reject(kRejectActivation);
  }
  if (kernel_size < 2 || kernel_size > k_ceiling) {
    return reject(kRejectKernelSize);
  }
  long long total = 0;
  if (!SafeTotal(batch, dim, seq_len, &total)) {
    return reject(kRejectOverflow);
  }
  prob->x = x;
  prob->w = w;
  prob->bias = bias;
  prob->dy = dy;
  prob->dx = dx;
  prob->dweight = dweight;
  prob->dbias = dbias;
  prob->dtype = dtype;
  prob->act = act;
  prob->layout = layout;
  prob->weight_major = weight_major;
  prob->batch = batch;
  prob->dim = dim;
  prob->seq_len = seq_len;
  prob->kernel_size = kernel_size;
  return true;
}

// ── B2B 前向准入 ──────────────────────────────────────────────────────────────
bool TryBuildB2BFwd(const void* x, const void* wp, const void* wm,
                    const void* sb, void* y, void* ygated, int batch, int dim,
                    int seq_len, int kp, int km, int dtype, int sym,
                    D1B2BFwdProblem* prob) {
  auto reject = [sym](int reason) {
    D1NoteReject(sym, reason);
    return false;
  };
  if (x == nullptr || wp == nullptr || wm == nullptr || sb == nullptr ||
      y == nullptr || ygated == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (!DimsPositive(batch, dim, seq_len, kp) || !DimsPositive(batch, dim,
                                                              seq_len, km)) {
    return reject(kRejectDims);
  }
  if (!DtypeAdmitted(dtype)) {
    return reject(kRejectDataType);
  }
  // B2B 接受域与头文件一致（ksizes_b2b 探针钉死）：proj [2,32] / mixer [2,256]。
  if (kp < 2 || kp > 32 || km < 2 || km > 256) {
    return reject(kRejectB2BKsizes);
  }
  long long total = 0;
  if (!SafeTotal(batch, dim, seq_len, &total)) {
    return reject(kRejectOverflow);
  }
  prob->x = x;
  prob->wp = wp;
  prob->wm = wm;
  prob->sb = sb;
  prob->y = y;
  prob->ygated = ygated;
  prob->dtype = dtype;
  prob->batch = batch;
  prob->dim = dim;
  prob->seq_len = seq_len;
  prob->kp = kp;
  prob->km = km;
  return true;
}

// ── B2B 反向准入 ──────────────────────────────────────────────────────────────
bool TryBuildB2BBwd(const void* x, const void* wp, const void* wm,
                    const void* sb, const void* y, const void* dy, void* dx,
                    void* dwp, void* dwm, void* dsb, int batch, int dim,
                    int seq_len, int kp, int km, int dtype, int dw_dtype, int sym,
                    D1B2BBwdProblem* prob) {
  auto reject = [sym](int reason) {
    D1NoteReject(sym, reason);
    return false;
  };
  if (x == nullptr || wp == nullptr || wm == nullptr || sb == nullptr ||
      y == nullptr || dy == nullptr || dx == nullptr || dwp == nullptr ||
      dwm == nullptr || dsb == nullptr) {
    return reject(kRejectNullPointer);
  }
  if (!DimsPositive(batch, dim, seq_len, kp) || !DimsPositive(batch, dim,
                                                              seq_len, km)) {
    return reject(kRejectDims);
  }
  if (!DtypeAdmitted(dtype)) {
    return reject(kRejectDataType);
  }
  if (dw_dtype != 0) {
    return reject(kRejectDwDataType);
  }
  if (kp < 2 || kp > 32 || km < 2 || km > 256) {
    return reject(kRejectB2BKsizes);
  }
  // dx 总数 = batch·dim·3·seq_len（B2B 反向的主输出）。
  const long long b = batch, d = dim, l = seq_len;
  if (b > 4611686018427387903LL / d) {
    return reject(kRejectOverflow);
  }
  const long long bd3 = b * d * 3;
  if (bd3 > 4611686018427387903LL / l) {
    return reject(kRejectOverflow);
  }
  if (bd3 * l > 2147483647LL) {
    return reject(kRejectOverflow);
  }
  prob->x = x;
  prob->wp = wp;
  prob->wm = wm;
  prob->sb = sb;
  prob->y = y;
  prob->dy = dy;
  prob->dx = dx;
  prob->dwp = dwp;
  prob->dwm = dwm;
  prob->dsb = dsb;
  prob->dtype = dtype;
  prob->batch = batch;
  prob->dim = dim;
  prob->seq_len = seq_len;
  prob->kp = kp;
  prob->km = km;
  return true;
}

}  // namespace

// ── cudnnCausalConv1dForward（NCL 布局；weight C-major）───────────────────────
extern "C" cudnnStatus_t cudnnCausalConv1dForward(cudaStream_t stream, const void *x, const void *weight, const void *bias, void *y, int batch, int dim, int seqLen, int kernelSize, cudnnDataType_t dataType, cudnnCausalConv1dActivation_t activation) {
  D1CausalFwdProblem prob;
  if (TryBuildCausalFwd(x, weight, bias, y, batch, dim, seqLen, kernelSize,
                        static_cast<int>(dataType),
                        static_cast<int>(activation), /*layout=*/0,
                        /*weight_major=*/0, /*k_ceiling=*/256, kSymCausalFwd,
                        &prob)) {
    const int rc = LaunchD1CausalFwd(prob, stream);
    NoteLaunchResult(kSymCausalFwd, rc);
    if (rc == 0) {
      opencuda::forward::RecordCall("cudnn", "cudnnCausalConv1dForward",
                                    /*forwarded=*/false);
      return CUDNN_STATUS_SUCCESS;
    }
  }
  D1NoteForwarded(kSymCausalFwd);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnCausalConv1dForward, stream, x,
                                  weight, bias, y, batch, dim, seqLen,
                                  kernelSize, dataType, activation);
}

// ── cudnnCausalConv1dBackward（NCL 布局；weight C-major）──────────────────────
extern "C" cudnnStatus_t cudnnCausalConv1dBackward(cudaStream_t stream, const void *x, const void *weight, const void *bias, const void *dy, void *dx, void *dweight, void *dbias, int batch, int dim, int seqLen, int kernelSize, cudnnDataType_t dataType, cudnnDataType_t dwDataType, cudnnCausalConv1dActivation_t activation) {
  D1CausalBwdProblem prob;
  if (TryBuildCausalBwd(x, weight, bias, dy, dx, dweight, dbias, batch, dim,
                        seqLen, kernelSize, static_cast<int>(dataType),
                        static_cast<int>(dwDataType),
                        static_cast<int>(activation), /*layout=*/0,
                        /*weight_major=*/0, /*k_ceiling=*/256, kSymCausalBwd,
                        &prob)) {
    const int rc = LaunchD1CausalBwd(prob, stream);
    NoteLaunchResult(kSymCausalBwd, rc);
    if (rc == 0) {
      opencuda::forward::RecordCall("cudnn", "cudnnCausalConv1dBackward",
                                    /*forwarded=*/false);
      return CUDNN_STATUS_SUCCESS;
    }
  }
  D1NoteForwarded(kSymCausalBwd);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnCausalConv1dBackward, stream, x,
                                  weight, bias, dy, dx, dweight, dbias, batch,
                                  dim, seqLen, kernelSize, dataType, dwDataType,
                                  activation);
}

// ── cudnnCausalConv1dNwhForward（NWL 布局；⚠️ 官方 Nwh 权重 K-major 读取 ——
//    bug-compatible，见文件头异常申报①）───────────────────────────────────────
extern "C" cudnnStatus_t cudnnCausalConv1dNwhForward(cudaStream_t stream, const void *x, const void *weight, const void *bias, void *y, int batch, int dim, int seqLen, int kernelSize, cudnnDataType_t dataType, cudnnCausalConv1dActivation_t activation) {
  D1CausalFwdProblem prob;
  if (TryBuildCausalFwd(x, weight, bias, y, batch, dim, seqLen, kernelSize,
                        static_cast<int>(dataType),
                        static_cast<int>(activation), /*layout=*/1,
                        /*weight_major=*/1, /*k_ceiling=*/128, kSymCausalNwhFwd,
                        &prob)) {
    const int rc = LaunchD1CausalFwd(prob, stream);
    NoteLaunchResult(kSymCausalNwhFwd, rc);
    if (rc == 0) {
      opencuda::forward::RecordCall("cudnn", "cudnnCausalConv1dNwhForward",
                                    /*forwarded=*/false);
      return CUDNN_STATUS_SUCCESS;
    }
  }
  D1NoteForwarded(kSymCausalNwhFwd);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnCausalConv1dNwhForward, stream,
                                  x, weight, bias, y, batch, dim, seqLen,
                                  kernelSize, dataType, activation);
}

// ── cudnnCausalConv1dNwhBackward（NWL 布局；⚠️ K-major + K≥129 官方 5000 →
//    准入上限 128，见文件头异常申报①②）───────────────────────────────────────
extern "C" cudnnStatus_t cudnnCausalConv1dNwhBackward(cudaStream_t stream, const void *x, const void *weight, const void *bias, const void *dy, void *dx, void *dweight, void *dbias, int batch, int dim, int seqLen, int kernelSize, cudnnDataType_t dataType, cudnnDataType_t dwDataType, cudnnCausalConv1dActivation_t activation) {
  D1CausalBwdProblem prob;
  if (TryBuildCausalBwd(x, weight, bias, dy, dx, dweight, dbias, batch, dim,
                        seqLen, kernelSize, static_cast<int>(dataType),
                        static_cast<int>(dwDataType),
                        static_cast<int>(activation), /*layout=*/1,
                        /*weight_major=*/1, /*k_ceiling=*/128, kSymCausalNwhBwd,
                        &prob)) {
    const int rc = LaunchD1CausalBwd(prob, stream);
    NoteLaunchResult(kSymCausalNwhBwd, rc);
    if (rc == 0) {
      opencuda::forward::RecordCall("cudnn", "cudnnCausalConv1dNwhBackward",
                                    /*forwarded=*/false);
      return CUDNN_STATUS_SUCCESS;
    }
  }
  D1NoteForwarded(kSymCausalNwhBwd);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnCausalConv1dNwhBackward, stream,
                                  x, weight, bias, dy, dx, dweight, dbias,
                                  batch, dim, seqLen, kernelSize, dataType,
                                  dwDataType, activation);
}

// ── cudnnB2BCausalConv1dForward（B2B 融合；语义钉死见 kernel 文件头⑤）────────
extern "C" cudnnStatus_t cudnnB2BCausalConv1dForward(cudaStream_t stream, const void *x, const void *weightsProj, const void *weightsMixer, const void *skipBias, void *y, void *yGated, int batch, int dim, int seqLen, int kernelSizeProj, int kernelSizeMixer, cudnnDataType_t dataType) {
  D1B2BFwdProblem prob;
  if (TryBuildB2BFwd(x, weightsProj, weightsMixer, skipBias, y, yGated, batch,
                     dim, seqLen, kernelSizeProj, kernelSizeMixer,
                     static_cast<int>(dataType), kSymB2BCausalFwd, &prob)) {
    const int rc = LaunchD1B2BFwd(prob, stream);
    NoteLaunchResult(kSymB2BCausalFwd, rc);
    if (rc == 0) {
      opencuda::forward::RecordCall("cudnn", "cudnnB2BCausalConv1dForward",
                                    /*forwarded=*/false);
      return CUDNN_STATUS_SUCCESS;
    }
  }
  D1NoteForwarded(kSymB2BCausalFwd);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnB2BCausalConv1dForward, stream,
                                  x, weightsProj, weightsMixer, skipBias, y,
                                  yGated, batch, dim, seqLen, kernelSizeProj,
                                  kernelSizeMixer, dataType);
}

// ── cudnnB2BCausalConv1dBackward（B2B 融合反向；链式法则见 kernel 文件头⑥）──
extern "C" cudnnStatus_t cudnnB2BCausalConv1dBackward(cudaStream_t stream, const void *x, const void *weightsProj, const void *weightsMixer, const void *skipBias, const void *y, const void *dy, void *dx, void *dweightsProj, void *dweightsMixer, void *dskipBias, int batch, int dim, int seqLen, int kernelSizeProj, int kernelSizeMixer, cudnnDataType_t dataType, cudnnDataType_t dwDataType) {
  D1B2BBwdProblem prob;
  if (TryBuildB2BBwd(x, weightsProj, weightsMixer, skipBias, y, dy, dx,
                     dweightsProj, dweightsMixer, dskipBias, batch, dim,
                     seqLen, kernelSizeProj, kernelSizeMixer,
                     static_cast<int>(dataType), static_cast<int>(dwDataType),
                     kSymB2BCausalBwd, &prob)) {
    const int rc = LaunchD1B2BBwd(prob, stream);
    NoteLaunchResult(kSymB2BCausalBwd, rc);
    if (rc == 0) {
      opencuda::forward::RecordCall("cudnn", "cudnnB2BCausalConv1dBackward",
                                    /*forwarded=*/false);
      return CUDNN_STATUS_SUCCESS;
    }
  }
  D1NoteForwarded(kSymB2BCausalBwd);
  return OPENCUDA_FORWARD_LIBRARY("cudnn", cudnnB2BCausalConv1dBackward, stream,
                                  x, weightsProj, weightsMixer, skipBias, y, dy,
                                  dx, dweightsProj, dweightsMixer, dskipBias,
                                  batch, dim, seqLen, kernelSizeProj,
                                  kernelSizeMixer, dataType, dwDataType);
}
